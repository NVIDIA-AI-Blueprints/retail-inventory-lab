"""Tests for experiment agent middleware tools."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, SystemMessage

from inventory_lab.config import load_scenario
from inventory_lab_assistant.experiments import (
    Experiment,
    ExperimentMiddleware,
    ExperimentService,
    ExperimentStatus,
)
from inventory_lab_assistant.experiments.service import ALLOWED_TRANSITIONS
from inventory_lab_assistant.subagents import SubagentJob
from inventory_lab_assistant.utilities.registry import Registry


@pytest.fixture(autouse=True)
def _use_temporary_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run experiment tool tests inside their isolated workspace."""
    monkeypatch.chdir(tmp_path)


class _FakeSubagents:
    """Minimal subagent service for experiment tool tests."""

    def __init__(self, *, disabled_research: str | None = None) -> None:
        self.jobs: dict[str, SubagentJob] = {}
        self.disabled_research = disabled_research

    def disabled_message(self, subagent_name: str) -> str | None:
        """Return configured disabled-role guidance."""
        if subagent_name == "researcher":
            return self.disabled_research
        return None

    async def dispatch(
        self,
        subagent_name: str,
        task: str,
        *,
        thread_id: str | None = None,
        launch_metadata: dict[str, object] | None = None,
        parent_run_id: str | None = None,
    ) -> SubagentJob:
        """Create a fake subagent job."""
        job = SubagentJob(
            subagent=subagent_name,
            thread_id=thread_id or f"{subagent_name}-thread",
            prompt=task,
            launch_metadata=launch_metadata or {},
            parent_run_id=parent_run_id,
        )
        self.jobs[job.run_id] = job
        return job

    def get_job(self, run_id: str) -> SubagentJob:
        """Return a fake job by run ID."""
        return self.jobs[run_id]

    def list_jobs(
        self,
        alive_only: bool = False,
        *,
        launch_metadata: dict[str, object] | None = None,
    ) -> list[SubagentJob]:
        """Return fake jobs matching launch metadata."""
        jobs = list(self.jobs.values())
        if launch_metadata is None:
            return jobs
        return [
            job for job in jobs if all(job.launch_metadata.get(key) == value for key, value in launch_metadata.items())
        ]

    async def continue_interrupted_job(self, run_id: str, prompt: str) -> SubagentJob:
        """Create a fake continuation job."""
        original = self.jobs[run_id]
        if original.status.value != "INTERRUPTED":
            raise ValueError(
                f"Only interrupted jobs can be continued. Job {run_id} has status {original.status.value}."
            )
        return await self.dispatch(
            original.subagent,
            prompt,
            thread_id=original.thread_id,
            launch_metadata=original.launch_metadata,
            parent_run_id=run_id,
        )


_TOOL_SERVICES: dict[int, ExperimentService] = {}


def _tools(tmp_path: Path, *, disabled_research: str | None = None):
    """Build isolated experiment tools keyed by name."""
    service = ExperimentService(
        registry=_experiment_registry(tmp_path / "experiments"),
        repo_root=tmp_path,
        workspace_root=tmp_path / "agent-state" / "experiment-workspaces",
        subagents=_FakeSubagents(disabled_research=disabled_research),  # type: ignore[arg-type]
    )
    tools = {tool.name: tool for tool in ExperimentMiddleware(service).tools}
    _TOOL_SERVICES[id(tools)] = service
    return tools


def _write_and_claim(tools: dict[str, object], created: dict[str, object], run_id: str = "r1") -> None:
    run_spec = {
        "schema_version": 1,
        "mode": "evaluate",
        "metadata": {"experiment_id": created["id"]},
        "base_seed": 7,
        "horizon": 10,
        "scenario": {"id": "baseline"},
        "scenario_digest": load_scenario("baseline").digest,
        "policy": {"kind": "dynamic_ss_policy"},
        "runtime": {"device": "cpu", "num_envs": 1},
        "tracking": {"backends": []},
        "artifacts": {
            "run_output_dir": f"runs/{run_id}",
        },
        "evaluation_protocol": {
            "num_episodes": 1,
            "episode_seeds": [101],
            "measurement_steps": 10,
            "metrics": ["total_cost"],
        },
    }
    write_tool = tools["write_experiment_run_spec"]
    claim_tool = tools["claim_experiment_run"]
    assert json.loads(write_tool.invoke({"experiment_id": created["id"], "run_spec": run_spec}))["written"]  # type: ignore[union-attr]
    claim_tool.invoke({"experiment_id": created["id"], "run_id": run_id})  # type: ignore[union-attr]
    workspace = Path(str(created["workspace_path"]))
    artifact = workspace / "runs" / run_id / "results.json"
    artifact.write_text("{}\n", encoding="utf-8")
    _TOOL_SERVICES[id(tools)].register_run_receipt(
        str(created["id"]),
        run_id,
        artifact_paths=[f"runs/{run_id}/results.json"],
    )


def test_experiment_middleware_exposes_service_tools(tmp_path: Path) -> None:
    """ExperimentMiddleware exposes the complete experiment service surface."""
    tools = _tools(tmp_path)

    assert list(tools) == [
        "list_experiments",
        "get_experiment",
        "get_experiment_activity",
        "create_experiment",
        "set_experiment_status",
        "write_experiment_run_spec",
        "claim_experiment_run",
        "finalize_experiment",
        "dispatch_experiment_research",
        "dispatch_experiment_development",
        "continue_experiment_job",
    ]


def test_experiment_middleware_appends_lifecycle_context(tmp_path: Path) -> None:
    """ExperimentMiddleware owns experiment flow guidance."""

    async def run_test() -> None:
        middleware = ExperimentMiddleware(
            ExperimentService(
                registry=_experiment_registry(tmp_path / "experiments"),
                repo_root=tmp_path,
                workspace_root=tmp_path / "agent-state" / "experiment-workspaces",
            )
        )
        captured: dict[str, SystemMessage] = {}
        request = ModelRequest(
            model=object(),
            messages=[],
            system_message=SystemMessage(content="Base prompt."),
            state={},
            runtime=None,
        )

        async def handler(model_request: ModelRequest[None]) -> ModelResponse[None]:
            captured["system_message"] = model_request.system_message
            return ModelResponse(result=[AIMessage(content="ok")])

        await middleware.awrap_model_call(request, handler)

        text_blocks = [
            block["text"] for block in captured["system_message"].content_blocks if block.get("type") == "text"
        ]
        assert text_blocks[0] == "Base prompt."
        context = text_blocks[1]
        assert "Experiment management:" in context
        assert "Research is optional" in context
        assert "goal, constraints" in context
        assert "save useful results" in context
        assert "Evaluate the evidence" in context
        assert "SUCCESS requires all configured metrics" in context
        for status in ExperimentStatus:
            assert f"- {status.value}: {status.description}" in context
        for source, targets in ALLOWED_TRANSITIONS.items():
            ordered_targets = [status.value for status in ExperimentStatus if status in targets]
            destination = ", ".join(ordered_targets) if ordered_targets else "terminal"
            assert f"- {source.value} -> {destination}" in context
        assert "Leave PENDING or RUNNING jobs alone" in context
        assert "Continue only INTERRUPTED jobs" in context
        assert "artifacts to the paths returned by" in context
        for tool_name in (
            "list_experiments",
            "get_experiment",
            "get_experiment_activity",
            "create_experiment",
            "set_experiment_status",
            "write_experiment_run_spec",
            "claim_experiment_run",
            "finalize_experiment",
            "dispatch_experiment_research",
            "dispatch_experiment_development",
            "continue_experiment_job",
        ):
            assert f"`{tool_name}`" in context
        assert "subagent service" not in context
        assert "subagent registry" not in context

    asyncio.run(run_test())


def test_finalize_experiment_tool_writes_report_and_metrics(tmp_path: Path) -> None:
    """The manager finalizes an evaluated experiment through one tool call."""
    tools = _tools(tmp_path)
    created = json.loads(tools["create_experiment"].invoke({"name": "Policy search", "slug": "policy-search"}))
    experiment_id = created["id"]
    _write_and_claim(tools, created)
    tools["set_experiment_status"].invoke({"experiment_id": experiment_id, "status": "DEVELOP"})
    tools["set_experiment_status"].invoke({"experiment_id": experiment_id, "status": "EVALUATE"})

    finalized = json.loads(
        tools["finalize_experiment"].invoke(
            {
                "experiment_id": experiment_id,
                "status": "SUCCESS",
                "report_markdown": "# Final report\n\nThe policy passed evaluation.",
                "metrics": {
                    "mean_total_cost": 1234.5,
                    "mean_fill_rate_percentage": 98.7,
                    "mean_service_level_percentage": 97.2,
                    "total_cost_std": 45.6,
                    "cvar_95_total_cost": 1400.0,
                },
                "claimed_run_id": "r1",
            }
        )
    )

    assert finalized["status"] == "SUCCESS"
    assert finalized["metrics"]["mean_total_cost"] == 1234.5
    assert finalized["plan_md_path"] == created["plan_md_path"]
    assert Path(finalized["report_md_path"]).read_text(encoding="utf-8").startswith("# Final report")


@pytest.mark.parametrize(
    "payload",
    [
        "mode: evaluate\nmode: do-not-serialize-this-secret-marker\n",
        "? [do-not-serialize-this-secret-marker]\n: value\n",
        "? {do-not-serialize-this-secret-marker: value}\n: value\n",
    ],
)
def test_claim_tool_redacts_malformed_draft_parse_failures(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, payload: str
) -> None:
    tools = _tools(tmp_path)
    created = json.loads(tools["create_experiment"].invoke({"name": "Test", "slug": "test"}))
    workspace = Path(created["workspace_path"])
    marker = "do-not-serialize-this-secret-marker"
    (workspace / "run.yaml").write_text(payload, encoding="utf-8")

    response = tools["claim_experiment_run"].invoke({"experiment_id": created["id"], "run_id": "r1"})
    persisted = tools["get_experiment"].invoke({"experiment_id": created["id"]})

    assert json.loads(response) == {"claimed": False, "error": "RunSpec claim failed"}
    assert marker not in response
    assert marker not in persisted
    assert marker not in caplog.text
    assert list((workspace / "runs").iterdir()) == []


def test_claim_tool_returns_generic_failure_for_duplicate_claim(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    created = json.loads(tools["create_experiment"].invoke({"name": "Test", "slug": "test"}))
    _write_and_claim(tools, created)
    workspace = Path(created["workspace_path"])
    snapshot_path = workspace / "runs" / "r1" / "run-spec.json"
    original_snapshot = snapshot_path.read_bytes()
    original_claim = json.loads(tools["get_experiment"].invoke({"experiment_id": created["id"]}))["run_claims"][
        "r1"
    ]

    response = tools["claim_experiment_run"].invoke({"experiment_id": created["id"], "run_id": "r1"})

    assert json.loads(response) == {"claimed": False, "error": "RunSpec claim failed"}
    assert snapshot_path.read_bytes() == original_snapshot
    persisted = json.loads(tools["get_experiment"].invoke({"experiment_id": created["id"]}))
    assert persisted["run_claims"] == {"r1": original_claim}


def _experiment_registry(path: Path) -> Registry[Experiment]:
    """Build an isolated experiment registry."""
    return Registry(path, record_type=Experiment, key=lambda experiment: experiment.id)


def test_experiment_tools_dispatch_and_resolve_job_activity(tmp_path: Path) -> None:
    """Agent tools dispatch linked work and return joined experiment activity."""

    async def run_test() -> None:
        tools = _tools(tmp_path)
        created = json.loads(tools["create_experiment"].invoke({"name": "Policy search", "slug": "policy-search"}))
        experiment_id = created["id"]

        research = json.loads(
            await tools["dispatch_experiment_research"].ainvoke(
                {"experiment_id": experiment_id, "prompt": "Research inventory policies."}
            )
        )
        development = json.loads(
            await tools["dispatch_experiment_development"].ainvoke(
                {"experiment_id": experiment_id, "prompt": "Implement the selected policy."}
            )
        )
        activity = json.loads(tools["get_experiment_activity"].invoke({"experiment_id": experiment_id}))

        assert research["experiment"]["status"] == "RESEARCH"
        assert development["experiment"]["status"] == "DEVELOP"
        assert activity["researcher_jobs"] == [research["job"]]
        assert activity["developer_jobs"] == [development["job"]]

    asyncio.run(run_test())


def test_disabled_research_returns_guidance_without_changing_experiment(tmp_path: Path) -> None:
    """Disabled research creates no job and applies no lifecycle transition."""

    async def run_test() -> None:
        message = "Research is disabled; continue without this step."
        tools = _tools(tmp_path, disabled_research=message)
        created = json.loads(tools["create_experiment"].invoke({"name": "Policy search", "slug": "policy-search"}))

        response = json.loads(
            await tools["dispatch_experiment_research"].ainvoke(
                {"experiment_id": created["id"], "prompt": "Research inventory policies."}
            )
        )
        activity = json.loads(tools["get_experiment_activity"].invoke({"experiment_id": created["id"]}))

        assert response == {
            "scheduled": False,
            "disabled": True,
            "stage": "research",
            "message": message,
        }
        assert activity["experiment"]["status"] == "DRAFT"
        assert activity["researcher_jobs"] == []

    asyncio.run(run_test())


def test_continue_experiment_job_returns_validation_error(tmp_path: Path) -> None:
    """Invalid continuation is returned as a tool result instead of escaping."""

    async def run_test() -> None:
        tools = _tools(tmp_path)
        created = json.loads(tools["create_experiment"].invoke({"name": "Policy search", "slug": "policy-search"}))
        research = json.loads(
            await tools["dispatch_experiment_research"].ainvoke(
                {"experiment_id": created["id"], "prompt": "Research inventory policies."}
            )
        )

        result = json.loads(
            await tools["continue_experiment_job"].ainvoke(
                {
                    "experiment_id": created["id"],
                    "run_id": research["job"]["run_id"],
                    "prompt": "Retry the research.",
                }
            )
        )

        assert result == {
            "scheduled": False,
            "error": (f"Only interrupted jobs can be continued. Job {research['job']['run_id']} has status PENDING."),
            "experiment_id": created["id"],
            "run_id": research["job"]["run_id"],
        }

    asyncio.run(run_test())


@pytest.mark.parametrize("metrics", [{"reward": True}, {"reward": "1"}, {"reward": None},
                                     {"reward": float("nan")}, {"reward": float("inf")},
                                     {"reward": 11}, {"unknown": 1}])
def test_custom_metric_tool_errors_do_not_write(tmp_path: Path, metrics) -> None:
    tools, service = _custom_metric_tools(tmp_path)
    created = service.create(name="Tool", slug="tool")
    service.set_status(created.id, ExperimentStatus.DEVELOP)
    before = service.set_status(created.id, ExperimentStatus.EVALUATE)
    result = json.loads(tools["finalize_experiment"].invoke({
        "experiment_id": created.id, "status": "FAIL", "report_markdown": "report", "metrics": metrics,
    }))
    assert result["finalized"] is False
    assert result["error"]
    assert service.get(created.id) == before
    assert not created.report_md_path.exists()


def _custom_metric_tools(tmp_path: Path):
    from inventory_lab_assistant.experiment_metrics import MetricCatalog

    catalog = MetricCatalog.model_validate({"metrics": [
        {"key": "reward", "label": "Reward", "description": "Episode reward", "unit": "points",
         "format": "number", "minimum": 0, "maximum": 10, "direction": "maximize",
         "display_order": 0, "leaderboard_priority": 1},
    ]})
    service = ExperimentService(registry=_experiment_registry(tmp_path / "registry"), metric_catalog=catalog,
                                repo_root=tmp_path, workspace_root=tmp_path / "workspace")
    return {tool.name: tool for tool in ExperimentMiddleware(service).tools}, service


def test_custom_metrics_tool_schema_guidance_and_values(tmp_path: Path) -> None:
    from inventory_lab_assistant.experiments.middleware import _build_experiment_context

    tools, service = _custom_metric_tools(tmp_path)
    context = _build_experiment_context(service)
    assert '"key":"reward"' in context
    assert '"maximum":10.0' in context
    assert '"direction":"maximize"' in context
    assert '"format":"number"' in context
    assert "mean_total_cost" not in context
    schema = tools["finalize_experiment"].args_schema.model_json_schema()
    assert "kpis" not in schema["properties"]
    assert schema["properties"]["metrics"]["anyOf"][0]["additionalProperties"]["type"] == "number"
    created = service.create(name="Tool", slug="tool")
    service.set_status(created.id, ExperimentStatus.DEVELOP)
    service.set_status(created.id, ExperimentStatus.EVALUATE)
    result = json.loads(tools["finalize_experiment"].invoke({
        "experiment_id": created.id, "status": "FAIL", "report_markdown": "report", "metrics": {"reward": 0},
    }))
    assert result["metrics"] == {"reward": 0.0}
    assert "kpis" not in result
