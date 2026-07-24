"""Tests for experiment agent middleware tools."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, SystemMessage

from eventbus_test_utils import wait_for_callbacks
from inventory_agent.services.eventbus import EventBus
from inventory_agent.services.experiments import (
    Experiment,
    ExperimentService,
    ExperimentStatus,
)
from inventory_agent.services.experiments.events import ExperimentCreated
from inventory_agent.services.experiments.middleware import (
    ExperimentReadToolsMiddleware,
    ExperimentToolsMiddleware,
    create_experiment_middleware,
)
from inventory_agent.services.registry import Registry
from inventory_agent.services.subagents import SubagentDisabledError, SubagentJob, SubagentJobStatus
from inventory_agent.services.subagents.middleware import (
    SubagentReadToolsMiddleware,
    SubagentToolsMiddleware,
)


@pytest.fixture(autouse=True)
def _use_temporary_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run experiment tool tests inside their isolated workspace."""
    monkeypatch.chdir(tmp_path)


class _FakeSubagents:
    """Minimal subagent service for experiment tool tests."""

    def __init__(
        self,
        *,
        disabled_research: str | None = None,
        disabled_development: str | None = None,
    ) -> None:
        self.jobs: dict[str, SubagentJob] = {}
        self.stopped_threads: list[tuple[str, str]] = []
        self.disabled_research = disabled_research
        self.disabled_development = disabled_development

    def disabled_message(self, subagent_name: str) -> str | None:
        """Return configured disabled-role guidance."""
        if subagent_name == "researcher":
            return self.disabled_research
        if subagent_name == "developer":
            return self.disabled_development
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
        disabled_message = self.disabled_message(subagent_name)
        if disabled_message is not None:
            raise SubagentDisabledError(subagent_name, disabled_message)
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
        if alive_only:
            jobs = [
                job
                for job in jobs
                if job.status in {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING}
            ]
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

    async def stop_thread(
        self,
        subagent_name: str,
        thread_id: str,
        *,
        launch_metadata: dict[str, object] | None = None,
    ) -> None:
        """Cancel active fake jobs on one subagent thread."""
        self.stopped_threads.append((subagent_name, thread_id))
        for job in self.jobs.values():
            if (
                job.subagent == subagent_name
                and job.thread_id == thread_id
                and job.status in {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING}
            ):
                job.status = SubagentJobStatus.CANCELLED


def _tools(
    tmp_path: Path,
    *,
    disabled_research: str | None = None,
    disabled_development: str | None = None,
    event_bus: EventBus | None = None,
):
    """Build isolated experiment tools keyed by name."""
    subagents = _FakeSubagents(
        disabled_research=disabled_research,
        disabled_development=disabled_development,
    )
    service = ExperimentService(
        registry=_experiment_registry(tmp_path / "experiments"),
        repo_root=tmp_path,
        subagents=subagents,  # type: ignore[arg-type]
        event_bus=event_bus,
    )
    middleware = ExperimentToolsMiddleware(service, subagents)  # type: ignore[arg-type]
    return {tool.name: tool for tool in middleware.tools}


def test_experiment_middleware_exposes_service_tools(tmp_path: Path) -> None:
    """Experiment middleware exposes only service mutations."""
    subagents = _FakeSubagents()
    service = ExperimentService(
        registry=_experiment_registry(tmp_path / "experiments"),
        repo_root=tmp_path,
        subagents=subagents,  # type: ignore[arg-type]
    )
    tools = {tool.name: tool for tool in ExperimentToolsMiddleware(service, subagents).tools}  # type: ignore[arg-type]

    assert list(tools) == [
        "list_experiments",
        "get_experiment",
        "get_experiment_activity",
        "create_experiment",
        "update_experiment",
        "pause_experiment",
        "cancel_experiment",
        "finalize_experiment",
        "dispatch_experiment_research",
        "dispatch_experiment_development",
        "continue_experiment_job",
    ]


@pytest.mark.parametrize(
    ("read_only", "expected_types"),
    [
        (True, [ExperimentReadToolsMiddleware, SubagentReadToolsMiddleware]),
        (False, [ExperimentToolsMiddleware, SubagentToolsMiddleware]),
    ],
)
def test_create_experiment_middleware_selects_role_permissions(
    tmp_path: Path,
    read_only: bool,
    expected_types: list[type[object]],
) -> None:
    """The middleware factory returns paired tools with role permissions."""
    subagents = _FakeSubagents()
    service = ExperimentService(
        registry=_experiment_registry(tmp_path / "experiments"),
        repo_root=tmp_path,
        subagents=subagents,  # type: ignore[arg-type]
    )

    middleware = create_experiment_middleware(
        service,
        subagents,  # type: ignore[arg-type]
        read_only=read_only,
    )

    assert [type(item) for item in middleware] == expected_types


def test_create_experiment_publishes_from_agent_event_loop(tmp_path: Path) -> None:
    """Async experiment tools can schedule event listeners on the active loop."""

    async def run_test() -> None:
        event_bus = EventBus()
        received: list[str] = []
        event_bus.listen(ExperimentCreated.topic, lambda event: received.append(event.topic))
        tools = _tools(tmp_path, event_bus=event_bus)

        await tools["create_experiment"].ainvoke({"name": "Policy search", "slug": "policy-search"})
        await wait_for_callbacks(event_bus)

        assert received == [ExperimentCreated.topic]

    asyncio.run(run_test())


def test_experiment_middleware_appends_lifecycle_context(tmp_path: Path) -> None:
    """The workflow's experiment component owns lifecycle guidance."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        service = ExperimentService(
            registry=_experiment_registry(tmp_path / "experiments"),
            repo_root=tmp_path,
            subagents=subagents,  # type: ignore[arg-type]
        )
        middleware = ExperimentToolsMiddleware(service, subagents)  # type: ignore[arg-type]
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
        assert "## Experiment Management" in context
        assert "Research is optional" in context
        assert "After the first experiment, `parent_id` is required" in context
        assert "existing reports in `reports/`" in context
        assert "Collaborate with the user" in context
        assert "Keep the experiment in DRAFT until the user approves" in context
        assert "explicit or reasonably implied" in context
        assert "dispatch exactly one initial job" in context
        assert "Never dispatch research while development is active" in context
        assert "return control to the user without waiting, polling" in context
        assert "The judge evaluates completed jobs" in context
        assert "owning services apply those actions" in context
        assert "finalize_experiment" not in context
        for status in ExperimentStatus:
            assert f"- {status.value}: {status.description}" in context
        assert "All experiment lifecycle transitions" not in context
        for tool_name in (
            "list_experiments",
            "get_experiment",
            "get_experiment_activity",
            "create_experiment",
            "update_experiment",
            "pause_experiment",
            "cancel_experiment",
            "dispatch_experiment_research",
            "dispatch_experiment_development",
            "continue_experiment_job",
        ):
            assert f"`{tool_name}`" in context
        assert "subagent service" not in context
        assert "subagent registry" not in context
        assert "only when the user asks" in context

    asyncio.run(run_test())


def test_finalize_experiment_tool_writes_report_and_kpis(tmp_path: Path) -> None:
    """The manager finalizes an evaluated experiment through one tool call."""

    async def run_test() -> None:
        tools = _tools(tmp_path)
        created = json.loads(
            await tools["create_experiment"].ainvoke({"name": "Policy search", "slug": "policy-search"})
        )
        experiment_id = created["id"]
        finalized = json.loads(
            await tools["finalize_experiment"].ainvoke(
                {
                    "experiment_id": experiment_id,
                    "status": "SUCCESS",
                    "report_markdown": "# Final report\n\nThe policy passed evaluation.",
                    "kpis": {
                        "mean_total_cost": 1234.5,
                        "mean_fill_rate_percentage": 98.7,
                        "mean_service_level_percentage": 97.2,
                        "total_cost_std": 45.6,
                        "cvar_95_total_cost": 1400.0,
                    },
                }
            )
        )

        assert finalized["status"] == "SUCCESS"
        assert finalized["kpis"]["mean_total_cost"] == 1234.5
        assert finalized["plan_md_path"] is None
        assert Path(finalized["report_md_path"]).read_text(encoding="utf-8").startswith("# Final report")

    asyncio.run(run_test())


def test_pause_and_cancel_tools_stop_work_before_changing_status(tmp_path: Path) -> None:
    """The manager has explicit user-facing pause and cancellation operations."""

    async def run_test() -> None:
        tools = _tools(tmp_path)
        created = json.loads(
            await tools["create_experiment"].ainvoke({"name": "Policy search", "slug": "policy-search"})
        )

        development = json.loads(
            await tools["dispatch_experiment_development"].ainvoke(
                {"experiment_id": created["id"], "prompt": "Develop the policy."}
            )
        )
        paused = json.loads(await tools["pause_experiment"].ainvoke({"experiment_id": created["id"]}))

        assert paused["status"] == "DRAFT"
        activity = json.loads(await tools["get_experiment_activity"].ainvoke({"experiment_id": created["id"]}))
        assert activity["developer_jobs"][0]["run_id"] == development["job"]["run_id"]
        assert activity["developer_jobs"][0]["status"] == "CANCELLED"

        cancelled = json.loads(await tools["cancel_experiment"].ainvoke({"experiment_id": created["id"]}))
        assert cancelled["status"] == "FAIL"

    asyncio.run(run_test())


def test_experiment_tools_return_unknown_experiment_errors(tmp_path: Path) -> None:
    """Unknown experiment IDs return recoverable results from every experiment tool."""

    async def run_test() -> None:
        tools = _tools(tmp_path)
        experiment_id = "experiment-missing"
        calls = {
            "get_experiment": {"experiment_id": experiment_id},
            "get_experiment_activity": {"experiment_id": experiment_id},
            "update_experiment": {"experiment_id": experiment_id, "name": "Missing experiment"},
            "pause_experiment": {"experiment_id": experiment_id},
            "cancel_experiment": {"experiment_id": experiment_id},
            "finalize_experiment": {
                "experiment_id": experiment_id,
                "status": "FAIL",
                "report_markdown": "# Failed experiment",
                "kpis": {},
            },
            "dispatch_experiment_research": {
                "experiment_id": experiment_id,
                "prompt": "Research the policy.",
            },
            "dispatch_experiment_development": {
                "experiment_id": experiment_id,
                "prompt": "Develop the policy.",
            },
            "continue_experiment_job": {
                "experiment_id": experiment_id,
                "run_id": "subagent-run-missing",
                "prompt": "Continue the policy work.",
            },
        }
        expected = {
            "found": False,
            "error": f"Experiment {experiment_id} was not found.",
            "experiment_id": experiment_id,
            "suggested_action": "List experiments and retry with a current experiment ID.",
        }

        for tool_name, arguments in calls.items():
            result = json.loads(await tools[tool_name].ainvoke(arguments))
            assert result == expected

        missing_parent = json.loads(
            await tools["create_experiment"].ainvoke(
                {"name": "Child policy", "slug": "child-policy", "parent_id": experiment_id}
            )
        )
        assert missing_parent == expected

    asyncio.run(run_test())


def test_create_experiment_tool_returns_validation_errors(tmp_path: Path) -> None:
    """Invalid and duplicate slugs return corrective creation guidance."""

    async def run_test() -> None:
        tools = _tools(tmp_path)

        invalid = json.loads(
            await tools["create_experiment"].ainvoke({"name": "Invalid policy", "slug": "nested/policy"})
        )
        created = json.loads(
            await tools["create_experiment"].ainvoke({"name": "Policy search", "slug": "policy-search"})
        )
        parent_required = json.loads(
            await tools["create_experiment"].ainvoke({"name": "Follow-up policy", "slug": "follow-up-policy"})
        )
        duplicate = json.loads(
            await tools["create_experiment"].ainvoke(
                {"name": "Duplicate policy", "slug": "policy-search", "parent_id": created["id"]}
            )
        )

        assert invalid["created"] is False
        assert invalid["error"] == "Experiment slug must be one non-empty relative path segment."
        assert duplicate["created"] is False
        assert "artifact paths already exist" in duplicate["error"]
        assert invalid["suggested_action"] == duplicate["suggested_action"]
        assert parent_required == {
            "created": False,
            "error": "A parent experiment is required after the first experiment.",
            "slug": "follow-up-policy",
            "parent_id": None,
            "available_parent_ids": [created["id"]],
            "suggested_action": "Choose an existing experiment as parent_id and retry.",
        }

    asyncio.run(run_test())


def test_update_experiment_tool_updates_metadata_and_returns_validation_errors(tmp_path: Path) -> None:
    """The manager can rename and reparent experiments without corrupting lineage."""

    async def run_test() -> None:
        tools = _tools(tmp_path)
        root = json.loads(await tools["create_experiment"].ainvoke({"name": "Root", "slug": "root"}))
        first_branch = json.loads(
            await tools["create_experiment"].ainvoke(
                {"name": "First branch", "slug": "first-branch", "parent_id": root["id"]}
            )
        )
        second_branch = json.loads(
            await tools["create_experiment"].ainvoke(
                {"name": "Second branch", "slug": "second-branch", "parent_id": root["id"]}
            )
        )

        updated = json.loads(
            await tools["update_experiment"].ainvoke(
                {
                    "experiment_id": first_branch["id"],
                    "name": "Renamed branch",
                    "parent_id": second_branch["id"],
                }
            )
        )
        missing_fields = json.loads(await tools["update_experiment"].ainvoke({"experiment_id": first_branch["id"]}))
        cycle = json.loads(
            await tools["update_experiment"].ainvoke({"experiment_id": root["id"], "parent_id": first_branch["id"]})
        )

        assert updated["name"] == "Renamed branch"
        assert updated["parent_id"] == second_branch["id"]
        assert missing_fields["updated"] is False
        assert "at least one experiment field" in missing_fields["error"]
        assert cycle["updated"] is False
        assert "cannot be its own ancestor" in cycle["error"]

    asyncio.run(run_test())


def test_update_experiment_tool_forbids_unrecognized_fields(tmp_path: Path) -> None:
    """The update schema cannot be used to smuggle in a status change."""
    tools = _tools(tmp_path)
    schema = tools["update_experiment"].args_schema

    assert schema is not None
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        schema.model_validate(
            {
                "experiment_id": "experiment-1",
                "status": "DEVELOP",
            }
        )


def test_finalize_experiment_tool_returns_validation_error(tmp_path: Path) -> None:
    """Expected finalization errors return to the manager without ending its turn."""

    async def run_test() -> None:
        tools = _tools(tmp_path)
        created = json.loads(
            await tools["create_experiment"].ainvoke({"name": "Policy search", "slug": "policy-search"})
        )
        experiment_id = created["id"]
        # Omitted success KPIs must become a recoverable tool result.
        result = json.loads(
            await tools["finalize_experiment"].ainvoke(
                {
                    "experiment_id": experiment_id,
                    "status": "SUCCESS",
                    "report_markdown": "# Incomplete report",
                    "kpis": {},
                }
            )
        )

        assert result["finalized"] is False
        assert "require all evaluation KPIs" in result["error"]
        experiment = json.loads(await tools["get_experiment"].ainvoke({"experiment_id": experiment_id}))
        assert experiment["status"] == "DRAFT"
        assert experiment["plan_md_path"] is not None

    asyncio.run(run_test())


def _experiment_registry(path: Path) -> Registry[Experiment]:
    """Build an isolated experiment registry."""
    return Registry(path, record_type=Experiment, key=lambda experiment: experiment.id)


def test_experiment_tools_dispatch_and_resolve_job_activity(tmp_path: Path) -> None:
    """Agent tools dispatch linked work and return joined experiment activity."""

    async def run_test() -> None:
        tools = _tools(tmp_path)
        created = json.loads(
            await tools["create_experiment"].ainvoke({"name": "Policy search", "slug": "policy-search"})
        )
        experiment_id = created["id"]

        research = json.loads(
            await tools["dispatch_experiment_research"].ainvoke(
                {"experiment_id": experiment_id, "prompt": "Research inventory policies."}
            )
        )
        await tools["pause_experiment"].ainvoke({"experiment_id": experiment_id})
        development = json.loads(
            await tools["dispatch_experiment_development"].ainvoke(
                {"experiment_id": experiment_id, "prompt": "Implement the selected policy."}
            )
        )
        activity = json.loads(await tools["get_experiment_activity"].ainvoke({"experiment_id": experiment_id}))

        assert research["experiment"]["status"] == "RESEARCH"
        assert development["experiment"]["status"] == "DEVELOP"
        for result in (research, development):
            assert "Return control to the user without waiting or polling" in result["message"]
            assert "The judge will evaluate the completed job" in result["message"]
            assert "owning services will apply the next action" in result["message"]
        assert activity["researcher_jobs"][0]["run_id"] == research["job"]["run_id"]
        assert activity["researcher_jobs"][0]["status"] == "CANCELLED"
        assert activity["developer_jobs"] == [development["job"]]

    asyncio.run(run_test())


def test_dispatch_tool_rejects_active_opposite_role(tmp_path: Path) -> None:
    """Manager tools return a corrective result instead of mixing worker roles."""

    async def run_test() -> None:
        tools = _tools(tmp_path)
        created = json.loads(
            await tools["create_experiment"].ainvoke({"name": "Policy search", "slug": "policy-search"})
        )
        await tools["dispatch_experiment_research"].ainvoke(
            {"experiment_id": created["id"], "prompt": "Research inventory policies."}
        )

        rejected = json.loads(
            await tools["dispatch_experiment_development"].ainvoke(
                {"experiment_id": created["id"], "prompt": "Implement the policy."}
            )
        )

        assert rejected["scheduled"] is False
        assert rejected["stage"] == "development"
        assert "researcher work is active" in rejected["error"]
        assert "Wait for or stop" in rejected["suggested_action"]

    asyncio.run(run_test())


def test_disabled_research_returns_guidance_without_changing_experiment(tmp_path: Path) -> None:
    """Disabled research creates no job and applies no lifecycle transition."""

    async def run_test() -> None:
        message = "Research is disabled; continue without this step."
        tools = _tools(tmp_path, disabled_research=message)
        created = json.loads(
            await tools["create_experiment"].ainvoke({"name": "Policy search", "slug": "policy-search"})
        )

        response = json.loads(
            await tools["dispatch_experiment_research"].ainvoke(
                {"experiment_id": created["id"], "prompt": "Research inventory policies."}
            )
        )
        activity = json.loads(await tools["get_experiment_activity"].ainvoke({"experiment_id": created["id"]}))

        assert response == {
            "scheduled": False,
            "disabled": True,
            "stage": "research",
            "message": message,
        }
        assert activity["experiment"]["status"] == "DRAFT"
        assert activity["researcher_jobs"] == []

    asyncio.run(run_test())


def test_disabled_development_returns_guidance_without_changing_experiment(tmp_path: Path) -> None:
    """Disabled development creates no job and applies no lifecycle transition."""

    async def run_test() -> None:
        message = "Development is disabled; configure a developer before continuing."
        tools = _tools(tmp_path, disabled_development=message)
        created = json.loads(
            await tools["create_experiment"].ainvoke({"name": "Policy search", "slug": "policy-search"})
        )

        response = json.loads(
            await tools["dispatch_experiment_development"].ainvoke(
                {"experiment_id": created["id"], "prompt": "Implement the policy."}
            )
        )

        assert response == {
            "scheduled": False,
            "disabled": True,
            "stage": "development",
            "message": message,
        }
        experiment = json.loads(await tools["get_experiment"].ainvoke({"experiment_id": created["id"]}))
        assert experiment["status"] == "DRAFT"

    asyncio.run(run_test())


def test_dispatch_experiment_tools_can_restart_terminal_experiments(tmp_path: Path) -> None:
    """A new dispatch can move a terminal experiment back into active work."""

    async def run_test() -> None:
        tools = _tools(tmp_path)
        created = json.loads(
            await tools["create_experiment"].ainvoke({"name": "Policy search", "slug": "policy-search"})
        )
        experiment_id = created["id"]
        await tools["finalize_experiment"].ainvoke(
            {
                "experiment_id": experiment_id,
                "status": "FAIL",
                "report_markdown": "# Failed experiment",
                "kpis": {},
            }
        )

        calls = {
            "dispatch_experiment_research": ("research", "RESEARCH"),
            "dispatch_experiment_development": ("development", "DEVELOP"),
        }
        for index, (tool_name, (stage, requested_status)) in enumerate(calls.items()):
            result = json.loads(
                await tools[tool_name].ainvoke({"experiment_id": experiment_id, "prompt": f"Start {stage}."})
            )
            assert result["job"]["subagent"] == ("researcher" if stage == "research" else "developer")
            assert result["experiment"]["status"] == requested_status
            if index == 0:
                await tools["pause_experiment"].ainvoke({"experiment_id": experiment_id})
                await tools["finalize_experiment"].ainvoke(
                    {
                        "experiment_id": experiment_id,
                        "status": "FAIL",
                        "report_markdown": "# Failed experiment",
                        "kpis": {},
                    }
                )

    asyncio.run(run_test())


def test_continue_experiment_job_returns_validation_error(tmp_path: Path) -> None:
    """Invalid continuation is returned as a tool result instead of escaping."""

    async def run_test() -> None:
        tools = _tools(tmp_path)
        created = json.loads(
            await tools["create_experiment"].ainvoke({"name": "Policy search", "slug": "policy-search"})
        )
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
