"""Tests for experiment registry and service behavior."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import pytest
from pydantic import ValidationError

from inventory_lab.config import load_scenario
from inventory_lab_assistant.experiments import (
    Experiment,
    ExperimentService,
    ExperimentStatus,
    InvalidExperimentTransitionError,
    Stop,
)
from inventory_lab_assistant.experiments.events import ExperimentResultsChanged, ExperimentStatusChanged
from inventory_lab_assistant.experiments.service import (
    ALLOWED_TRANSITIONS,
    EXPERIMENT_ID_METADATA_KEY,
    EXPERIMENT_JOB_ROLE_METADATA_KEY,
)
from inventory_lab_assistant.subagents import SubagentJob
from inventory_lab_assistant.utilities.eventbus import EventBus
from inventory_lab_assistant.utilities.registry import Registry


def test_experiment_stop_event_topic() -> None:
    """The typed experiment stop event exposes the service stop topic."""
    assert Stop.topic == "experiments.stop"


@pytest.fixture(autouse=True)
def _use_temporary_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run experiment artifact tests inside their isolated workspace."""
    monkeypatch.chdir(tmp_path)


class _FakeSubagents:
    """Persist fake subagent jobs for experiment integration tests."""

    def __init__(self) -> None:
        self.jobs: dict[str, SubagentJob] = {}
        self.dispatches: list[dict[str, object]] = []

    async def dispatch(
        self,
        subagent_name: str,
        task: str,
        *,
        thread_id: str | None = None,
        launch_metadata: dict[str, object] | None = None,
        parent_run_id: str | None = None,
    ) -> SubagentJob:
        """Create a fake persisted subagent job."""
        job = SubagentJob(
            subagent=subagent_name,
            thread_id=thread_id or f"{subagent_name}-thread",
            prompt=task,
            launch_metadata=launch_metadata or {},
            parent_run_id=parent_run_id,
        )
        self.jobs[job.run_id] = job
        self.dispatches.append(
            {
                "subagent_name": subagent_name,
                "task": task,
                "thread_id": thread_id,
                "launch_metadata": launch_metadata,
            }
        )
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
        """Create a continuation run for a fake job."""
        original = self.jobs[run_id]
        return await self.dispatch(
            original.subagent,
            prompt,
            thread_id=original.thread_id,
            launch_metadata=original.launch_metadata,
            parent_run_id=run_id,
        )


def _service(
    tmp_path: Path,
    event_bus: EventBus | None = None,
    subagents: _FakeSubagents | None = None,
) -> ExperimentService:
    """Build an isolated experiment service."""
    return ExperimentService(
        registry=_experiment_registry(tmp_path / "experiments"),
        repo_root=tmp_path,
        workspace_root=tmp_path / "agent-state" / "experiment-workspaces",
        subagents=subagents,  # type: ignore[arg-type]
        event_bus=event_bus,
    )


def _experiment_registry(path: Path) -> Registry[Experiment]:
    """Build an isolated experiment registry."""
    return Registry(path, record_type=Experiment, key=lambda experiment: experiment.id)


def _claim_baseline_run(service: ExperimentService, experiment: Experiment) -> str:
    run_id = "r1"
    assert experiment.plan_md_path is not None
    experiment.plan_md_path.write_text("# Approved plan\n", encoding="utf-8")
    service.write_run_spec(
        experiment.id,
        {
            "schema_version": 1,
            "mode": "evaluate",
            "metadata": {"experiment_id": experiment.id},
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
        },
    )
    service.claim_run(experiment.id, run_id)
    assert experiment.workspace_path is not None
    artifact = experiment.workspace_path / "runs" / run_id / "results.json"
    artifact.write_text("{}\n", encoding="utf-8")
    service.register_run_receipt(
        experiment.id,
        run_id,
        artifact_paths=[f"runs/{run_id}/results.json"],
    )
    return run_id


def _local_policy_spec(experiment_id: str) -> dict[str, object]:
    source = b"def build_policy(context, parameters, assets):\n    return lambda state: None\n"
    asset = b'{"destination_node":"warehouse_0","sku_id":1001}\n'
    return {
        "schema_version": 1,
        "mode": "evaluate",
        "metadata": {"experiment_id": experiment_id},
        "base_seed": 7,
        "horizon": 2,
        "scenario": {"id": "baseline"},
        "scenario_digest": load_scenario("baseline").digest,
        "policy": {
            "kind": "local_python_policy",
            "source": {
                "path": "runs/inputs/policy.py",
                "digest": hashlib.sha256(source).hexdigest(),
            },
            "parameters": {"nested": {"thresholds": [1.0, 2.0]}},
            "assets": {
                "selection": {
                    "path": "runs/inputs/selection.json",
                    "digest": hashlib.sha256(asset).hexdigest(),
                }
            },
        },
        "runtime": {"device": "cpu", "num_envs": 1},
        "tracking": {"backends": []},
        "treatment": {"kind": "none"},
        "artifacts": {"run_output_dir": "runs/r1/output"},
        "evaluation_protocol": {
            "num_episodes": 2,
            "episode_seeds": [101, 102],
            "measurement_steps": 2,
            "metrics": ["total_cost"],
        },
    }


def _write_local_policy_inputs(experiment: Experiment) -> tuple[Path, Path]:
    assert experiment.workspace_path is not None
    inputs = experiment.workspace_path / "runs" / "inputs"
    inputs.mkdir()
    source = inputs / "policy.py"
    asset = inputs / "selection.json"
    source.write_bytes(b"def build_policy(context, parameters, assets):\n    return lambda state: None\n")
    asset.write_bytes(b'{"destination_node":"warehouse_0","sku_id":1001}\n')
    return source, asset


@pytest.mark.parametrize("changed_input", ["source", "asset"])
def test_local_policy_input_change_after_draft_blocks_claim(tmp_path: Path, changed_input: str) -> None:
    service = _service(tmp_path)
    experiment = service.create(name="Local policy", slug="local-policy")
    assert experiment.plan_md_path is not None and experiment.workspace_path is not None
    experiment.plan_md_path.write_text("# Approved plan\n", encoding="utf-8")
    source, asset = _write_local_policy_inputs(experiment)
    service.write_run_spec(experiment.id, _local_policy_spec(experiment.id))

    (source if changed_input == "source" else asset).write_bytes(b"changed\n")

    with pytest.raises(ValueError, match="digest mismatch"):
        service.claim_run(experiment.id, "r1")
    assert not (experiment.workspace_path / "runs" / "r1").exists()


@pytest.mark.parametrize("changed_input", ["source", "asset"])
def test_local_policy_input_change_after_claim_blocks_snapshot_load(tmp_path: Path, changed_input: str) -> None:
    service = _service(tmp_path)
    experiment = service.create(name="Local policy", slug="local-policy")
    assert experiment.plan_md_path is not None
    experiment.plan_md_path.write_text("# Approved plan\n", encoding="utf-8")
    source, asset = _write_local_policy_inputs(experiment)
    service.write_run_spec(experiment.id, _local_policy_spec(experiment.id))
    service.claim_run(experiment.id, "r1")

    (source if changed_input == "source" else asset).write_bytes(b"changed\n")

    with pytest.raises(ValueError, match="digest mismatch"):
        service.load_run_spec(experiment.id, run_id="r1")


@pytest.mark.parametrize("invalid_kind", ["missing", "directory", "symlink"])
def test_local_policy_inputs_fail_closed_at_draft_write(tmp_path: Path, invalid_kind: str) -> None:
    service = _service(tmp_path)
    experiment = service.create(name="Local policy", slug="local-policy")
    source, asset = _write_local_policy_inputs(experiment)
    if invalid_kind == "missing":
        source.unlink()
    elif invalid_kind == "directory":
        asset.unlink()
        asset.mkdir()
    else:
        outside = tmp_path / "outside.py"
        outside.write_bytes(source.read_bytes())
        source.unlink()
        source.symlink_to(outside)

    with pytest.raises(ValueError):
        service.write_run_spec(experiment.id, _local_policy_spec(experiment.id))
    assert experiment.run_spec_path is not None and not experiment.run_spec_path.exists()


def test_service_enforces_experiment_lifecycle(tmp_path: Path) -> None:
    """Only documented lifecycle transitions are accepted."""
    service = _service(tmp_path)
    experiment = service.create(name="Policy search", slug="policy-search")

    with pytest.raises(InvalidExperimentTransitionError, match="DRAFT to EVALUATE"):
        service.set_status(experiment.id, ExperimentStatus.EVALUATE)

    expected = [
        ExperimentStatus.RESEARCH,
        ExperimentStatus.DEVELOP,
        ExperimentStatus.EVALUATE,
        ExperimentStatus.RESEARCH,
        ExperimentStatus.DEVELOP,
        ExperimentStatus.EVALUATE,
    ]
    for status in expected:
        assert service.set_status(experiment.id, status).status is status

    with pytest.raises(ValueError, match="finalize_experiment"):
        service.set_status(experiment.id, ExperimentStatus.SUCCESS)


def test_service_allows_research_to_be_skipped(tmp_path: Path) -> None:
    """A complete draft plan may proceed directly to development."""
    service = _service(tmp_path)
    experiment = service.create(name="Direct development", slug="direct-development")

    updated = service.set_status(experiment.id, ExperimentStatus.DEVELOP)

    assert ExperimentStatus.DEVELOP in ALLOWED_TRANSITIONS[ExperimentStatus.DRAFT]
    assert updated.status is ExperimentStatus.DEVELOP


def test_setting_current_status_is_idempotent(tmp_path: Path) -> None:
    """Reapplying the current status returns the existing record."""
    service = _service(tmp_path)
    experiment = service.create(name="Baseline", slug="baseline")

    unchanged = service.set_status(experiment.id, ExperimentStatus.DRAFT)

    assert unchanged == experiment


def test_child_experiment_requires_existing_parent(tmp_path: Path) -> None:
    """Experiment lineage cannot reference a missing parent."""
    service = _service(tmp_path)

    with pytest.raises(KeyError, match="missing-parent"):
        service.create(name="Child", slug="child", parent_id="missing-parent")

    parent = service.create(name="Parent", slug="parent")
    child = service.create(name="Child", slug="child", parent_id=parent.id)
    assert child.parent_id == parent.id


def test_service_creates_standard_artifacts(tmp_path: Path) -> None:
    """Creation materializes and persists the standard experiment artifacts."""
    service = _service(tmp_path)
    created = service.create(name="Policy search", slug="policy-search")

    assert created.src_dir_path == tmp_path / "src" / "policy-search"
    assert created.plan_md_path == tmp_path / "plans" / "policy-search.md"
    workspace = tmp_path / "agent-state" / "experiment-workspaces" / "policy-search"
    assert created.workspace_path == workspace
    assert created.run_spec_path == workspace / "run.yaml"
    assert created.run_dir_path == workspace / "runs"
    assert created.report_md_path == workspace / "reports" / "final-report.md"
    assert created.src_dir_path.is_dir()
    assert created.plan_md_path.is_file()
    assert created.run_dir_path.is_dir()
    assert created.report_md_path.parent.is_dir()
    assert not created.report_md_path.exists()

    restored = service.get(created.id)
    assert restored == created
    assert created.created_at == created.updated_at
    assert created.created_at.utcoffset() is not None


def test_service_uses_configured_repository_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Experiment artifacts use the service repository regardless of process cwd."""
    service = _service(tmp_path)
    other_cwd = tmp_path / "other"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    created = service.create(name="Nested", slug="nested")

    assert created.src_dir_path == tmp_path / "src" / "nested"


@pytest.mark.parametrize("slug", ["", ".", "..", "nested/experiment"])
def test_service_rejects_invalid_slugs(tmp_path: Path, slug: str) -> None:
    """Experiment slugs must stay within the standard artifact directories."""
    service = _service(tmp_path)

    with pytest.raises(ValueError, match="one non-empty relative path segment"):
        service.create(name="Invalid", slug=slug)


@pytest.mark.parametrize(
    "existing_path",
    [Path("src/baseline"), Path("plans/baseline.md"), Path("agent-state/experiment-workspaces/baseline")],
)
def test_service_rejects_slug_with_existing_artifact_path(tmp_path: Path, existing_path: Path) -> None:
    """An existing standard artifact path means the slug is already in use."""
    path = tmp_path / existing_path
    if path.suffix:
        path.parent.mkdir(parents=True)
        path.touch()
    else:
        path.mkdir(parents=True)
    service = _service(tmp_path)

    with pytest.raises(FileExistsError, match="slug 'baseline' is not unique"):
        service.create(name="Baseline", slug="baseline")

    assert service.list_all() == []
    assert not (tmp_path / "src" / "baseline").exists() or existing_path == Path("src/baseline")
    assert not (tmp_path / "plans" / "baseline.md").exists() or existing_path == Path("plans/baseline.md")
    workspace = tmp_path / "agent-state" / "experiment-workspaces" / "baseline"
    assert not workspace.exists() or existing_path == Path("agent-state/experiment-workspaces/baseline")


def test_experiment_dispatch_links_jobs_and_resolves_activity(tmp_path: Path) -> None:
    """Experiment dispatch records routing metadata, role history, and resolved job state."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Policy search", slug="policy-search")

        research = await service.dispatch_researcher(
            experiment.id,
            "Research inventory policies.",
            launch_metadata={"assistant_thread_id": "manager-thread"},
        )
        development = await service.dispatch_developer(
            experiment.id,
            "Implement the selected policy.",
            thread_id="developer-thread",
            launch_metadata={"assistant_thread_id": "manager-thread"},
        )
        second_development = await service.dispatch_developer(
            experiment.id,
            "Run the evaluation fixes.",
            thread_id="developer-thread",
        )

        activity = service.get_activity(experiment.id)

        assert activity.experiment.status is ExperimentStatus.DEVELOP
        assert activity.researcher_jobs == [research]
        assert activity.developer_jobs == [development, second_development]
        assert research.launch_metadata == {
            "assistant_thread_id": "manager-thread",
            EXPERIMENT_ID_METADATA_KEY: experiment.id,
            EXPERIMENT_JOB_ROLE_METADATA_KEY: "researcher",
        }
        assert development.launch_metadata[EXPERIMENT_ID_METADATA_KEY] == experiment.id
        assert development.launch_metadata[EXPERIMENT_JOB_ROLE_METADATA_KEY] == "developer"

    asyncio.run(run_test())


def test_dashboard_summaries_and_activity_include_live_state_and_documents(tmp_path: Path) -> None:
    """Dashboard queries expose active work and rendered experiment documents."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Policy search", slug="policy-search")
        experiment.plan_md_path.write_text("# Plan\n\nTry policy A.", encoding="utf-8")
        experiment.report_md_path.write_text("# Report\n\nPromising results.", encoding="utf-8")

        summary_before = service.list_summaries()[0]
        await service.dispatch_developer(experiment.id, "Implement policy A.")
        summary_after = service.list_summaries()[0]
        activity = service.get_activity(experiment.id)

        assert summary_before.is_running is False
        assert summary_after.is_running is True
        assert activity.plan_markdown == "# Plan\n\nTry policy A."
        assert activity.report_markdown == "# Report\n\nPromising results."

    asyncio.run(run_test())


def test_service_finalizes_report_and_evaluation_results(tmp_path: Path) -> None:
    """Finalization promotes metrics, writes the report, preserves the plan, and publishes events."""

    async def run_test() -> None:
        event_bus = EventBus()
        service = _service(tmp_path, event_bus)
        experiment = service.create(name="Policy search", slug="policy-search")
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)
        service.set_status(experiment.id, ExperimentStatus.EVALUATE)
        claimed_run_id = _claim_baseline_run(service, experiment)
        result_event = event_bus.wait_for(ExperimentResultsChanged)
        status_event = event_bus.wait_for(ExperimentStatusChanged)

        updated = service.finalize(
            experiment.id,
            status=ExperimentStatus.SUCCESS,
            report_markdown="# Final report\n\nThe policy improved cost.",
            metrics=dict(
                mean_total_cost=1234.5,
                mean_fill_rate_percentage=98.7,
                mean_service_level_percentage=97.2,
                total_cost_std=45.6,
                cvar_95_total_cost=1400.0,
            ),
            claimed_run_id=claimed_run_id,
        )

        assert updated.status is ExperimentStatus.SUCCESS
        assert updated.metrics["mean_total_cost"] == 1234.5
        assert updated.metrics["mean_fill_rate_percentage"] == 98.7
        assert updated.metrics["mean_service_level_percentage"] == 97.2
        assert updated.metrics["total_cost_std"] == 45.6
        assert updated.metrics["cvar_95_total_cost"] == 1400.0
        assert updated.plan_md_path == experiment.plan_md_path
        assert experiment.plan_md_path is not None
        assert experiment.plan_md_path.exists()
        assert experiment.report_md_path is not None
        assert experiment.report_md_path == experiment.workspace_path / "reports" / "final-report.md"
        assert experiment.report_md_path.read_text(encoding="utf-8") == "# Final report\n\nThe policy improved cost.\n"
        results = await result_event
        assert results.payload["id"] == experiment.id
        assert results.payload["metrics"] == updated.metrics
        assert "kpis" not in results.payload
        terminal_event = await status_event
        assert terminal_event.payload["status"] == "SUCCESS"
        assert terminal_event.payload["metrics"] == updated.metrics
        assert "kpis" not in terminal_event.payload
        assert terminal_event.payload["previous_status"] == "EVALUATE"
        assert service.get(experiment.id) == updated

    asyncio.run(run_test())


def test_successful_finalization_requires_all_metrics(tmp_path: Path) -> None:
    """A successful report cannot be persisted without the complete KPI summary."""
    service = _service(tmp_path)
    experiment = service.create(name="Policy search", slug="policy-search")
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    service.set_status(experiment.id, ExperimentStatus.EVALUATE)
    claimed_run_id = _claim_baseline_run(service, experiment)

    with pytest.raises(ValueError, match="mean_service_level_percentage"):
        service.finalize(
            experiment.id,
            status=ExperimentStatus.SUCCESS,
            report_markdown="# Final report",
            metrics=dict(
                mean_total_cost=1234.5,
                mean_fill_rate_percentage=98.7,
                total_cost_std=45.6,
                cvar_95_total_cost=1400.0,
            ),
            claimed_run_id=claimed_run_id,
        )

    assert service.get(experiment.id).status is ExperimentStatus.EVALUATE
    assert experiment.plan_md_path is not None and experiment.plan_md_path.exists()
    assert experiment.report_md_path is not None and not experiment.report_md_path.exists()


def test_failed_finalization_accepts_partial_metrics(tmp_path: Path) -> None:
    """A failed experiment preserves available evaluation evidence without inventing KPIs."""
    service = _service(tmp_path)
    experiment = service.create(name="Failed policy", slug="failed-policy")
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    service.set_status(experiment.id, ExperimentStatus.EVALUATE)

    updated = service.finalize(
        experiment.id,
        status=ExperimentStatus.FAIL,
        report_markdown="# Failure report\n\nEvaluation stopped early.",
        metrics=dict(mean_total_cost=1234.5),
    )

    assert updated.status is ExperimentStatus.FAIL
    assert updated.metrics["mean_total_cost"] == 1234.5
    assert "mean_fill_rate_percentage" not in updated.metrics


def test_finalization_validates_kpi_ranges_before_writing_artifacts(tmp_path: Path) -> None:
    """Invalid evaluation values leave the experiment and report artifacts unchanged."""
    service = _service(tmp_path)
    experiment = service.create(name="Policy search", slug="policy-search")
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    service.set_status(experiment.id, ExperimentStatus.EVALUATE)

    with pytest.raises(ValueError, match="mean_fill_rate_percentage"):
        service.finalize(experiment.id, status=ExperimentStatus.FAIL,
                         report_markdown="# Invalid", metrics={"mean_fill_rate_percentage": 101})

    assert service.get(experiment.id).status is ExperimentStatus.EVALUATE
    assert experiment.plan_md_path is not None and experiment.plan_md_path.exists()
    assert experiment.report_md_path is not None and not experiment.report_md_path.exists()


def test_development_dispatch_can_skip_research(tmp_path: Path) -> None:
    """Development dispatch accepts a draft with no research jobs."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Direct development", slug="direct-development")

        development = await service.dispatch_developer(experiment.id, "Implement the completed plan.")
        activity = service.get_activity(experiment.id)

        assert activity.experiment.status is ExperimentStatus.DEVELOP
        assert activity.researcher_jobs == []
        assert activity.developer_jobs == [development]

    asyncio.run(run_test())


def test_continuing_experiment_job_appends_role_history(tmp_path: Path) -> None:
    """An interrupted job continuation remains linked under the original experiment role."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Policy search", slug="policy-search")
        original = await service.dispatch_researcher(experiment.id, "Research policies.")

        continued = await service.continue_job(experiment.id, original.run_id, "Finish the report.")

        activity = service.get_activity(experiment.id)
        assert activity.researcher_jobs == [original, continued]
        assert continued.parent_run_id == original.run_id
        assert continued.launch_metadata[EXPERIMENT_ID_METADATA_KEY] == experiment.id

    asyncio.run(run_test())


def test_experiment_rejects_unlinked_job_continuation(tmp_path: Path) -> None:
    """Experiment continuation cannot attach a run owned by another workflow."""
    service = _service(tmp_path, subagents=_FakeSubagents())
    experiment = service.create(name="Policy search", slug="policy-search")

    with pytest.raises(ValueError, match="not linked"):
        asyncio.run(service.continue_job(experiment.id, "missing-run", "continue"))


def test_status_event_includes_previous_status(tmp_path: Path) -> None:
    """Lifecycle events identify both sides of a transition."""

    async def run_test() -> None:
        event_bus = EventBus()
        service = _service(tmp_path, event_bus)
        experiment = service.create(name="Policy search", slug="policy-search")
        event_future = event_bus.wait_for(ExperimentStatusChanged)

        service.set_status(experiment.id, ExperimentStatus.RESEARCH)
        event = await event_future

        assert event.payload["id"] == experiment.id
        assert event.payload["previous_status"] == "DRAFT"
        assert event.payload["status"] == "RESEARCH"
        assert service.get(experiment.id).updated_at >= experiment.created_at

    asyncio.run(run_test())


def test_service_uses_default_reconcile_and_closes(tmp_path: Path) -> None:
    """Experiment startup needs no reconciliation and shutdown publishes its stop event."""

    async def run_test() -> None:
        event_bus = EventBus()
        service = _service(tmp_path, event_bus)

        assert await service.reconcile() is None
        stop_future = event_bus.wait_for("experiments.stop")
        await service.close()
        assert (await stop_future).topic == "experiments.stop"

    asyncio.run(run_test())


@pytest.mark.parametrize("explicit", [True, False])
def test_experiment_service_uses_configured_catalog(tmp_path: Path, monkeypatch, explicit: bool) -> None:
    from inventory_lab_assistant import config

    runtime_config = config.get_config().model_copy(deep=True)
    runtime_config.experiments = config.ExperimentConfig.model_validate({"metric_catalog": {"metrics": [
        {"key": "reward", "label": "Reward", "format": "number", "direction": "maximize",
         "display_order": 2, "leaderboard_priority": 1, "maximum": 10},
        {"key": "latency", "label": "Latency", "format": "number", "direction": "none", "display_order": 0},
    ]}})
    monkeypatch.setattr(config, "get_config", lambda: runtime_config)
    if explicit:
        service = ExperimentService.from_config(
            runtime_config.experiments, registry_path=tmp_path / "registry", repo_root=tmp_path,
            workspace_root=tmp_path / "workspace",
        )
    else:
        from inventory_lab_assistant.experiments import service as service_module

        monkeypatch.setattr(service_module, "EXPERIMENT_STORE", tmp_path / "registry")
        service = ExperimentService.from_config()
    definitions = service.list_metric_definitions()
    assert [m.key for m in definitions] == ["latency", "reward"]
    definitions[1].maximum = 999
    definitions.clear()
    runtime_config.experiments.metric_catalog.metrics[0].maximum = 888
    runtime_config.experiments.metric_catalog.metrics.clear()
    assert service.list_metric_definitions()[1].maximum == 10


def test_experiment_service_explicit_empty_catalog_does_not_use_defaults(tmp_path: Path) -> None:
    from inventory_lab_assistant.config import ExperimentConfig
    from inventory_lab_assistant.experiment_metrics import MetricCatalog

    service = ExperimentService.from_config(
        ExperimentConfig(metric_catalog=MetricCatalog(metrics=[])),
        registry_path=tmp_path / "registry", repo_root=tmp_path, workspace_root=tmp_path / "workspace",
    )
    assert service.list_metric_definitions() == []


@pytest.mark.parametrize("value", [True, "1.2", None, float("nan"), float("inf"), -float("inf")])
def test_metric_model_rejects_non_json_numbers(value: object) -> None:
    with pytest.raises(ValidationError, match="finite JSON numbers"):
        Experiment(name="Invalid", metrics={"reward": value})


def test_metric_model_has_independent_mapping_and_no_legacy_contract() -> None:
    import inventory_lab_assistant.experiments as exports

    one, two = Experiment(name="One"), Experiment(name="Two")
    one.metrics["reward"] = 0
    assert two.metrics == {}
    assert not hasattr(exports, "ExperimentKPIs")
    with pytest.raises(ValidationError, match="Extra inputs"):
        Experiment(name="Legacy", kpis={})


@pytest.mark.parametrize("metrics", [
    {"unknown": 1}, {"mean_total_cost": True}, {"mean_total_cost": "1"},
    {"mean_total_cost": None}, {"mean_total_cost": float("nan")},
    {"mean_total_cost": float("inf")}, {"mean_total_cost": -float("inf")},
    {"mean_total_cost": -1}, {"mean_fill_rate_percentage": 101},
])
def test_invalid_metrics_preserve_all_observable_state(tmp_path: Path, monkeypatch, metrics) -> None:
    service = _service(tmp_path)
    experiment = service.create(name="Invalid", slug="invalid")
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    service.set_status(experiment.id, ExperimentStatus.EVALUATE)
    experiment.report_md_path.write_bytes(b"prior report")
    before = service.get(experiment.id).model_dump()
    events = []
    monkeypatch.setattr(service, "_publish", events.append)
    with pytest.raises(ValueError):
        service.finalize(experiment.id, status=ExperimentStatus.FAIL, report_markdown="new", metrics=metrics)
    assert service.get(experiment.id).model_dump() == before
    assert experiment.report_md_path.read_bytes() == b"prior report"
    assert events == []


@pytest.mark.parametrize("patch", [None, {}, {"mean_total_cost": 0}])
def test_finalization_merges_partial_values_and_preserves_omissions(tmp_path: Path, patch) -> None:
    service = _service(tmp_path)
    experiment = service.create(name="Merge", slug="merge")
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    record = service.set_status(experiment.id, ExperimentStatus.EVALUATE)
    record.metrics = {"mean_total_cost": 10, "mean_fill_rate_percentage": 100}
    service._registry.save(record)
    result = service.finalize(experiment.id, status=ExperimentStatus.FAIL, report_markdown="report", metrics=patch)
    assert result.metrics == {"mean_total_cost": 0.0 if patch else 10.0, "mean_fill_rate_percentage": 100.0}
    assert all(type(value) is float for value in result.metrics.values())
    assert service.get(experiment.id).metrics == result.metrics
    with pytest.raises(InvalidExperimentTransitionError):
        service.finalize(experiment.id, status=ExperimentStatus.FAIL, report_markdown="again")


def test_merged_existing_values_are_validated_against_catalog(tmp_path: Path) -> None:
    service = _service(tmp_path)
    experiment = service.create(name="Invalid merged", slug="merged")
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    record = service.set_status(experiment.id, ExperimentStatus.EVALUATE)
    record.metrics = {"mean_fill_rate_percentage": 101}
    service._registry.save(record)
    with pytest.raises(ValueError, match="mean_fill_rate_percentage"):
        service.finalize(experiment.id, status=ExperimentStatus.FAIL, report_markdown="report",
                         metrics={"mean_total_cost": 1})
    assert service.get(experiment.id) == record
    assert not record.report_md_path.exists()


@pytest.mark.parametrize("prior_report", [None, b"prior report"])
def test_registry_failure_rolls_back_report_and_keeps_detached_record(
    tmp_path: Path, monkeypatch, prior_report
) -> None:
    service = _service(tmp_path)
    experiment = service.create(name="Rollback", slug="rollback")
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    record = service.set_status(experiment.id, ExperimentStatus.EVALUATE)
    record.metrics = {"mean_total_cost": 10}
    service._registry.save(record)
    if prior_report is not None:
        record.report_md_path.write_bytes(prior_report)
    before = record.model_dump()
    events = []
    monkeypatch.setattr(service, "_publish", events.append)
    monkeypatch.setattr(service, "get", lambda _: record)

    def fail_save(replacement):
        assert replacement is not record
        assert replacement.metrics is not record.metrics
        assert replacement.status is ExperimentStatus.FAIL
        raise OSError("injected persistence failure")

    monkeypatch.setattr(service._registry, "save", fail_save)
    with pytest.raises(OSError, match="injected"):
        service.finalize(record.id, status=ExperimentStatus.FAIL, report_markdown="new", metrics={"mean_total_cost": 0})
    assert record.model_dump() == before
    assert service._registry.get(record.id).model_dump() == before
    assert (record.report_md_path.read_bytes() if record.report_md_path.exists() else None) == prior_report
    assert events == []


@pytest.mark.parametrize("empty", [False, True])
def test_custom_and_empty_catalog_success_keeps_receipt_and_terminal_gates(tmp_path: Path, empty: bool) -> None:
    from inventory_lab_assistant.experiment_metrics import MetricCatalog

    catalog = MetricCatalog.model_validate({"metrics": [] if empty else [
        {"key": "reward", "label": "Reward", "format": "number", "minimum": 0, "maximum": 10,
         "direction": "maximize", "display_order": 0, "leaderboard_priority": 1},
    ]})
    service = ExperimentService(registry=_experiment_registry(tmp_path / "registry"),
                                repo_root=tmp_path, workspace_root=tmp_path / "workspace", metric_catalog=catalog)
    experiment = service.create(name="Custom", slug="custom")
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    record = service.set_status(experiment.id, ExperimentStatus.EVALUATE)
    record.metrics = {} if empty else {"reward": 10}
    service._registry.save(record)
    with pytest.raises(ValueError, match="claimed_run_id"):
        service.finalize(record.id, status=ExperimentStatus.SUCCESS, report_markdown="report")
    with pytest.raises(ValueError, match="registered run receipt"):
        service.finalize(record.id, status=ExperimentStatus.SUCCESS, report_markdown="report", claimed_run_id="r1")
    run_id = _claim_baseline_run(service, experiment)
    result = service.finalize(
        record.id, status=ExperimentStatus.SUCCESS, report_markdown="report", claimed_run_id=run_id
    )
    assert result.metrics == record.metrics
    with pytest.raises(InvalidExperimentTransitionError):
        service.finalize(record.id, status=ExperimentStatus.SUCCESS, report_markdown="again", claimed_run_id=run_id)
