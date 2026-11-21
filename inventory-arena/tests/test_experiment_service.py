# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for experiment registry and service behavior."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evaluation_test_utils import record_evaluation
from inventory_arena.config import EvaluationConfig
from inventory_arena.services.eventbus import EventBus
from inventory_arena.services.experiments import (
    Experiment,
    ExperimentActionRejectedError,
    ExperimentNotFoundError,
    ExperimentParentRequiredError,
    ExperimentService,
    ExperimentStatus,
    Stop,
)
from inventory_arena.services.experiments.events import (
    ExperimentResultsChanged,
    ExperimentStatusChanged,
    ExperimentUpdated,
)
from inventory_arena.services.experiments.service import (
    ALLOWED_TRANSITIONS,
    EXPERIMENT_ID_METADATA_KEY,
    EXPERIMENT_JOB_ROLE_METADATA_KEY,
    JUDGE_ACTION_ID_METADATA_KEY,
)
from inventory_arena.services.experiments.steps import EXPERIMENT_STEPS, ExperimentStep
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import SubagentJob, SubagentJobStatus
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessBackend
from inventory_arena.services.subagents.backends.evaluation.contract import (
    EvaluationRequest,
    validate_evaluation_result,
)
from inventory_arena.services.subagents.backends.preparation import ExperimentTaskContext, PreparedExperimentTask


def test_experiment_stop_event_topic() -> None:
    """The typed experiment stop event exposes the service stop topic."""
    assert Stop.topic == "experiments.stop"


@pytest.fixture(autouse=True)
def _use_temporary_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run experiment artifact tests inside their isolated workspace."""
    monkeypatch.chdir(tmp_path)


class _FakeSubagents:
    """Persist fake subagent jobs for experiment integration tests."""

    def __init__(self, evaluation_config: EvaluationConfig | None = None) -> None:
        self.jobs: dict[str, SubagentJob] = {}
        self.dispatches: list[dict[str, object]] = []
        self.stopped_threads: list[tuple[str, str]] = []
        self._evaluation_backend = EvaluationProcessBackend(config=evaluation_config or EvaluationConfig())
        self._evaluation_backend.set_workspace_root(Path.cwd())

    def prepare_experiment_task(
        self,
        subagent_name: str,
        context: ExperimentTaskContext,
        *,
        prompt: str | None = None,
        thread_id: str | None = None,
    ) -> PreparedExperimentTask:
        """Use production evaluation preparation without launching a process."""
        if subagent_name == "evaluator":
            return self._evaluation_backend.prepare_experiment_task(context, prompt=prompt, thread_id=thread_id)
        if prompt is None or not prompt.strip():
            raise ValueError("Subagent dispatch requires a nonblank prompt.")
        return PreparedExperimentTask(task=prompt)

    def is_resumable(self, subagent_name: str) -> bool:
        """Keep command execution separate from resumable agent sessions."""
        return subagent_name != "evaluator"

    def set_workspace_root(self, workspace_root: Path) -> None:
        """Match backend path validation to the fixture's explicit project root."""
        self._evaluation_backend.set_workspace_root(workspace_root)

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
        if alive_only:
            jobs = [
                job
                for job in jobs
                if job.status in {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING, SubagentJobStatus.WAITING}
            ]
        if launch_metadata is None:
            return jobs
        return [
            job for job in jobs if all(job.launch_metadata.get(key) == value for key, value in launch_metadata.items())
        ]

    def validate_continuation(self, run_id: str) -> SubagentJob:
        """Check continuation eligibility before changing experiment evidence."""
        original = self.jobs[run_id]
        if original.status is not SubagentJobStatus.INTERRUPTED:
            raise ValueError(
                f"Only interrupted jobs can be continued. Job {run_id} has status {original.status.value}."
            )
        if original.resolution_run_id is not None:
            raise ValueError(f"Subagent job was already continued by {original.resolution_run_id}")
        if original.thread_id is None:
            raise ValueError(f"Interrupted subagent job has no thread ID: {run_id}")
        return original

    async def continue_interrupted_job(
        self,
        run_id: str,
        prompt: str,
        *,
        launch_metadata: dict[str, object] | None = None,
    ) -> SubagentJob:
        """Create a continuation with original ownership and prepared metadata."""
        original = self.validate_continuation(run_id)
        continued = await self.dispatch(
            original.subagent,
            prompt,
            thread_id=original.thread_id,
            launch_metadata={**original.launch_metadata, **(launch_metadata or {})},
            parent_run_id=run_id,
        )
        original.resolution_run_id = continued.run_id
        return continued

    async def stop_thread(
        self,
        subagent_name: str,
        thread_id: str,
    ) -> None:
        """Cancel active fake jobs on one subagent thread."""
        self.stopped_threads.append((subagent_name, thread_id))
        for job in self.jobs.values():
            if (
                job.subagent == subagent_name
                and job.thread_id == thread_id
                and job.status in {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING, SubagentJobStatus.WAITING}
            ):
                job.status = SubagentJobStatus.CANCELLED


def _service(
    tmp_path: Path,
    event_bus: EventBus | None = None,
    subagents: _FakeSubagents | None = None,
) -> ExperimentService:
    """Build an isolated experiment service."""
    if subagents is not None:
        subagents.set_workspace_root(tmp_path)
    return ExperimentService(
        registry=_experiment_registry(tmp_path / "experiments"),
        repo_root=tmp_path,
        subagents=subagents,  # type: ignore[arg-type]
        event_bus=event_bus,
    )


def _experiment_registry(path: Path) -> Registry[Experiment]:
    """Build an isolated experiment registry."""
    return Registry(path, record_type=Experiment, key=lambda experiment: experiment.id)


def test_service_allows_every_nonterminal_status_transition(tmp_path: Path) -> None:
    """Workflow statuses can move directly between every nonterminal column."""
    service = _service(tmp_path)
    experiment = service.create(name="Policy search", slug="policy-search")

    expected = [
        ExperimentStatus.DEVELOP,
        ExperimentStatus.DRAFT,
        ExperimentStatus.DEVELOP,
    ]
    for status in expected:
        assert service.set_status(experiment.id, status).status is status

    all_statuses = frozenset(ExperimentStatus)
    for source in ExperimentStatus:
        assert ALLOWED_TRANSITIONS[source] == all_statuses - {source}

    with pytest.raises(ValueError, match="finish_experiment"):
        service.set_status(experiment.id, ExperimentStatus.SUCCESS)


def test_service_can_finalize_directly_from_draft(tmp_path: Path) -> None:
    """Finalization does not require an intermediate workflow status."""
    service = _service(tmp_path)
    experiment = service.create(name="Stopped draft", slug="stopped-draft")
    assert experiment.report_md_path is not None
    experiment.report_md_path.write_text(
        "# Failure report\n\nThe experiment stopped during planning.\n",
        encoding="utf-8",
    )

    finalized = service.finalize(
        experiment.id,
        status=ExperimentStatus.FAIL,
    )

    assert finalized.status is ExperimentStatus.FAIL


def test_service_rejects_finalization_without_persisted_report(tmp_path: Path) -> None:
    """Finalization requires the experiment report file to contain evidence."""
    service = _service(tmp_path)
    experiment = service.create(name="Empty report", slug="empty-report")

    with pytest.raises(ExperimentActionRejectedError, match="report must not be empty"):
        service.finalize(experiment.id, status=ExperimentStatus.FAIL)

    assert service.get(experiment.id).status is ExperimentStatus.DRAFT


def test_service_allows_draft_to_develop(tmp_path: Path) -> None:
    """A complete draft plan may proceed directly to development."""
    service = _service(tmp_path)
    experiment = service.create(name="Direct development", slug="direct-development")

    updated = service.set_status(experiment.id, ExperimentStatus.DEVELOP)

    assert ExperimentStatus.DEVELOP in ALLOWED_TRANSITIONS[ExperimentStatus.DRAFT]
    assert updated.status is ExperimentStatus.DEVELOP


def test_development_can_return_to_draft(tmp_path: Path) -> None:
    """Development may return to planning."""
    service = _service(tmp_path)
    experiment = service.create(name="Policy search", slug="policy-search")
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)

    updated = service.set_status(experiment.id, ExperimentStatus.DRAFT)

    assert ExperimentStatus.DRAFT in ALLOWED_TRANSITIONS[ExperimentStatus.DEVELOP]
    assert updated.status is ExperimentStatus.DRAFT


def test_setting_current_status_is_idempotent(tmp_path: Path) -> None:
    """Reapplying the current status returns the existing record."""
    service = _service(tmp_path)
    experiment = service.create(name="Baseline", slug="baseline")

    unchanged = service.set_status(experiment.id, ExperimentStatus.DRAFT)

    assert unchanged == experiment


def test_pause_stops_active_jobs_and_returns_experiment_to_draft(tmp_path: Path) -> None:
    """Pausing cancels every active linked thread before changing status."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Policy search", slug="policy-search")
        first = await service.dispatch(experiment.id, "developer", prompt="Implement the policy.")
        second = await service.dispatch(experiment.id, "developer", prompt="Evaluate the policy.")

        paused = await service.pause(experiment.id)

        assert paused.status is ExperimentStatus.DRAFT
        assert subagents.stopped_threads == [("developer", first.thread_id)]
        assert first.status is SubagentJobStatus.CANCELLED
        assert second.status is SubagentJobStatus.CANCELLED
        assert paused.plan_md_path is not None

    asyncio.run(run_test())


def test_restart_returns_terminal_experiment_to_clean_draft(tmp_path: Path) -> None:
    """Restarting clears metrics and restores the plan while preserving artifacts."""

    async def run_test() -> None:
        registry = _experiment_registry(tmp_path / "experiments")
        subagents = _FakeSubagents()
        service = ExperimentService(registry=registry, repo_root=tmp_path, subagents=subagents)
        experiment = service.create(name="Policy search", slug="policy-search")
        assert experiment.plan_md_path is not None
        experiment.plan_md_path.write_text("# Approved plan\n", encoding="utf-8")
        assert experiment.report_md_path is not None
        experiment.report_md_path.write_text("# Successful evaluation\n", encoding="utf-8")
        record_evaluation(
            service, registry, experiment.id,
            {
                "mean_total_cost": 1234.5,
                "mean_fill_rate_percentage": 98.7,
                "mean_service_level_percentage": 97.2,
                "total_cost_std": 45.6,
                "cvar_95_total_cost": 1400.0,
            },
            jobs=subagents.jobs,
        )
        finalized = service.finalize(
            experiment.id,
            status=ExperimentStatus.SUCCESS,
            metrics={
                "mean_total_cost": 1234.5,
                "mean_fill_rate_percentage": 98.7,
                "mean_service_level_percentage": 97.2,
                "total_cost_std": 45.6,
                "cvar_95_total_cost": 1400.0,
            },
        )
        assert finalized.plan_md_path == experiment.plan_md_path

        restarted = await service.restart(experiment.id)

        assert restarted.status is ExperimentStatus.DRAFT
        assert restarted.metrics == {}
        assert restarted.evaluation is None
        assert restarted.plan_md_path == Path("plans/policy-search.md")
        assert restarted.plan_md_path.exists()
        assert restarted.plan_md_path.read_text(encoding="utf-8") == "# Approved plan\n"
        assert restarted.report_md_path == experiment.report_md_path
        assert restarted.report_md_path.read_text(encoding="utf-8") == "# Successful evaluation\n"

    asyncio.run(run_test())


@pytest.mark.parametrize("active_status", [ExperimentStatus.DEVELOP, ExperimentStatus.EVALUATE])
def test_restart_stops_active_work_and_clears_current_evaluation(
    tmp_path: Path,
    active_status: ExperimentStatus,
) -> None:
    """Moving active work to draft stops its worker and preserves filesystem evidence."""

    async def run_test() -> None:
        """Exercise both active columns through the same restart lifecycle operation."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Restart active work", slug="restart-active-work")
        active_job = await service.dispatch(experiment.id, "developer", prompt="Implement the policy.")
        assert experiment.report_md_path is not None
        report = service.artifact_path(experiment.report_md_path)
        report.write_text("# Existing report\n", encoding="utf-8")
        receipt_path = None
        receipt_bytes = None
        if active_status is ExperimentStatus.EVALUATE:
            active_job.status = SubagentJobStatus.DONE
            _evaluation_inputs(tmp_path)
            active_job = await service.dispatch(experiment.id, "evaluator")
            _write_evaluation_receipt(service, experiment.id)
            current = service.get(experiment.id)
            assert current.evaluation is not None
            receipt_path = service.artifact_path(current.evaluation.result_path)
            receipt_bytes = receipt_path.read_bytes()

        restarted = await service.restart(experiment.id)

        assert restarted.status is ExperimentStatus.DRAFT
        assert restarted.metrics == {}
        assert restarted.evaluation is None
        assert active_job.status is SubagentJobStatus.CANCELLED
        assert subagents.stopped_threads == [(active_job.subagent, active_job.thread_id)]
        assert report.read_text(encoding="utf-8") == "# Existing report\n"
        if receipt_path is not None:
            assert receipt_path.read_bytes() == receipt_bytes

    asyncio.run(run_test())


def test_restart_rejects_already_draft_experiment(tmp_path: Path) -> None:
    """A draft has no earlier lifecycle state to restart."""
    service = _service(tmp_path, subagents=_FakeSubagents())
    experiment = service.create(name="Policy search", slug="policy-search")

    with pytest.raises(ExperimentActionRejectedError, match="already a draft"):
        asyncio.run(service.restart(experiment.id))


def test_delete_removes_only_idle_experiment_record(tmp_path: Path) -> None:
    """Deleting an experiment preserves its filesystem artifacts."""
    service = _service(tmp_path, subagents=_FakeSubagents())
    experiment = service.create(name="Discarded draft", slug="discarded-draft")
    artifact_paths = (
        experiment.plan_md_path,
        experiment.src_dir_path,
        experiment.run_dir_path,
        experiment.report_md_path,
    )

    deleted = service.delete(experiment.id)

    assert deleted == experiment
    with pytest.raises(ExperimentNotFoundError):
        service.get(experiment.id)
    assert all(path is not None and path.exists() for path in artifact_paths)


def test_delete_rejects_experiment_with_active_jobs(tmp_path: Path) -> None:
    """Deleting cannot orphan an active experiment job."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Active experiment", slug="active-experiment")
        job = await service.dispatch(experiment.id, "developer", prompt="Develop the policy.")

        with pytest.raises(ExperimentActionRejectedError, match=job.run_id):
            service.delete(experiment.id)

        assert service.get(experiment.id).id == experiment.id

    asyncio.run(run_test())


def test_cancel_stops_active_jobs_and_finishes_experiment_as_failed(tmp_path: Path) -> None:
    """Cancellation stops linked work and records a terminal failure report."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Policy search", slug="policy-search")
        job = await service.dispatch(experiment.id, "developer", prompt="Develop the policy.")

        cancelled = await service.cancel(experiment.id)

        assert cancelled.status is ExperimentStatus.FAIL
        assert subagents.stopped_threads == [("developer", job.thread_id)]
        assert job.status is SubagentJobStatus.CANCELLED
        assert cancelled.plan_md_path == experiment.plan_md_path
        assert cancelled.plan_md_path is not None and cancelled.plan_md_path.exists()
        assert cancelled.report_md_path is not None
        assert "cancelled by the user" in cancelled.report_md_path.read_text(encoding="utf-8")

    asyncio.run(run_test())


def test_child_experiment_requires_existing_parent(tmp_path: Path) -> None:
    """Only the first experiment may omit a parent."""
    service = _service(tmp_path)

    with pytest.raises(KeyError, match="missing-parent"):
        service.create(name="Child", slug="child", parent_id="missing-parent")

    parent = service.create(name="Parent", slug="parent")
    with pytest.raises(ExperimentParentRequiredError, match="required after the first") as exc_info:
        service.create(name="Root sibling", slug="root-sibling")
    assert exc_info.value.available_parent_ids == (parent.id,)
    assert not (tmp_path / "src" / "root-sibling").exists()

    child = service.create(name="Child", slug="child", parent_id=parent.id)
    assert child.parent_id == parent.id


def test_service_updates_experiment_metadata(tmp_path: Path) -> None:
    """Editable metadata is persisted and publishes an update event."""

    async def run_test() -> None:
        event_bus = EventBus()
        service = _service(tmp_path, event_bus)
        root = service.create(name="Root", slug="root")
        first_branch = service.create(name="First branch", slug="first-branch", parent_id=root.id)
        second_branch = service.create(name="Second branch", slug="second-branch", parent_id=root.id)
        update_event = event_bus.wait_for(ExperimentUpdated)

        updated = service.update(first_branch.id, name="Renamed branch", parent_id=second_branch.id)
        event = await update_event

        assert updated.name == "Renamed branch"
        assert updated.parent_id == second_branch.id
        assert updated.updated_at > first_branch.updated_at
        assert service.get(first_branch.id) == updated
        assert event.payload["id"] == first_branch.id

    asyncio.run(run_test())


def test_service_rejects_invalid_experiment_updates(tmp_path: Path) -> None:
    """Updates require a field and preserve an acyclic existing lineage."""
    service = _service(tmp_path)
    root = service.create(name="Root", slug="root")
    child = service.create(name="Child", slug="child", parent_id=root.id)
    grandchild = service.create(name="Grandchild", slug="grandchild", parent_id=child.id)

    with pytest.raises(ValueError, match="at least one experiment field"):
        service.update(child.id)
    with pytest.raises(ExperimentNotFoundError, match="missing-parent"):
        service.update(child.id, parent_id="missing-parent")
    with pytest.raises(ValueError, match="cannot be its own ancestor"):
        service.update(child.id, parent_id=child.id)
    with pytest.raises(ValueError, match="cannot be its own ancestor"):
        service.update(root.id, parent_id=grandchild.id)

    assert service.get(root.id).parent_id is None
    assert service.get(child.id).parent_id == root.id


def test_service_update_is_idempotent(tmp_path: Path) -> None:
    """An update with current values preserves the existing timestamp."""
    service = _service(tmp_path)
    root = service.create(name="Root", slug="root")
    child = service.create(name="Child", slug="child", parent_id=root.id)

    unchanged = service.update(child.id, name=child.name, parent_id=root.id)

    assert unchanged == child


def test_service_creates_standard_artifacts(tmp_path: Path) -> None:
    """Creation materializes and persists the standard experiment artifacts."""
    service = _service(tmp_path)
    created = service.create(name="Policy search", slug="policy-search")

    assert created.src_dir_path == Path("src") / "policy-search"
    assert created.plan_md_path == Path("plans") / "policy-search.md"
    assert created.run_dir_path == Path("runs") / "policy-search"
    assert created.report_md_path == Path("src") / "policy-search" / "README.md"
    assert created.src_dir_path.is_dir()
    assert created.plan_md_path.is_file()
    assert created.run_dir_path.is_dir()
    assert created.report_md_path.is_file()

    restored = service.get(created.id)
    assert restored == created
    assert created.created_at == created.updated_at
    assert created.created_at.utcoffset() is not None


def test_service_updates_plan_idempotently(tmp_path: Path) -> None:
    """Judge plan updates normalize Markdown and tolerate exact replay."""
    service = _service(tmp_path)
    experiment = service.create(name="Policy search", slug="policy-search")

    first = service.update_plan(experiment.id, "  # Revised plan\n\nEvaluate policy A.  ")
    second = service.update_plan(experiment.id, "# Revised plan\n\nEvaluate policy A.")

    assert first.plan_md_path is not None
    assert first.plan_md_path.read_text(encoding="utf-8") == "# Revised plan\n\nEvaluate policy A.\n"
    assert second == first


def test_service_uses_configured_repository_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Experiment artifacts use the service repository regardless of process cwd."""
    service = _service(tmp_path)
    other_cwd = tmp_path / "other"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    created = service.create(name="Nested", slug="nested")

    assert created.src_dir_path == Path("src/nested")


@pytest.mark.parametrize("slug", ["", ".", "..", "nested/experiment"])
def test_service_rejects_invalid_slugs(tmp_path: Path, slug: str) -> None:
    """Experiment slugs must stay within the standard artifact directories."""
    service = _service(tmp_path)

    with pytest.raises(ValueError, match="one non-empty relative path segment"):
        service.create(name="Invalid", slug=slug)


@pytest.mark.parametrize(
    "existing_path",
    [Path("src/baseline"), Path("plans/baseline.md"), Path("runs/baseline")],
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
    assert not (tmp_path / "runs" / "baseline").exists() or existing_path == Path("runs/baseline")


def test_experiment_dispatch_links_jobs_and_resolves_activity(tmp_path: Path) -> None:
    """Experiment dispatch records routing metadata, role history, and resolved job state."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Policy search", slug="policy-search")

        development = await service.dispatch(
            experiment.id,
            "developer", prompt="Implement the selected policy.",
            thread_id="developer-thread",
        )
        second_development = await service.dispatch(
            experiment.id,
            "developer", prompt="Run the evaluation fixes.",
            thread_id="developer-thread",
        )

        jobs = subagents.list_jobs(launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment.id})

        assert service.get(experiment.id).status is ExperimentStatus.DEVELOP
        assert [job for job in jobs if job.experiment_role == "developer"] == [development, second_development]
        assert development.launch_metadata[EXPERIMENT_ID_METADATA_KEY] == experiment.id
        assert development.launch_metadata[EXPERIMENT_JOB_ROLE_METADATA_KEY] == "developer"

    asyncio.run(run_test())


def test_experiment_dispatch_reuses_judge_action(tmp_path: Path) -> None:
    """Replaying one persisted judge action cannot dispatch duplicate work."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Policy search", slug="policy-search")

        first = await service.dispatch(
            experiment.id,
            "developer", prompt="Implement policy A.",
            action_id="judge:run-1:0",
        )
        second = await service.dispatch(
            experiment.id,
            "developer", prompt="Implement policy A.",
            action_id="judge:run-1:0",
        )

        assert second == first
        assert len(subagents.dispatches) == 1
        assert first.launch_metadata[JUDGE_ACTION_ID_METADATA_KEY] == "judge:run-1:0"

    asyncio.run(run_test())


def test_service_finalizes_persisted_report_and_evaluation_results(tmp_path: Path) -> None:
    """Finalization preserves artifacts, promotes metrics, and publishes events."""

    async def run_test() -> None:
        event_bus = EventBus()
        registry = _experiment_registry(tmp_path / "experiments")
        subagents = _FakeSubagents()
        service = ExperimentService(
            registry=registry, repo_root=tmp_path, subagents=subagents, event_bus=event_bus,
        )
        experiment = service.create(name="Policy search", slug="policy-search")
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)
        assert experiment.plan_md_path is not None
        experiment.plan_md_path.write_text("# Approved plan\n", encoding="utf-8")
        assert experiment.report_md_path is not None
        experiment.report_md_path.write_text("# Final report\n\nThe policy improved cost.\n", encoding="utf-8")
        record_evaluation(
            service, registry, experiment.id,
            {
                "mean_total_cost": 1234.5,
                "mean_fill_rate_percentage": 98.7,
                "mean_service_level_percentage": 97.2,
                "total_cost_std": 45.6,
                "cvar_95_total_cost": 1400.0,
            },
            jobs=subagents.jobs,
        )
        result_event = event_bus.wait_for(ExperimentResultsChanged)
        status_event = event_bus.wait_for(ExperimentStatusChanged)

        updated = service.finalize(
            experiment.id,
            status=ExperimentStatus.SUCCESS,
            metrics={
                "mean_total_cost": 1234.5,
                "mean_fill_rate_percentage": 98.7,
                "mean_service_level_percentage": 97.2,
                "total_cost_std": 45.6,
                "cvar_95_total_cost": 1400.0,
            },
        )

        assert updated.status is ExperimentStatus.SUCCESS
        assert updated.metrics == {
            "mean_total_cost": 1234.5,
            "mean_fill_rate_percentage": 98.7,
            "mean_service_level_percentage": 97.2,
            "total_cost_std": 45.6,
            "cvar_95_total_cost": 1400.0,
        }
        assert updated.plan_md_path == experiment.plan_md_path
        assert updated.plan_md_path.read_text(encoding="utf-8") == "# Approved plan\n"
        assert experiment.report_md_path is not None
        assert experiment.report_md_path.read_text(encoding="utf-8") == "# Final report\n\nThe policy improved cost.\n"
        assert (await result_event).payload["id"] == experiment.id
        terminal_event = await status_event
        assert terminal_event.payload["status"] == "SUCCESS"
        assert terminal_event.payload["previous_status"] == "EVALUATE"
        assert service.get(experiment.id) == updated

    asyncio.run(run_test())


def test_service_finalization_is_idempotent_for_exact_replay(tmp_path: Path) -> None:
    """Replaying a persisted finalize action returns the terminal experiment."""
    service = _service(tmp_path)
    experiment = service.create(name="Failed policy", slug="failed-policy")
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    assert experiment.report_md_path is not None
    experiment.report_md_path.write_text("# Failure report\n", encoding="utf-8")
    metrics = {"mean_total_cost": 1234.5}

    first = service.finalize(
        experiment.id,
        status=ExperimentStatus.FAIL,
        metrics=metrics,
    )
    second = service.finalize(
        experiment.id,
        status=ExperimentStatus.FAIL,
        metrics=metrics,
    )

    assert second == first


def test_successful_finalization_requires_all_metrics(tmp_path: Path) -> None:
    """A successful report cannot be persisted without the complete metric summary."""
    service = _service(tmp_path)
    experiment = service.create(name="Policy search", slug="policy-search")
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    assert experiment.report_md_path is not None
    experiment.report_md_path.write_text("# Final report\n", encoding="utf-8")

    with pytest.raises(ExperimentActionRejectedError, match="mean_service_level_percentage"):
        service.finalize(
            experiment.id,
            status=ExperimentStatus.SUCCESS,
            metrics={
                "mean_total_cost": 1234.5,
                "mean_fill_rate_percentage": 98.7,
                "total_cost_std": 45.6,
                "cvar_95_total_cost": 1400.0,
            },
        )

    assert service.get(experiment.id).status is ExperimentStatus.DEVELOP
    assert experiment.plan_md_path is not None and experiment.plan_md_path.exists()
    assert experiment.report_md_path.read_text(encoding="utf-8") == "# Final report\n"


def test_failed_finalization_accepts_partial_metrics(tmp_path: Path) -> None:
    """A failed experiment preserves available evaluation evidence without inventing metrics."""
    service = _service(tmp_path)
    experiment = service.create(name="Failed policy", slug="failed-policy")
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    assert experiment.report_md_path is not None
    experiment.report_md_path.write_text("# Failure report\n\nEvaluation stopped early.\n", encoding="utf-8")

    updated = service.finalize(
        experiment.id,
        status=ExperimentStatus.FAIL,
        metrics={"mean_total_cost": 1234.5},
    )

    assert updated.status is ExperimentStatus.FAIL
    assert updated.metrics == {"mean_total_cost": 1234.5}


def test_finalization_validates_metric_ranges_before_writing_artifacts(tmp_path: Path) -> None:
    """Invalid evaluation values leave the experiment and report artifacts unchanged."""
    service = _service(tmp_path)
    experiment = service.create(name="Policy search", slug="policy-search")
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    assert experiment.report_md_path is not None
    experiment.report_md_path.write_text("# Final report\n", encoding="utf-8")

    with pytest.raises(ExperimentActionRejectedError, match="must be <= 100"):
        service.finalize(
            experiment.id,
            status=ExperimentStatus.FAIL,
            metrics={"mean_fill_rate_percentage": 101},
        )

    assert service.get(experiment.id).status is ExperimentStatus.DEVELOP
    assert experiment.plan_md_path is not None and experiment.plan_md_path.exists()
    assert experiment.report_md_path.read_text(encoding="utf-8") == "# Final report\n"


@pytest.mark.parametrize("value", [True, "1.2", None, float("nan"), float("inf"), -float("inf")])
def test_metric_model_rejects_non_json_numbers(value: object) -> None:
    """Experiment metrics accept only finite JSON numbers."""
    with pytest.raises(ValidationError, match="finite JSON numbers"):
        Experiment(name="Invalid", metrics={"reward": value})


def test_metric_model_uses_independent_mappings() -> None:
    """Experiment metric dictionaries do not share mutable defaults."""
    one, two = Experiment(name="One"), Experiment(name="Two")

    one.metrics["reward"] = 0

    assert one.metrics == {"reward": 0}
    assert two.metrics == {}


def test_development_dispatch_starts_from_draft(tmp_path: Path) -> None:
    """Development dispatch accepts a draft with no previous jobs."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Direct development", slug="direct-development")

        development = await service.dispatch(experiment.id, "developer", prompt="Implement the completed plan.")
        jobs = subagents.list_jobs(launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment.id})

        assert service.get(experiment.id).status is ExperimentStatus.DEVELOP
        assert [job for job in jobs if job.experiment_role == "developer"] == [development]
        assert development.prompt.startswith("Implement the completed plan.\n\n")
        assert f"Write the full experiment report to {experiment.report_md_path}." in development.prompt
        assert f"{experiment.run_dir_path}/policy-bundle" in development.prompt
        assert "only handoff to official evaluation" in development.prompt
        assert "do not use symlinks" in development.prompt

    asyncio.run(run_test())


@pytest.mark.parametrize("status", [ExperimentStatus.SUCCESS, ExperimentStatus.FAIL])
def test_step_cannot_bypass_experiment_finalization(status: ExperimentStatus) -> None:
    """A configured worker cannot enter a terminal column through dispatch."""
    with pytest.raises(ValueError, match="nonterminal status"):
        ExperimentStep(status=status, allowed_statuses=frozenset(ExperimentStatus))


def test_dispatch_supports_an_additional_configured_step(tmp_path: Path) -> None:
    """A configured worker dispatches without inheriting developer instructions."""

    async def run_test() -> None:
        """Dispatch an analyst and replay its persisted action identifier."""
        subagents = _FakeSubagents()
        service = ExperimentService(
            registry=_experiment_registry(tmp_path / "experiments"),
            repo_root=tmp_path,
            subagents=subagents,  # type: ignore[arg-type]
            steps={
                **EXPERIMENT_STEPS,
                "analyst": ExperimentStep(
                    status=ExperimentStatus.DEVELOP,
                    allowed_statuses=frozenset({ExperimentStatus.DRAFT}),
                ),
            },
        )
        experiment = service.create(name="Analyze policy", slug="analyze-policy")

        job = await service.dispatch(
            experiment.id, "analyst", prompt="Analyze the plan.", action_id="analyst:0",
        )
        replay = await service.dispatch(
            experiment.id, "analyst", prompt="Analyze the plan.", action_id="analyst:0",
        )

        assert job.subagent == "analyst"
        assert job.prompt == "Analyze the plan."
        assert job.launch_metadata[EXPERIMENT_ID_METADATA_KEY] == experiment.id
        assert job.launch_metadata[EXPERIMENT_JOB_ROLE_METADATA_KEY] == "analyst"
        assert service.get(experiment.id).status is ExperimentStatus.DEVELOP
        assert service.get(experiment.id).evaluation is None
        assert replay == job
        assert len(subagents.dispatches) == 1

    asyncio.run(run_test())


def test_additional_step_enforces_its_configured_starting_status(tmp_path: Path) -> None:
    """Step policy rejects a custom worker without persisting or launching work."""

    async def run_test() -> None:
        """Require completed development before an analyst can be dispatched."""
        subagents = _FakeSubagents()
        service = ExperimentService(
            registry=_experiment_registry(tmp_path / "experiments"),
            repo_root=tmp_path,
            subagents=subagents,  # type: ignore[arg-type]
            steps={
                "analyst": ExperimentStep(
                    status=ExperimentStatus.DEVELOP,
                    allowed_statuses=frozenset({ExperimentStatus.DEVELOP}),
                ),
            },
        )
        experiment = service.create(name="Analyze policy", slug="analyze-policy")

        with pytest.raises(ExperimentActionRejectedError, match="cannot transition"):
            await service.dispatch(experiment.id, "analyst", prompt="Analyze the plan.")

        assert service.get(experiment.id) == experiment
        assert not subagents.dispatches

    asyncio.run(run_test())


def test_removing_step_preserves_active_work_exclusion(tmp_path: Path) -> None:
    """An active worker from a removed step blocks new work with a useful error."""

    async def run_test() -> None:
        """Reload workflow policy while an analyst job remains active."""
        subagents = _FakeSubagents()
        registry = _experiment_registry(tmp_path / "experiments")
        original = ExperimentService(
            registry=registry,
            repo_root=tmp_path,
            subagents=subagents,  # type: ignore[arg-type]
            steps={
                **EXPERIMENT_STEPS,
                "analyst": ExperimentStep(
                    status=ExperimentStatus.DEVELOP,
                    allowed_statuses=frozenset({ExperimentStatus.DRAFT}),
                ),
            },
        )
        experiment = original.create(name="Analyze policy", slug="analyze-policy")
        await original.dispatch(experiment.id, "analyst", prompt="Analyze the plan.")
        reloaded = ExperimentService(
            registry=registry,
            repo_root=tmp_path,
            subagents=subagents,  # type: ignore[arg-type]
        )
        before = reloaded.get(experiment.id)

        with pytest.raises(ExperimentActionRejectedError, match="active experiment work"):
            await reloaded.dispatch(experiment.id, "developer", prompt="Implement the plan.")

        assert reloaded.get(experiment.id) == before
        assert len(subagents.dispatches) == 1

    asyncio.run(run_test())


def _evaluation_inputs(root: Path) -> tuple[str, str]:
    """Create small input files for service-level dispatch tests."""
    evaluation = root / "evaluation"
    evaluation.mkdir(exist_ok=True)
    (evaluation / "run.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    protocol = evaluation / "protocol.yaml"
    protocol.write_text("episode_seeds: [11, 22]\n", encoding="utf-8")
    bundles = []
    for run_directory in sorted((root / "runs").iterdir()):
        handoff = run_directory / "policy-bundle"
        if run_directory.is_dir():
            handoff.mkdir(exist_ok=True)
            (handoff / "model.json").write_text("{}", encoding="utf-8")
            (handoff / "loader.py").write_text("# Frozen candidate\n", encoding="utf-8")
            bundles.append(handoff)
    return bundles[0].relative_to(root).as_posix(), protocol.relative_to(root).as_posix()


@pytest.mark.parametrize(
    ("subagent", "arguments", "message"),
    [
        ("developer", {}, "requires a nonblank prompt"),
        ("developer", {"prompt": ""}, "requires a nonblank prompt"),
        ("developer", {"prompt": " \n "}, "requires a nonblank prompt"),
        ("evaluator", {"prompt": "Evaluate the policy"}, "does not accept a prompt or thread_id"),
        ("evaluator", {"prompt": ""}, "does not accept a prompt or thread_id"),
        ("evaluator", {"thread_id": "old-thread"}, "does not accept a prompt or thread_id"),
        ("researcher", {"prompt": "Search policies"}, "Unknown experiment subagent"),
    ],
)
def test_dispatch_rejects_invalid_worker_arguments_before_mutation(
    tmp_path: Path, subagent: str, arguments: dict[str, object], message: str,
) -> None:
    """Mixed role arguments cannot launch work or alter experiment state."""

    async def run_test() -> None:
        """Validate the shared entry point before any role-specific side effects."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Dispatch arguments", slug="dispatch-arguments")

        with pytest.raises(ExperimentActionRejectedError, match=message):
            await service.dispatch(experiment.id, subagent, **arguments)

        assert service.get(experiment.id) == experiment
        assert not subagents.dispatches

    asyncio.run(run_test())


def _write_evaluation_receipt(service: ExperimentService, experiment_id: str) -> dict[str, float]:
    """Persist a tool-independent evaluation result for service validation."""
    spec = service.get(experiment_id).evaluation
    assert spec is not None
    metrics = {
        "mean_total_cost": 1234.5,
        "mean_fill_rate_percentage": 98.7,
        "mean_service_level_percentage": 97.2,
        "total_cost_std": 45.6,
        "cvar_95_total_cost": 1400.0,
    }
    receipt = {
        "status": "complete",
        "request_id": spec.request_id,
        "schema_version": 1,
        "input_hashes": spec.input_hashes,
        "metrics": metrics,
    }
    result_path = service.artifact_path(spec.result_path)
    result_path.parent.mkdir(parents=True)
    result_path.write_text(json.dumps(receipt), encoding="utf-8")
    return metrics


@pytest.mark.parametrize("finalized", [False, True])
def test_developer_action_replay_preserves_later_evaluation(tmp_path: Path, finalized: bool) -> None:
    """Replaying an old dispatch cannot clear newer official evidence or final metrics."""

    async def run_test() -> None:
        """Advance past development, then retry its already recorded judge action."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Replay development", slug="replay-development")
        development = await service.dispatch(
            experiment.id, "developer", prompt="Implement policy A.", action_id="judge:development:0",
        )
        development.status = SubagentJobStatus.DONE
        _evaluation_inputs(tmp_path)
        evaluation = await service.dispatch(experiment.id, "evaluator")
        if finalized:
            metrics = _write_evaluation_receipt(service, experiment.id)
            assert experiment.report_md_path is not None
            service.artifact_path(experiment.report_md_path).write_text("# Evaluated policy\n", encoding="utf-8")
            evaluation.status = SubagentJobStatus.DONE
            service.finalize(experiment.id, status=ExperimentStatus.SUCCESS, metrics=metrics)
        current = service.get(experiment.id)

        replay = await service.dispatch(
            experiment.id, "developer", prompt="Implement policy A.", action_id="judge:development:0",
        )

        assert replay == development
        assert service.get(experiment.id) == current
        assert len(subagents.dispatches) == 2

    asyncio.run(run_test())


@pytest.mark.parametrize("evaluator_alias", [False, True])
def test_evaluation_dispatch_owns_stage_and_frozen_request(tmp_path: Path, evaluator_alias: bool) -> None:
    """Evaluation dispatches a structured process request to its own backend."""

    async def run_test() -> None:
        """Dispatch once and replay the same durable judge action."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Evaluate policy", slug="evaluate-policy")
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)
        _evaluation_inputs(tmp_path)
        if evaluator_alias:
            evaluation = tmp_path / "evaluation"
            shared_evaluation = tmp_path / "shared-evaluation"
            evaluation.rename(shared_evaluation)
            evaluation.symlink_to(shared_evaluation, target_is_directory=True)

        job = await service.dispatch(
            experiment.id, "evaluator", action_id="judge:eval:0",
        )
        current = service.get(experiment.id)

        assert current.status is ExperimentStatus.EVALUATE
        assert current.evaluation is not None
        assert current.metrics == {}
        assert job.experiment_role == "evaluator"
        assert job.subagent == "evaluator"
        assert job.launch_metadata["evaluation_request_id"] == current.evaluation.request_id
        assert job.launch_metadata["evaluation_result_path"] == current.evaluation.result_path.as_posix()
        assert subagents.dispatches[-1]["thread_id"] is None
        request = EvaluationRequest.model_validate_json(job.prompt)
        assert request.evaluation_path == Path("evaluation")
        assert request.inputs == {"policy_bundle": experiment.run_dir_path / "policy-bundle"}
        assert request.run_dir_path == experiment.run_dir_path
        assert request.input_hashes == current.evaluation.input_hashes
        assert "evaluation/run.sh" in request.input_hashes
        assert not any(path.startswith("shared-evaluation/") for path in request.input_hashes)
        assert request.request_id == current.evaluation.request_id
        assert request.result_path == current.evaluation.result_path
        assert request.log_path == current.evaluation.log_path
        assert request.log_path == experiment.run_dir_path / f"evaluation-{request.request_id}.log"
        expected_result = (
            tmp_path / experiment.run_dir_path / "policy-bundle/eval" / request.request_id / "evaluation.json"
        )
        assert request.result_path == expected_result.resolve().relative_to(tmp_path)
        assert request.runner == current.evaluation.runner == ["bash", "evaluation/run.sh"]
        assert subagents.dispatches[-1]["subagent_name"] == "evaluator"
        assert set(json.loads(job.prompt)) == {
            "schema_version", "evaluation_path", "run_dir_path", "inputs", "input_hashes",
            "result_path", "log_path", "request_id", "runner",
        }

        replay = await service.dispatch(
            experiment.id, "evaluator", action_id="judge:eval:0",
        )
        assert replay == job
        assert len(subagents.dispatches) == 1

    asyncio.run(run_test())


def test_evaluation_runner_configuration_is_snapshotted_in_persisted_request(tmp_path: Path) -> None:
    """Later configuration edits cannot change a submitted attempt's runner."""

    async def run_test() -> None:
        """Dispatch through the config factory and reload its persisted evidence."""
        evaluation_config = EvaluationConfig(runner=["bash", "scripts/site.sh"])
        subagents = _FakeSubagents(evaluation_config=evaluation_config)
        service = ExperimentService.from_config(
            registry_path=tmp_path / "experiments",
            repo_root=tmp_path,
            subagents=subagents,  # type: ignore[arg-type]
        )
        experiment = service.create(name="Runner snapshot", slug="runner-snapshot")
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)
        _evaluation_inputs(tmp_path)
        evaluation_config.runner.append("later-config-edit")

        job = await service.dispatch(
            experiment.id, "evaluator",
        )

        request = EvaluationRequest.model_validate_json(job.prompt)
        assert request.runner == ["bash", "scripts/site.sh"]
        reloaded = _service(tmp_path).get(experiment.id)
        assert reloaded.evaluation is not None
        assert reloaded.evaluation.runner == request.runner

    asyncio.run(run_test())


@pytest.mark.parametrize(
    "mutation", ["missing", "request", "metrics", "policy", "protocol", "runner", "hashes", "artifact"],
)
def test_success_requires_current_complete_evaluation(tmp_path: Path, mutation: str) -> None:
    """Missing, mismatched, or stale evidence cannot promote an experiment."""

    async def run_test() -> None:
        """Alter one evidence field and verify that promotion is rejected."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Frozen policy", slug="frozen-policy")
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)
        bundle, protocol = _evaluation_inputs(tmp_path)
        await service.dispatch(
            experiment.id, "evaluator",
        )
        metrics = _write_evaluation_receipt(service, experiment.id)
        current = service.get(experiment.id)
        assert current.evaluation is not None
        assert current.report_md_path is not None
        service.artifact_path(current.report_md_path).write_text("# Evaluated policy\n", encoding="utf-8")
        receipt_path = service.artifact_path(current.evaluation.result_path)
        if mutation == "missing":
            receipt_path.unlink()
        elif mutation in {"request", "hashes", "artifact"}:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if mutation == "request":
                receipt["request_id"] = "older-attempt"
            elif mutation == "hashes":
                receipt["input_hashes"] = {}
            else:
                receipt["artifacts"] = {"missing": "does-not-exist.txt"}
            receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
        elif mutation == "metrics":
            metrics["mean_total_cost"] += 1
        elif mutation == "policy":
            (tmp_path / bundle / "loader.py").write_text("# Changed candidate\n", encoding="utf-8")
        elif mutation == "runner":
            (tmp_path / "evaluation/run.sh").write_text("#!/bin/bash\nexit 1\n", encoding="utf-8")
        else:
            (tmp_path / protocol).write_text("episode_seeds: [33, 44]\n", encoding="utf-8")

        with pytest.raises(ExperimentActionRejectedError, match="Invalid evaluation evidence"):
            service.finalize(experiment.id, status=ExperimentStatus.SUCCESS, metrics=metrics)
        assert service.get(experiment.id).status is ExperimentStatus.EVALUATE
        assert service.get(experiment.id).metrics == {}

    asyncio.run(run_test())


@pytest.mark.parametrize("evaluation_kind", ["missing", "file"])
def test_evaluation_dispatch_requires_project_directory(tmp_path: Path, evaluation_kind: str) -> None:
    """Missing or malformed project setup cannot create a durable evaluation attempt."""

    async def run_test() -> None:
        """Reject dispatch before changing the experiment or launching a worker."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Project setup", slug="project-setup")
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)
        if evaluation_kind == "file":
            (tmp_path / "evaluation").write_text("misplaced config\n", encoding="utf-8")

        with pytest.raises(ValueError, match="evaluation directory is missing"):
            await service.dispatch(experiment.id, "evaluator")

        current = service.get(experiment.id)
        assert current.status is ExperimentStatus.DEVELOP
        assert current.evaluation is None
        assert not subagents.dispatches

    asyncio.run(run_test())


def test_evaluation_receipt_promotes_native_metrics(tmp_path: Path) -> None:
    """A complete native receipt and report permit successful finalization."""

    async def run_test() -> None:
        """Finalize only after the evaluator has finished producing evidence."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Completed policy", slug="completed-policy")
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)
        _evaluation_inputs(tmp_path)
        evaluation = await service.dispatch(
            experiment.id, "evaluator",
        )
        metrics = _write_evaluation_receipt(service, experiment.id)
        assert experiment.report_md_path is not None
        service.artifact_path(experiment.report_md_path).write_text("# Final report\n", encoding="utf-8")

        with pytest.raises(ExperimentActionRejectedError, match="active experiment jobs"):
            service.finalize(experiment.id, status=ExperimentStatus.SUCCESS, metrics=metrics)
        evaluation.status = SubagentJobStatus.DONE

        completed = service.finalize(experiment.id, status=ExperimentStatus.SUCCESS, metrics=metrics)

        assert completed.status is ExperimentStatus.SUCCESS
        assert completed.metrics == metrics
        assert completed.evaluation is not None
        assert service.finalize(experiment.id, status=ExperimentStatus.SUCCESS, metrics=metrics) == completed

    asyncio.run(run_test())


@pytest.mark.parametrize("terminal_status", [ExperimentStatus.SUCCESS, ExperimentStatus.FAIL])
def test_finished_experiment_can_be_evaluated_again_without_development(
    tmp_path: Path,
    terminal_status: ExperimentStatus,
) -> None:
    """Reevaluation clears current metrics while preserving earlier evidence and jobs."""

    async def run_test() -> None:
        """Finalize a real receipt, then create and replay a separate evaluation attempt."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Evaluate again", slug="evaluate-again")
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)
        _evaluation_inputs(tmp_path)
        previous_job = await service.dispatch(
            experiment.id,
            "evaluator",
            action_id="judge:previous-evaluation",
        )
        metrics = _write_evaluation_receipt(service, experiment.id)
        assert experiment.report_md_path is not None
        report = service.artifact_path(experiment.report_md_path)
        report.write_text("# Frozen candidate evaluation\n", encoding="utf-8")
        previous_job.status = SubagentJobStatus.DONE
        completed = service.finalize(experiment.id, status=terminal_status, metrics=metrics)
        previous_spec = completed.evaluation
        assert previous_spec is not None
        previous_receipt = service.artifact_path(previous_spec.result_path)
        receipt_bytes = previous_receipt.read_bytes()

        replay = await service.dispatch(
            experiment.id,
            "evaluator",
            action_id="judge:previous-evaluation",
        )
        assert replay == previous_job
        assert service.get(experiment.id) == completed

        current_job = await service.dispatch(
            experiment.id,
            "evaluator",
            action_id="judge:reevaluation",
        )
        current = service.get(experiment.id)
        assert current.status is ExperimentStatus.EVALUATE
        assert current.metrics == {}
        assert current.evaluation is not None
        assert current.evaluation.request_id != previous_spec.request_id
        assert current.evaluation.result_path != previous_spec.result_path
        assert current.evaluation.inputs == previous_spec.inputs
        assert current.evaluation.input_hashes == previous_spec.input_hashes
        assert not service.artifact_path(current.evaluation.result_path).exists()
        assert previous_receipt.read_bytes() == receipt_bytes
        assert report.read_text(encoding="utf-8") == "# Frozen candidate evaluation\n"
        assert subagents.list_jobs() == [previous_job, current_job]
        assert all(job.experiment_role == "evaluator" for job in subagents.list_jobs())

        repeated = await service.dispatch(
            experiment.id,
            "evaluator",
            action_id="judge:reevaluation",
        )
        assert repeated == current_job
        assert service.get(experiment.id) == current
        assert len(subagents.dispatches) == 2

    asyncio.run(run_test())


@pytest.mark.parametrize("terminal_status", [ExperimentStatus.SUCCESS, ExperimentStatus.FAIL])
def test_finished_experiment_reevaluation_rejects_active_work_without_mutation(
    tmp_path: Path,
    terminal_status: ExperimentStatus,
) -> None:
    """Finished status cannot bypass the existing exclusion of active experiment jobs."""

    async def run_test() -> None:
        """Keep the previous receipt and promoted metrics intact when work is active."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Busy reevaluation", slug="busy-reevaluation")
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)
        _evaluation_inputs(tmp_path)
        previous_job = await service.dispatch(experiment.id, "evaluator")
        metrics = _write_evaluation_receipt(service, experiment.id)
        assert experiment.report_md_path is not None
        service.artifact_path(experiment.report_md_path).write_text("# Previous results\n", encoding="utf-8")
        previous_job.status = SubagentJobStatus.DONE
        completed = service.finalize(experiment.id, status=terminal_status, metrics=metrics)
        active_job = await subagents.dispatch(
            "developer",
            "Existing experiment work.",
            launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment.id, EXPERIMENT_JOB_ROLE_METADATA_KEY: "developer"},
        )

        with pytest.raises(ExperimentActionRejectedError, match="active experiment work"):
            await service.dispatch(experiment.id, "evaluator")

        assert service.get(experiment.id) == completed
        assert subagents.list_jobs() == [previous_job, active_job]
        assert len(subagents.dispatches) == 2

    asyncio.run(run_test())


def test_draft_experiment_cannot_dispatch_evaluation(tmp_path: Path) -> None:
    """A draft still requires development before its first official evaluation."""

    async def run_test() -> None:
        """Reject an otherwise valid evaluation request without creating an attempt."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Draft evaluation", slug="draft-evaluation")
        _evaluation_inputs(tmp_path)

        with pytest.raises(ExperimentActionRejectedError, match="cannot transition"):
            await service.dispatch(experiment.id, "evaluator")

        assert service.get(experiment.id) == experiment
        assert not subagents.dispatches

    asyncio.run(run_test())


def test_evaluation_blocks_overlapping_work_and_development_invalidates_it(tmp_path: Path) -> None:
    """Changes to a candidate require a new evaluation after active work ends."""

    async def run_test() -> None:
        """Move from completed development through evaluation and back to fixes."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Retry policy", slug="retry-policy")
        development = await service.dispatch(experiment.id, "developer", prompt="Implement policy.")
        _evaluation_inputs(tmp_path)
        with pytest.raises(ExperimentActionRejectedError, match="active experiment work"):
            await service.dispatch(
                experiment.id, "evaluator",
            )
        development.status = SubagentJobStatus.DONE
        evaluation = await service.dispatch(
            experiment.id, "evaluator",
        )
        with pytest.raises(ExperimentActionRejectedError, match="active experiment work"):
            await service.dispatch(experiment.id, "developer", prompt="Fix the policy.")
        evaluation.status = SubagentJobStatus.DONE
        await service.dispatch(experiment.id, "developer", prompt="Fix the policy.")

        current = service.get(experiment.id)
        assert current.status is ExperimentStatus.DEVELOP
        assert current.evaluation is None
        assert current.metrics == {}

    asyncio.run(run_test())


def test_failed_evaluation_startup_preserves_durable_attempt(tmp_path: Path) -> None:
    """A backend startup failure cannot leave external work without its request."""

    class FailingSubagents(_FakeSubagents):
        """Check request persistence at the point backend dispatch begins."""

        async def dispatch(self, *args: object, **kwargs: object) -> SubagentJob:
            """Fail only after confirming that the attempt is durable."""
            current = service.get(experiment.id)
            assert current.status is ExperimentStatus.EVALUATE
            assert current.evaluation is not None
            raise RuntimeError("backend unavailable")

    async def run_test() -> None:
        """Attempt dispatch and retain a recoverable evaluation request."""
        with pytest.raises(RuntimeError, match="backend unavailable"):
            await service.dispatch(
                experiment.id, "evaluator",
            )

    service = _service(tmp_path, subagents=FailingSubagents())
    experiment = service.create(name="Failed startup", slug="failed-startup")
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    _evaluation_inputs(tmp_path)
    asyncio.run(run_test())

    current = service.get(experiment.id)
    assert current.status is ExperimentStatus.EVALUATE
    assert current.evaluation is not None
    assert not service.artifact_path(current.evaluation.result_path).exists()


def test_continuing_experiment_job_appends_role_history(tmp_path: Path) -> None:
    """An interrupted job continuation remains linked under the original experiment role."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Policy search", slug="policy-search")
        original = await service.dispatch(experiment.id, "developer", prompt="Implement policies.")
        original.status = SubagentJobStatus.INTERRUPTED

        continued = await service.continue_job(experiment.id, original.run_id, "Finish the report.")

        jobs = subagents.list_jobs(launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment.id})
        assert [job for job in jobs if job.experiment_role == "developer"] == [original, continued]
        assert continued.parent_run_id == original.run_id
        assert continued.launch_metadata[EXPERIMENT_ID_METADATA_KEY] == experiment.id

    asyncio.run(run_test())


def test_continuing_developer_job_retains_report_destination(tmp_path: Path) -> None:
    """A developer continuation receives the experiment-owned report path."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Policy search", slug="policy-search")
        original = await service.dispatch(experiment.id, "developer", prompt="Implement the policy.")
        original.status = SubagentJobStatus.INTERRUPTED

        continued = await service.continue_job(experiment.id, original.run_id, "Finish the evaluation.")

        assert continued.prompt.startswith("Finish the evaluation.\n\n")
        assert f"Write the full experiment report to {experiment.report_md_path}." in continued.prompt
        assert f"{experiment.run_dir_path}/policy-bundle" in continued.prompt

    asyncio.run(run_test())


def test_custom_step_continuation_persists_prepared_evidence_before_launch(tmp_path: Path) -> None:
    """Resumable workers retain backend evidence and attempt metadata."""

    class EvidenceSubagents(_FakeSubagents):
        """Prepare official evidence for a custom worker's continuation."""

        def prepare_experiment_task(
            self,
            subagent_name: str,
            context: ExperimentTaskContext,
            *,
            prompt: str | None = None,
            thread_id: str | None = None,
        ) -> PreparedExperimentTask:
            """Bind continuation work to a fresh candidate snapshot."""
            if thread_id is None:
                return super().prepare_experiment_task(subagent_name, context, prompt=prompt)
            prepared = self._evaluation_backend.prepare_experiment_task(context)
            return PreparedExperimentTask(
                task=prompt or "",
                launch_metadata=prepared.launch_metadata,
                record_updates=prepared.record_updates,
            )

        async def continue_interrupted_job(
            self,
            run_id: str,
            prompt: str,
            *,
            launch_metadata: dict[str, object] | None = None,
        ) -> SubagentJob:
            """Require durable evidence before continuation can start work."""
            current = service.get(experiment.id)
            assert current.evaluation is not None
            assert launch_metadata is not None
            assert launch_metadata["evaluation_request_id"] == current.evaluation.request_id
            return await super().continue_interrupted_job(run_id, prompt, launch_metadata=launch_metadata)

    async def run_test() -> None:
        """Continue the custom role without losing its prepared context."""
        original = await service.dispatch(experiment.id, "analyst", prompt="Analyze the plan.")
        original.status = SubagentJobStatus.INTERRUPTED
        _evaluation_inputs(tmp_path)

        continued = await service.continue_job(experiment.id, original.run_id, "Finish the analysis.")

        current = service.get(experiment.id)
        assert current.evaluation is not None
        assert continued.prompt == "Finish the analysis."
        assert continued.parent_run_id == original.run_id
        assert continued.launch_metadata[EXPERIMENT_ID_METADATA_KEY] == experiment.id
        assert continued.launch_metadata[EXPERIMENT_JOB_ROLE_METADATA_KEY] == "analyst"
        assert continued.launch_metadata["evaluation_request_id"] == current.evaluation.request_id

    subagents = EvidenceSubagents()
    service = ExperimentService(
        registry=_experiment_registry(tmp_path / "experiments"),
        repo_root=tmp_path,
        subagents=subagents,  # type: ignore[arg-type]
        steps={
            "analyst": ExperimentStep(
                status=ExperimentStatus.DEVELOP,
                allowed_statuses=frozenset(ExperimentStatus),
            ),
        },
    )
    experiment = service.create(name="Analyze policy", slug="analyze-policy")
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

        service.set_status(experiment.id, ExperimentStatus.DEVELOP)
        event = await event_future

        assert event.payload["id"] == experiment.id
        assert event.payload["previous_status"] == "DRAFT"
        assert event.payload["status"] == "DEVELOP"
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



def test_evaluation_requires_fixed_policy_bundle_before_mutation(tmp_path: Path) -> None:
    """An older arbitrary candidate cannot replace the missing fixed handoff."""

    async def run_test() -> None:
        """Reject missing handoff while retaining experiment evidence and job history."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Missing final model", slug="missing-final-model")
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)
        evaluation = tmp_path / "evaluation"
        evaluation.mkdir()
        (evaluation / "run.sh").write_text("exit 0\n", encoding="utf-8")
        (tmp_path / "older-model.bin").write_bytes(b"An existing but unselected candidate")
        original = service.get(experiment.id)

        with pytest.raises(ExperimentActionRejectedError, match="Final policy bundle is missing"):
            await service.dispatch(experiment.id, "evaluator")

        assert service.get(experiment.id) == original
        assert not subagents.dispatches

    asyncio.run(run_test())


@pytest.mark.parametrize("link", ["bundle", "ancestor", "file", "directory", "dangling", "cache", "output"])
def test_evaluation_rejects_policy_bundle_symlinks_before_mutation(tmp_path: Path, link: str) -> None:
    """A nonportable handoff cannot create an evaluation attempt or change state."""

    async def run_test() -> None:
        """Add one forbidden link and verify the registry and dispatch stay untouched."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Portable final model", slug="portable-model")
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)
        bundle_path, _ = _evaluation_inputs(tmp_path)
        bundle = tmp_path / bundle_path
        if link in {"bundle", "ancestor"}:
            linked_path = bundle if link == "bundle" else bundle.parent
            actual = tmp_path / "stored-model"
            linked_path.rename(actual)
            linked_path.symlink_to(actual, target_is_directory=True)
        elif link == "directory":
            (bundle / "assets").symlink_to(tmp_path / "evaluation", target_is_directory=True)
        else:
            directory = bundle
            if link in {"cache", "output"}:
                directory = bundle / (".cache" if link == "cache" else "eval/old")
                directory.mkdir(parents=True)
            target = "missing.json" if link == "dangling" else bundle / "model.json"
            (directory / "linked-model.json").symlink_to(target)
        before = {path.name: path.read_bytes() for path in (tmp_path / "experiments").glob("*.json")}

        with pytest.raises(ValueError, match="must not contain symlinks"):
            await service.dispatch(experiment.id, "evaluator")

        after = {path.name: path.read_bytes() for path in (tmp_path / "experiments").glob("*.json")}
        assert before == after
        assert service.get(experiment.id).status is ExperimentStatus.DEVELOP
        assert service.get(experiment.id).evaluation is None
        assert not subagents.dispatches

    asyncio.run(run_test())


def test_policy_bundle_symlink_does_not_prevent_reading_history_or_cancelling(tmp_path: Path) -> None:
    """New bundle requirements leave saved jobs and their receipts accessible."""

    async def run_test() -> None:
        """Keep an old attempt readable after its directory becomes a symlink."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Historical model", slug="historical-model")
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)
        bundle_path, _ = _evaluation_inputs(tmp_path)
        job = await service.dispatch(experiment.id, "evaluator")
        _write_evaluation_receipt(service, experiment.id)
        spec = service.get(experiment.id).evaluation
        assert spec is not None
        receipt = service.artifact_path(spec.result_path).read_bytes()
        bundle = tmp_path / bundle_path
        actual = tmp_path / "historical-model"
        bundle.rename(actual)
        bundle.symlink_to(actual, target_is_directory=True)

        restored = service.get(experiment.id)

        assert restored.evaluation == spec
        assert service.artifact_path(spec.result_path).read_bytes() == receipt
        assert EvaluationRequest.model_validate_json(job.prompt).request_id == spec.request_id
        await service.cancel(experiment.id)
        assert service.get(experiment.id).status is ExperimentStatus.FAIL
        assert job.status is SubagentJobStatus.CANCELLED

    asyncio.run(run_test())


def test_new_development_uses_updated_fixed_handoff_and_preserves_old_receipt(tmp_path: Path) -> None:
    """New evaluation reads the latest fixed handoff rather than a previous input path."""

    async def run_test() -> None:
        """Replace the frozen candidate while keeping earlier attempt artifacts."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Updated final model", slug="updated-final-model")
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)
        _evaluation_inputs(tmp_path)
        old_job = await service.dispatch(experiment.id, "evaluator")
        old_spec = service.get(experiment.id).evaluation
        assert old_spec is not None
        _write_evaluation_receipt(service, experiment.id)
        old_receipt = service.artifact_path(old_spec.result_path)
        receipt_bytes = old_receipt.read_bytes()
        old_job.status = SubagentJobStatus.DONE

        development = await service.dispatch(experiment.id, "developer", prompt="Train the improved final model.")
        assert service.get(experiment.id).evaluation is None
        assert experiment.run_dir_path is not None
        handoff = tmp_path / experiment.run_dir_path / "policy-bundle"
        (handoff / "model.json").write_text('{"improved": true}', encoding="utf-8")
        (handoff / "loader.py").write_text("# New final model\n", encoding="utf-8")
        development.status = SubagentJobStatus.DONE

        await service.dispatch(experiment.id, "evaluator")
        current = service.get(experiment.id).evaluation
        assert current is not None
        assert current.inputs == old_spec.inputs == {"policy_bundle": experiment.run_dir_path / "policy-bundle"}
        assert current.input_hashes != old_spec.input_hashes
        assert current.request_id != old_spec.request_id
        assert not service.artifact_path(current.result_path).exists()
        assert old_receipt.read_bytes() == receipt_bytes
        assert service.artifact_path(old_spec.result_path) == old_receipt
        historical_request = EvaluationRequest.model_validate_json(old_job.prompt)
        assert service.artifact_path(historical_request.result_path).read_bytes() == receipt_bytes
        assert current.result_path.parent.parent.parent == experiment.run_dir_path / "policy-bundle"
        with pytest.raises(ValueError, match="inputs changed"):
            validate_evaluation_result(tmp_path, old_spec)
        assert f"{experiment.run_dir_path}/policy-bundle/model.json" in current.input_hashes

    asyncio.run(run_test())
