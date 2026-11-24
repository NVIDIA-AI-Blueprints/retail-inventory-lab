# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for experiment registry and service behavior."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from evaluation_test_utils import record_evaluation
from eventbus_test_utils import wait_for_callbacks
from inventory_arena.config import EvaluationConfig, MetricCatalog
from inventory_arena.services.eventbus import EventBus
from inventory_arena.services.experiments import (
    Experiment,
    ExperimentActionRejectedError,
    ExperimentBlock,
    ExperimentNotFoundError,
    ExperimentParentRequiredError,
    ExperimentService,
    ExperimentStatus,
    JudgeAction,
)
from inventory_arena.services.experiments.conversation import ConversationMessage
from inventory_arena.services.experiments.events import (
    ExperimentBlocked,
    ExperimentResultsChanged,
    ExperimentStatusChanged,
    ExperimentUpdated,
    Stop,
)
from inventory_arena.services.experiments.service import (
    ALLOWED_TRANSITIONS,
    ARENA_MESSAGE_AUTHOR,
    EVALUATION_RESULT_PATH_METADATA_KEY,
    EVALUATION_RUN_ID_METADATA_KEY,
    EVALUATION_SEND_BACK_LIMIT,
    EXPERIMENT_GENERATION_METADATA_KEY,
    EXPERIMENT_ID_METADATA_KEY,
    EXPERIMENT_JOB_ROLE_METADATA_KEY,
    REVIEW_SEND_BACK_LIMIT,
)
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import (
    SteeringDelivery,
    SubagentJob,
    SubagentJobStatus,
    SubagentServiceClosingError,
    SubagentSteeringCapability,
    SubagentSteeringError,
)
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessBackend
from inventory_arena.services.subagents.backends.evaluation.contract import (
    EvaluationRequest,
)
from inventory_arena.services.subagents.events import JobCancelled, JobEnd, JobSteering
from inventory_arena.services.subagents.models import SteeringOutcome
from inventory_arena.services.subagents.runner import job_event_payload

_ALIVE = {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING, SubagentJobStatus.WAITING}
_METRICS = {
    "mean_total_cost": 1234.5,
    "mean_fill_rate_percentage": 98.7,
    "mean_service_level_percentage": 97.2,
    "total_cost_std": 45.6,
    "cvar_95_total_cost": 1400.0,
}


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
        self.superseded_threads: list[tuple[str, str]] = []
        self.stopped_runs: list[str] = []
        self.failing_subagents: set[str] = set()
        self.dispatch_errors: dict[str, BaseException] = {}
        self.steering_supported = True
        self.steering_outcome: SteeringOutcome = "injected"
        self.steered: list[tuple[str, str, str]] = []
        self.unowned_turn_threads: set[tuple[str, str]] = set()
        self._evaluation_backend = EvaluationProcessBackend(config=evaluation_config or EvaluationConfig())
        self._evaluation_backend.set_workspace_root(Path.cwd())

    def set_workspace_root(self, workspace_root: Path) -> None:
        """Use the fixture's project boundary when preparing evaluation inputs."""
        self._evaluation_backend.set_workspace_root(workspace_root)

    async def dispatch(
        self,
        subagent_name: str,
        prompt: str | None = None,
        *,
        messages: Sequence[ConversationMessage] | None = None,
        experiment_id: str | None = None,
        run_dir: Path | None = None,
        src_dir: Path | None = None,
        report_path: Path | None = None,
        plan_path: Path | None = None,
        thread_id: str | None = None,
        launch_metadata: dict[str, object] | None = None,
        parent_run_id: str | None = None,
    ) -> SubagentJob:
        """Persist raw agent prompts or a prepared evaluator request."""
        if subagent_name in self.failing_subagents:
            raise RuntimeError(f"{subagent_name} backend unavailable")
        if subagent_name in self.dispatch_errors:
            raise self.dispatch_errors[subagent_name]
        metadata = dict(launch_metadata or {})
        if experiment_id is not None:
            metadata[EXPERIMENT_ID_METADATA_KEY] = experiment_id
            metadata[EXPERIMENT_JOB_ROLE_METADATA_KEY] = subagent_name
        for name, path in (
            ("run_dir", run_dir), ("src_dir", src_dir),
            ("report_path", report_path), ("plan_path", plan_path),
        ):
            if path is not None:
                metadata[name] = path.as_posix()
        task = prompt or ""
        if subagent_name == "evaluator":
            if prompt is not None or thread_id is not None:
                raise ValueError("Evaluator dispatch does not accept a prompt or thread_id.")
            assert run_dir is not None and src_dir is not None
            request = self._evaluation_backend.prepare_request(run_dir, src_dir)
            task = request.model_dump_json()
            metadata.update(
                evaluation_request_id=request.request_id,
                evaluation_log_path=request.log_path.as_posix(),
            )
        elif messages is None and (prompt is None or not prompt.strip()):
            raise ValueError("Developer dispatch requires a nonblank prompt.")
        # Each judge review starts a fresh session; resumable workers keep one thread.
        default_thread = f"judge-thread-{len(self.jobs)}" if subagent_name == "judge" else f"{subagent_name}-thread"
        job = SubagentJob(
            subagent=subagent_name,
            thread_id=thread_id or default_thread,
            prompt=task,
            messages=[message.model_copy(deep=True) for message in messages or ()],
            launch_metadata=metadata,
            parent_run_id=parent_run_id,
        )
        self.jobs[job.run_id] = job
        self.dispatches.append(
            {
                "subagent_name": subagent_name,
                "task": task,
                "thread_id": thread_id,
                "launch_metadata": metadata,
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

    async def continue_interrupted_job(
        self,
        run_id: str,
        prompt: str | None = None,
        *,
        messages: Sequence[ConversationMessage] | None = None,
        launch_metadata: dict[str, object] | None = None,
    ) -> SubagentJob:
        """Create a continuation run for a fake job."""
        original = self.jobs[run_id]
        return await self.dispatch(
            original.subagent,
            prompt,
            messages=messages,
            thread_id=original.thread_id,
            launch_metadata={**original.launch_metadata, **(launch_metadata or {})},
            parent_run_id=run_id,
        )

    async def stop_thread(
        self,
        subagent_name: str,
        thread_id: str,
        *,
        superseded: bool = False,
    ) -> None:
        """Cancel active fake jobs on one subagent thread."""
        self.stopped_threads.append((subagent_name, thread_id))
        if superseded:
            self.superseded_threads.append((subagent_name, thread_id))
        for job in self.jobs.values():
            if (
                job.subagent == subagent_name
                and job.thread_id == thread_id
                and job.status in {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING, SubagentJobStatus.WAITING}
            ):
                job.status = SubagentJobStatus.CANCELLED
                job.superseded = superseded

    async def stop_run(self, run_id: str, *, superseded: bool = False) -> None:
        """Stop one run like SubagentService, including a judge run whose session has no thread yet."""
        job = self.jobs[run_id]
        if job.status not in _ALIVE:
            return
        if job.thread_id is not None:
            await self.stop_thread(job.subagent, job.thread_id, superseded=superseded)
            return
        self.stopped_runs.append(run_id)
        job.status = SubagentJobStatus.CANCELLED
        job.superseded = superseded

    def has_unowned_turn(self, subagent_name: str, thread_id: str) -> bool:
        """Report a thread whose agent started a turn of its own for a steering message."""
        return (subagent_name, thread_id) in self.unowned_turn_threads

    def steering_status(self, run_id: str) -> SubagentSteeringCapability:
        """Report steering like SubagentService: only running agent runs on a capable connection."""
        job = self.jobs[run_id]
        if job.launch_metadata.get(EXPERIMENT_JOB_ROLE_METADATA_KEY) == "evaluator":
            return SubagentSteeringCapability(supported=False, reason="The process evaluator has no ACP session.")
        if job.status not in {SubagentJobStatus.RUNNING, SubagentJobStatus.WAITING}:
            return SubagentSteeringCapability(supported=False, reason="The run is not running.")
        if not self.steering_supported:
            return SubagentSteeringCapability(supported=False, reason="The agent does not advertise steering.")
        return SubagentSteeringCapability(supported=True, connection_generation=3)

    async def steer(self, run_id: str, *, message_id: str, content: str) -> SteeringDelivery:
        """Record one delivery per message ID with the scripted outcome."""
        job = self.jobs[run_id]
        existing = next((delivery for delivery in job.steering if delivery.message_id == message_id), None)
        if existing is not None:
            return existing
        capability = self.steering_status(run_id)
        if not capability.supported:
            raise SubagentSteeringError(capability.reason or "Not steerable.")
        delivery = SteeringDelivery(
            message_id=message_id, content=content, outcome=self.steering_outcome, connection_generation=3,
        )
        job.steering = [*job.steering, delivery]
        self.steered.append((run_id, message_id, content))
        return delivery


def _service(
    tmp_path: Path,
    event_bus: EventBus | None = None,
    subagents: _FakeSubagents | None = None,
    *,
    registry: Registry[Experiment] | None = None,
    progression: bool = False,
) -> ExperimentService:
    """Build an isolated experiment service, optionally advancing completed runs."""
    if subagents is not None:
        subagents.set_workspace_root(tmp_path)
    service = ExperimentService(
        registry=registry or _experiment_registry(tmp_path / "experiments"),
        repo_root=tmp_path,
        subagents=subagents,  # type: ignore[arg-type]
        event_bus=event_bus,
    )
    if progression:
        service.start_progression()
    return service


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
        first = await service.dispatch(experiment.id, "developer", message="Implement the policy.")
        second = await service.dispatch(experiment.id, "developer", message="Evaluate the policy.")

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
        finalized = service.finalize(experiment.id, status=ExperimentStatus.SUCCESS)
        assert finalized.plan_md_path == experiment.plan_md_path
        assert finalized.metrics["mean_total_cost"] == 1234.5

        restarted = await service.restart(experiment.id)

        assert restarted.status is ExperimentStatus.DRAFT
        assert restarted.metrics == {}
        assert restarted.provisional_metrics == {}
        assert restarted.evaluation is None
        assert restarted.generation == finalized.generation + 1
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
        active_job = await service.dispatch(experiment.id, "developer", message="Implement the policy.")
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
            receipt_path = _receipt_path(service, current.evaluation)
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

    deleted = asyncio.run(service.delete(experiment.id))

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
        job = await service.dispatch(experiment.id, "developer", message="Develop the policy.")

        with pytest.raises(ExperimentActionRejectedError, match=job.run_id):
            await service.delete(experiment.id)

        assert service.get(experiment.id).id == experiment.id

    asyncio.run(run_test())


def test_cancel_stops_active_jobs_and_finishes_experiment_as_failed(tmp_path: Path) -> None:
    """Cancellation stops linked work and records a terminal failure report."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Policy search", slug="policy-search")
        job = await service.dispatch(experiment.id, "developer", message="Develop the policy.")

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
            "developer", message="Implement the selected policy.",
            thread_id="developer-thread",
        )
        second_development = await service.dispatch(
            experiment.id,
            "developer", message="Run the evaluation fixes.",
            thread_id="developer-thread",
        )

        jobs = subagents.list_jobs(launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment.id})

        assert service.get(experiment.id).status is ExperimentStatus.DEVELOP
        assert [job for job in jobs if job.experiment_role == "developer"] == [development, second_development]
        assert development.launch_metadata[EXPERIMENT_ID_METADATA_KEY] == experiment.id
        assert development.launch_metadata[EXPERIMENT_JOB_ROLE_METADATA_KEY] == "developer"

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

        updated = service.finalize(experiment.id, status=ExperimentStatus.SUCCESS)

        assert updated.status is ExperimentStatus.SUCCESS
        assert updated.metrics == {
            "mean_total_cost": 1234.5,
            "mean_fill_rate_percentage": 98.7,
            "mean_service_level_percentage": 97.2,
            "total_cost_std": 45.6,
            "cvar_95_total_cost": 1400.0,
        }
        assert updated.provisional_metrics == {}
        assert updated.plan_md_path == experiment.plan_md_path
        assert updated.plan_md_path.read_text(encoding="utf-8") == "# Approved plan\n"
        assert experiment.report_md_path is not None
        assert experiment.report_md_path.read_text(encoding="utf-8") == "# Final report\n\nThe policy improved cost.\n"
        assert (await result_event).payload["id"] == experiment.id
        terminal_event = await status_event
        assert terminal_event.payload["status"] == "SUCCESS"
        assert terminal_event.payload["previous_status"] == "JUDGE"
        assert service.get(experiment.id) == updated

    asyncio.run(run_test())


def test_service_finalization_is_idempotent_for_exact_replay(tmp_path: Path) -> None:
    """Replaying a persisted finalize action returns the terminal experiment."""
    service = _service(tmp_path)
    experiment = service.create(name="Failed policy", slug="failed-policy")
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    assert experiment.report_md_path is not None
    experiment.report_md_path.write_text("# Failure report\n", encoding="utf-8")

    first = service.finalize(experiment.id, status=ExperimentStatus.FAIL)
    second = service.finalize(experiment.id, status=ExperimentStatus.FAIL)

    assert second == first


@pytest.mark.parametrize("status", [ExperimentStatus.DEVELOP, ExperimentStatus.EVALUATE])
def test_successful_finalization_requires_evaluation_pending_review(
    tmp_path: Path, status: ExperimentStatus,
) -> None:
    """Success needs provisional metrics from a valid evaluation; callers cannot supply metrics."""
    service = _service(tmp_path, subagents=_FakeSubagents())
    experiment = service.create(name="Policy search", slug="policy-search")
    service.set_status(experiment.id, status)
    assert experiment.report_md_path is not None
    experiment.report_md_path.write_text("# Final report\n", encoding="utf-8")

    with pytest.raises(ExperimentActionRejectedError, match="valid evaluation pending review"):
        service.finalize(experiment.id, status=ExperimentStatus.SUCCESS)
    with pytest.raises(ExperimentActionRejectedError, match="valid evaluation pending review"):
        asyncio.run(service.finish(experiment.id))

    assert service.get(experiment.id).status is status
    assert service.get(experiment.id).metrics == {}
    assert experiment.report_md_path.read_text(encoding="utf-8") == "# Final report\n"


def test_failed_finalization_keeps_provisional_metrics_unofficial(tmp_path: Path) -> None:
    """A failed experiment keeps its pending results visible without promoting them."""
    registry = _experiment_registry(tmp_path / "experiments")
    subagents = _FakeSubagents()
    service = _service(tmp_path, subagents=subagents, registry=registry)
    experiment = service.create(name="Failed policy", slug="failed-policy")
    assert experiment.report_md_path is not None
    experiment.report_md_path.write_text("# Failure report\n\nEvaluation stopped early.\n", encoding="utf-8")
    record_evaluation(service, registry, experiment.id, _METRICS, jobs=subagents.jobs)

    updated = service.finalize(experiment.id, status=ExperimentStatus.FAIL)

    assert updated.status is ExperimentStatus.FAIL
    assert updated.metrics == {}
    assert updated.provisional_metrics == _METRICS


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

        development = await service.dispatch(experiment.id, "developer", message="Implement the completed plan.")
        jobs = subagents.list_jobs(launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment.id})

        assert service.get(experiment.id).status is ExperimentStatus.DEVELOP
        assert [job for job in jobs if job.experiment_role == "developer"] == [development]
        assert development.prompt == ""
        assert development.messages[-1].content == "Implement the completed plan."
        assert development.launch_metadata["run_dir"] == experiment.run_dir_path.as_posix()
        assert development.launch_metadata["src_dir"] == experiment.src_dir_path.as_posix()
        assert development.launch_metadata["report_path"] == experiment.report_md_path.as_posix()
        assert development.launch_metadata["plan_path"] == experiment.plan_md_path.as_posix()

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
        ("developer", {"message": ""}, "must not be blank"),
        ("developer", {"message": " \n "}, "must not be blank"),
        ("evaluator", {"message": ""}, "must not be blank"),
        ("evaluator", {"thread_id": "old-thread"}, "cannot resume a thread"),
        ("researcher", {"message": "Search policies"}, "Unknown experiment subagent"),
        ("judge", {"message": "Review the policy"}, "Unknown experiment subagent"),
        ("evaluator", {"actor_run_id": "judge-run"}, "only dispatch the developer"),
        ("developer", {"actor_run_id": "judge-run"}, "requires a message"),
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
        if subagent == "evaluator":
            experiment = service.set_status(experiment.id, ExperimentStatus.DEVELOP)

        with pytest.raises(ExperimentActionRejectedError, match=message):
            await service.dispatch(experiment.id, subagent, **arguments)

        assert service.get(experiment.id) == experiment
        assert not subagents.dispatches

    asyncio.run(run_test())


def _receipt_path(service: ExperimentService, spec: EvaluationRequest) -> Path:
    """Locate the result file chosen by this test's project runner."""
    return service.artifact_path(spec.run_dir_path / "policy-bundle/eval" / spec.request_id / "evaluation.json")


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
        "metrics": metrics,
    }
    result_path = _receipt_path(service, spec)
    result_path.parent.mkdir(parents=True)
    result_path.write_text(json.dumps(receipt), encoding="utf-8")
    for job in service._require_subagents().list_jobs(launch_metadata={"evaluation_request_id": spec.request_id}):
        if job.subagent == "evaluator":
            job.response = json.dumps(receipt)
    return metrics


def _latest(subagents: _FakeSubagents, role: str) -> SubagentJob:
    """Return the most recently dispatched fake job for one experiment role."""
    jobs = [job for job in subagents.jobs.values() if job.launch_metadata.get(EXPERIMENT_JOB_ROLE_METADATA_KEY) == role]
    assert jobs, f"no {role} job was dispatched"
    return jobs[-1]


async def _review(service: ExperimentService, subagents: _FakeSubagents, evaluation: SubagentJob) -> SubagentJob:
    """Complete an evaluation through progression and return the judge run it starts."""
    evaluation.status = SubagentJobStatus.DONE
    enabled = service.progression_enabled
    service.start_progression()
    try:
        await service.handle_events(JobEnd(job_event_payload(evaluation)))
    finally:
        if not enabled:
            service.stop_progression()
    assert service.get(evaluation.launch_metadata[EXPERIMENT_ID_METADATA_KEY]).status is ExperimentStatus.JUDGE
    return _latest(subagents, "judge")


@pytest.mark.parametrize("finalized", [False, True])
def test_developer_dispatch_replay_preserves_later_evaluation(tmp_path: Path, finalized: bool) -> None:
    """Replaying an old dispatch cannot clear newer official evidence or final metrics."""

    async def run_test() -> None:
        """Advance past development, then repeat its already recorded dispatch message."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Replay development", slug="replay-development")
        development = await service.dispatch(
            experiment.id, "developer", message="Implement policy A.", message_id="user:development",
        )
        development.status = SubagentJobStatus.DONE
        _evaluation_inputs(tmp_path)
        evaluation = await service.dispatch(experiment.id, "evaluator")
        if finalized:
            _write_evaluation_receipt(service, experiment.id)
            assert experiment.report_md_path is not None
            service.artifact_path(experiment.report_md_path).write_text("# Evaluated policy\n", encoding="utf-8")
            await _review(service, subagents, evaluation)
            await service.finish(experiment.id)
        current = service.get(experiment.id)

        replay = await service.dispatch(
            experiment.id, "developer", message="Implement policy A.", message_id="user:development",
        )

        assert replay == development
        assert service.get(experiment.id) == current
        assert len(subagents.dispatches) == (3 if finalized else 2)

    asyncio.run(run_test())


@pytest.mark.parametrize("evaluator_alias", [False, True])
def test_evaluation_dispatch_owns_stage_and_frozen_request(tmp_path: Path, evaluator_alias: bool) -> None:
    """Evaluation dispatches a structured process request to its own backend."""

    async def run_test() -> None:
        """Dispatch once and replay the same dispatch message ID."""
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
            experiment.id, "evaluator", message_id="user:evaluate",
        )
        current = service.get(experiment.id)

        assert current.status is ExperimentStatus.EVALUATE
        assert current.evaluation is not None
        assert current.metrics == {}
        assert job.experiment_role == "evaluator"
        assert job.subagent == "evaluator"
        assert job.launch_metadata["evaluation_request_id"] == current.evaluation.request_id
        assert subagents.dispatches[-1]["thread_id"] is None
        request = EvaluationRequest.model_validate_json(job.prompt)
        assert request.run_dir_path == experiment.run_dir_path
        assert request.src_dir_path == experiment.src_dir_path
        assert request.request_id == current.evaluation.request_id
        assert request.log_path == current.evaluation.log_path
        assert request.log_path == experiment.run_dir_path / f"evaluation-{request.request_id}.log"
        assert request.runner == current.evaluation.runner == ["bash", "evaluation/run.sh"]
        assert subagents.dispatches[-1]["subagent_name"] == "evaluator"
        assert set(json.loads(job.prompt)) == {
            "run_dir_path", "src_dir_path", "log_path", "request_id", "runner",
        }

        replay = await service.dispatch(
            experiment.id, "evaluator", message_id="user:evaluate",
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


@pytest.mark.parametrize("mutation", ["missing", "request", "metrics", "failed_job"])
def test_success_requires_completed_job_and_matching_result(tmp_path: Path, mutation: str) -> None:
    """Only the current completed evaluation may supply the promoted metrics."""

    async def run_test() -> None:
        registry = _experiment_registry(tmp_path / "experiments")
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents, registry=registry)
        experiment = service.create(name="Evaluated policy", slug="evaluated-policy")
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)
        evaluation = await service.dispatch(experiment.id, "evaluator")
        _write_evaluation_receipt(service, experiment.id)
        assert experiment.report_md_path is not None
        service.artifact_path(experiment.report_md_path).write_text("# Evaluated policy\n")
        judge = await _review(service, subagents, evaluation)
        judge.status = SubagentJobStatus.DONE
        if mutation == "missing":
            evaluation.response = ""
        elif mutation == "request":
            receipt = json.loads(evaluation.response)
            receipt["request_id"] = "older-attempt"
            evaluation.response = json.dumps(receipt)
        elif mutation == "metrics":
            stored = registry.get(experiment.id)
            assert stored is not None
            stored.provisional_metrics = {**stored.provisional_metrics, "mean_total_cost": 1.0}
            registry.save(stored)
        else:
            evaluation.status = SubagentJobStatus.FAIL

        with pytest.raises(ExperimentActionRejectedError, match="Invalid evaluation evidence"):
            service.finalize(experiment.id, status=ExperimentStatus.SUCCESS)
        with pytest.raises(ExperimentActionRejectedError, match="Invalid evaluation evidence"):
            await service.finish(experiment.id)
        assert service.get(experiment.id).status is ExperimentStatus.JUDGE

    asyncio.run(run_test())


def test_evaluation_receipt_promotes_native_metrics(tmp_path: Path) -> None:
    """A reviewed receipt's catalog metrics become official only after the review stops running."""

    async def run_test() -> None:
        """Finalize only after the evaluator and the current review have finished."""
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

        with pytest.raises(ExperimentActionRejectedError, match="valid evaluation pending review"):
            service.finalize(experiment.id, status=ExperimentStatus.SUCCESS)
        judge = await _review(service, subagents, evaluation)
        with pytest.raises(ExperimentActionRejectedError, match="active experiment jobs"):
            service.finalize(experiment.id, status=ExperimentStatus.SUCCESS)
        judge.status = SubagentJobStatus.DONE

        completed = service.finalize(experiment.id, status=ExperimentStatus.SUCCESS)

        assert completed.status is ExperimentStatus.SUCCESS
        assert completed.metrics == metrics
        assert completed.provisional_metrics == {}
        assert completed.evaluation is not None
        assert service.finalize(experiment.id, status=ExperimentStatus.SUCCESS) == completed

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
            message_id="user:previous-evaluation",
        )
        _write_evaluation_receipt(service, experiment.id)
        assert experiment.report_md_path is not None
        report = service.artifact_path(experiment.report_md_path)
        report.write_text("# Frozen candidate evaluation\n", encoding="utf-8")
        judge = await _review(service, subagents, previous_job)
        judge.status = SubagentJobStatus.DONE
        completed = service.finalize(experiment.id, status=terminal_status)
        previous_spec = completed.evaluation
        assert previous_spec is not None
        previous_receipt = _receipt_path(service, previous_spec)
        receipt_bytes = previous_receipt.read_bytes()

        replay = await service.dispatch(
            experiment.id,
            "evaluator",
            message_id="user:previous-evaluation",
        )
        assert replay == previous_job
        assert service.get(experiment.id) == completed

        current_job = await service.dispatch(
            experiment.id,
            "evaluator",
            message_id="user:reevaluation",
        )
        current = service.get(experiment.id)
        assert current.status is ExperimentStatus.EVALUATE
        assert current.metrics == {}
        assert current.provisional_metrics == {}
        assert current.evaluation is not None
        assert current.evaluation.request_id != previous_spec.request_id
        assert current.evaluation.log_path != previous_spec.log_path
        assert current.evaluation.run_dir_path == previous_spec.run_dir_path
        assert not _receipt_path(service, current.evaluation).exists()
        assert previous_receipt.read_bytes() == receipt_bytes
        assert report.read_text(encoding="utf-8") == "# Frozen candidate evaluation\n"
        assert subagents.list_jobs() == [previous_job, judge, current_job]
        assert [job.experiment_role for job in subagents.list_jobs()] == ["evaluator", "judge", "evaluator"]

        repeated = await service.dispatch(
            experiment.id,
            "evaluator",
            message_id="user:reevaluation",
        )
        assert repeated == current_job
        assert service.get(experiment.id) == current
        assert len(subagents.dispatches) == 3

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
        _write_evaluation_receipt(service, experiment.id)
        assert experiment.report_md_path is not None
        service.artifact_path(experiment.report_md_path).write_text("# Previous results\n", encoding="utf-8")
        judge = await _review(service, subagents, previous_job)
        judge.status = SubagentJobStatus.DONE
        completed = service.finalize(experiment.id, status=terminal_status)
        active_job = await subagents.dispatch(
            "developer",
            "Existing experiment work.",
            launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment.id, EXPERIMENT_JOB_ROLE_METADATA_KEY: "developer"},
        )

        with pytest.raises(ExperimentActionRejectedError, match="active experiment work"):
            await service.dispatch(experiment.id, "evaluator")

        assert service.get(experiment.id) == completed
        assert subagents.list_jobs() == [previous_job, judge, active_job]
        assert len(subagents.dispatches) == 3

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
        development = await service.dispatch(experiment.id, "developer", message="Implement policy.")
        _evaluation_inputs(tmp_path)
        with pytest.raises(ExperimentActionRejectedError, match="active experiment work"):
            await service.dispatch(
                experiment.id, "evaluator",
            )
        development.status = SubagentJobStatus.DONE
        evaluation = await service.dispatch(
            experiment.id, "evaluator",
        )
        with pytest.raises(ExperimentActionRejectedError, match="active evaluation"):
            await service.dispatch(experiment.id, "developer", message="Fix the policy.")
        evaluation.status = SubagentJobStatus.DONE
        await service.dispatch(experiment.id, "developer", message="Fix the policy.")

        current = service.get(experiment.id)
        assert current.status is ExperimentStatus.DEVELOP
        assert current.evaluation is None
        assert current.metrics == {}

    asyncio.run(run_test())


def test_failed_evaluation_dispatch_preserves_experiment_state(tmp_path: Path) -> None:
    """An unaccepted evaluation cannot replace experiment evidence or status."""

    class FailingSubagents(_FakeSubagents):
        """Reject dispatch before a subagent job has been accepted."""

        async def dispatch(self, *args: object, **kwargs: object) -> SubagentJob:
            """Fail before persisting a job or scheduling external work."""
            raise RuntimeError("backend unavailable")

    async def run_test() -> None:
        """Attempt dispatch without changing the current experiment."""
        with pytest.raises(RuntimeError, match="backend unavailable"):
            await service.dispatch(
                experiment.id, "evaluator",
            )

    service = _service(tmp_path, subagents=FailingSubagents())
    experiment = service.create(name="Failed startup", slug="failed-startup")
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    _evaluation_inputs(tmp_path)
    before = service.get(experiment.id)
    asyncio.run(run_test())

    assert service.get(experiment.id) == before


@pytest.mark.parametrize("continue_development", [False, True])
def test_failed_development_update_cancels_accepted_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, continue_development: bool,
) -> None:
    """Dispatch and continuation preserve prior evidence when the board save fails."""
    subagents = _FakeSubagents()
    registry = _experiment_registry(tmp_path / "experiments")
    service = ExperimentService(registry=registry, repo_root=tmp_path, subagents=subagents)  # type: ignore[arg-type]
    experiment = service.create(name="Preserve evidence", slug="preserve-evidence")

    def fail_development_save(record: Experiment) -> None:
        """Fail the board write after the worker was accepted."""
        if record.status is ExperimentStatus.DEVELOP:
            raise OSError("experiment write failed")
        save_experiment(record)

    async def run_test() -> None:
        """Reject new work without leaving an active job behind."""
        original = await service.dispatch(experiment.id, "developer", message="Train the candidate.")
        original.status = SubagentJobStatus.INTERRUPTED
        record_evaluation(service, registry, experiment.id, {"mean_total_cost": 12}, jobs=subagents.jobs)
        before = service.get(experiment.id)
        before.metrics = {"mean_total_cost": 12}
        registry.save(before)
        monkeypatch.setattr(registry, "save", fail_development_save)

        with pytest.raises(OSError, match="experiment write failed"):
            if continue_development:
                await service.continue_job(experiment.id, original.run_id, "Improve the candidate.")
            else:
                await service.dispatch(experiment.id, "developer", message="Improve the candidate.")

        accepted = list(subagents.jobs.values())[-1]
        assert accepted.run_id != original.run_id
        assert accepted.status is SubagentJobStatus.CANCELLED
        assert subagents.stopped_threads == [(accepted.subagent, accepted.thread_id)]
        after = service.get(experiment.id)
        assert after.status is before.status
        assert after.evaluation == before.evaluation
        assert after.metrics == before.metrics
        assert after.messages[-1].content == "Improve the candidate."

    save_experiment = registry.save
    asyncio.run(run_test())


@pytest.mark.parametrize("subagent", ["developer", "evaluator"])
def test_dispatch_retains_metadata_edits_during_worker_setup(tmp_path: Path, subagent: str) -> None:
    """A worker's asynchronous setup cannot overwrite a concurrent metadata edit."""

    class EditingSubagents(_FakeSubagents):
        """Update experiment metadata while accepting a worker."""

        async def dispatch(self, *args: object, **kwargs: object) -> SubagentJob:
            """Simulate a rename while an ACP connection is being established."""
            job = await super().dispatch(*args, **kwargs)  # type: ignore[arg-type]
            service.update(experiment.id, name="Renamed during setup")
            return job

    async def run_test() -> None:
        """Accept the worker after a newer experiment record has been saved."""
        prompt = "Train the candidate." if subagent == "developer" else None
        await service.dispatch(experiment.id, subagent, message=prompt)  # type: ignore[arg-type]

        current = service.get(experiment.id)
        assert current.name == "Renamed during setup"
        expected_status = ExperimentStatus.DEVELOP if subagent == "developer" else ExperimentStatus.EVALUATE
        assert current.status is expected_status

    service = _service(tmp_path, subagents=EditingSubagents())
    experiment = service.create(name="Initial name", slug="metadata-edit")
    service.set_status(experiment.id, ExperimentStatus.DEVELOP)
    _evaluation_inputs(tmp_path)
    asyncio.run(run_test())


def test_continuing_experiment_job_appends_role_history(tmp_path: Path) -> None:
    """An interrupted job continuation remains linked under the original experiment role."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Policy search", slug="policy-search")
        original = await service.dispatch(experiment.id, "developer", message="Implement policies.")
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
        original = await service.dispatch(experiment.id, "developer", message="Implement the policy.")
        original.status = SubagentJobStatus.INTERRUPTED

        continued = await service.continue_job(experiment.id, original.run_id, "Finish the evaluation.")

        assert continued.prompt == ""
        assert continued.messages[-1].content == "Finish the evaluation."
        assert continued.launch_metadata["report_path"] == experiment.report_md_path.as_posix()
        assert continued.launch_metadata["run_dir"] == experiment.run_dir_path.as_posix()

    asyncio.run(run_test())


def test_developer_continuation_refreshes_missing_experiment_paths(tmp_path: Path) -> None:
    """Older jobs receive current artifact paths when their work resumes."""

    async def run_test() -> None:
        """Continue a persisted job that predates experiment path metadata."""
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Resume development", slug="resume-development")
        original = SubagentJob(
            subagent="developer",
            thread_id="previous-thread",
            status=SubagentJobStatus.INTERRUPTED,
            prompt="Implement the policy.",
            launch_metadata={
                EXPERIMENT_ID_METADATA_KEY: experiment.id,
                EXPERIMENT_JOB_ROLE_METADATA_KEY: "developer",
            },
        )
        subagents.jobs[original.run_id] = original

        continued = await service.continue_job(experiment.id, original.run_id, "Finish the policy.")

        assert continued.prompt == ""
        assert continued.messages[-1].content == "Finish the policy."
        assert continued.parent_run_id == original.run_id
        assert continued.launch_metadata[EXPERIMENT_ID_METADATA_KEY] == experiment.id
        assert continued.launch_metadata[EXPERIMENT_JOB_ROLE_METADATA_KEY] == "developer"
        assert continued.launch_metadata["run_dir"] == experiment.run_dir_path.as_posix()
        assert continued.launch_metadata["src_dir"] == experiment.src_dir_path.as_posix()
        assert continued.launch_metadata["report_path"] == experiment.report_md_path.as_posix()
        assert continued.launch_metadata["plan_path"] == experiment.plan_md_path.as_posix()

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



def test_dispatch_leaves_candidate_validation_to_runner(tmp_path: Path) -> None:
    """Missing tool-specific candidate files cannot prevent generic process dispatch."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Custom evaluator", slug="custom-evaluator")
        service.set_status(experiment.id, ExperimentStatus.DEVELOP)

        job = await service.dispatch(experiment.id, "evaluator")

        assert job.experiment_role == "evaluator"
        assert service.get(experiment.id).status is ExperimentStatus.EVALUATE
        assert not (tmp_path / experiment.run_dir_path / "policy-bundle").exists()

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
        receipt = _receipt_path(service, spec).read_bytes()
        bundle = tmp_path / bundle_path
        actual = tmp_path / "historical-model"
        bundle.rename(actual)
        bundle.symlink_to(actual, target_is_directory=True)

        restored = service.get(experiment.id)

        assert restored.evaluation == spec
        assert _receipt_path(service, spec).read_bytes() == receipt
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
        old_receipt = _receipt_path(service, old_spec)
        receipt_bytes = old_receipt.read_bytes()
        old_job.status = SubagentJobStatus.DONE

        development = await service.dispatch(experiment.id, "developer", message="Train the improved final model.")
        assert service.get(experiment.id).evaluation is None
        assert experiment.run_dir_path is not None
        handoff = tmp_path / experiment.run_dir_path / "policy-bundle"
        (handoff / "model.json").write_text('{"improved": true}', encoding="utf-8")
        (handoff / "loader.py").write_text("# New final model\n", encoding="utf-8")
        development.status = SubagentJobStatus.DONE

        await service.dispatch(experiment.id, "evaluator")
        current = service.get(experiment.id).evaluation
        assert current is not None
        assert current.run_dir_path == old_spec.run_dir_path == experiment.run_dir_path
        assert current.request_id != old_spec.request_id
        assert not _receipt_path(service, current).exists()
        assert old_receipt.read_bytes() == receipt_bytes
        assert _receipt_path(service, old_spec) == old_receipt
        historical_request = EvaluationRequest.model_validate_json(old_job.prompt)
        assert _receipt_path(service, historical_request).read_bytes() == receipt_bytes
        assert old_job.response is not None
        assert json.loads(old_job.response)["request_id"] == old_spec.request_id

    asyncio.run(run_test())


# Automatic progression: Develop -> Evaluate -> Judge -> Success, with blocks and limits.


def _receipt(
    service: ExperimentService,
    experiment_id: str,
    metrics: dict[str, object] | None = None,
    **fields: object,
) -> str:
    """Return a result for the current evaluation request, including native extra metrics."""
    spec = service.get(experiment_id).evaluation
    assert spec is not None
    payload: dict[str, object] = {
        "status": "complete",
        "request_id": spec.request_id,
        "schema_version": 1,
        "metrics": {**_METRICS, "total_cost": 1234.5, "fill_rate": 0.987} if metrics is None else metrics,
        "result_path": (spec.run_dir_path / "policy-bundle/eval" / spec.request_id / "evaluation.json").as_posix(),
        **fields,
    }
    return json.dumps(payload)


async def _end(
    service: ExperimentService, job: SubagentJob, status: SubagentJobStatus, response: str | None = None,
) -> None:
    """End a fake job and deliver its terminal event to the experiment service."""
    job.status = status
    if response is not None:
        job.response = response
    event_type = JobCancelled if status is SubagentJobStatus.CANCELLED else JobEnd
    await service.handle_events(event_type(job_event_payload(job)))


def _roles(subagents: _FakeSubagents) -> list[str]:
    """Return dispatched experiment roles in order."""
    return [str(job.launch_metadata[EXPERIMENT_JOB_ROLE_METADATA_KEY]) for job in subagents.jobs.values()]


async def _developing(
    tmp_path: Path,
    *,
    subagents: _FakeSubagents | None = None,
    event_bus: EventBus | None = None,
    registry: Registry[Experiment] | None = None,
    report: str = "# Report\n\nThe policy is ready.\n",
) -> tuple[ExperimentService, _FakeSubagents, Experiment, SubagentJob]:
    """Start development of an experiment whose completed runs advance automatically."""
    subagents = subagents or _FakeSubagents()
    service = _service(tmp_path, event_bus, subagents, registry=registry, progression=True)
    experiment = service.create(name="Automatic", slug="automatic")
    assert experiment.report_md_path is not None
    service.artifact_path(experiment.report_md_path).write_text(report, encoding="utf-8")
    _evaluation_inputs(tmp_path)
    developer = await service.dispatch(experiment.id, "developer", message="Develop the policy.")
    return service, subagents, experiment, developer


async def _reviewing(
    tmp_path: Path, **options: object,
) -> tuple[ExperimentService, _FakeSubagents, Experiment, SubagentJob]:
    """Advance through development and a valid evaluation to the first judge review."""
    service, subagents, experiment, developer = await _developing(tmp_path, **options)  # type: ignore[arg-type]
    await _end(service, developer, SubagentJobStatus.DONE, "The policy bundle is ready.")
    await _end(service, _latest(subagents, "evaluator"), SubagentJobStatus.DONE, _receipt(service, experiment.id))
    return service, subagents, experiment, _latest(subagents, "judge")


def test_completed_development_starts_official_evaluation(tmp_path: Path) -> None:
    """A developer's successful turn dispatches the evaluator without a manual stage change."""

    async def run_test() -> None:
        service, subagents, experiment, developer = await _developing(tmp_path)

        await _end(service, developer, SubagentJobStatus.DONE, "The policy bundle is ready.")

        evaluation = _latest(subagents, "evaluator")
        current = service.get(experiment.id)
        assert current.status is ExperimentStatus.EVALUATE
        assert current.current_run_id == evaluation.run_id
        assert current.evaluation is not None
        assert current.evaluation.request_id == evaluation.launch_metadata["evaluation_request_id"]
        assert developer.launch_metadata[EXPERIMENT_GENERATION_METADATA_KEY] == 0
        assert evaluation.launch_metadata[EXPERIMENT_GENERATION_METADATA_KEY] == 0
        assert [message.author for message in service.get_messages(experiment.id)] == ["user", "developer"]

    asyncio.run(run_test())


@pytest.mark.parametrize("status", [SubagentJobStatus.FAIL, SubagentJobStatus.CANCELLED])
def test_failed_or_user_stopped_development_blocks_for_retry(tmp_path: Path, status: SubagentJobStatus) -> None:
    """Development that does not complete waits for a retry instead of evaluating."""

    async def run_test() -> None:
        bus = EventBus()
        service, subagents, experiment, developer = await _developing(tmp_path, event_bus=bus)
        blocked_event = bus.wait_for(ExperimentBlocked)

        await _end(service, developer, status, "Out of memory while training.")

        current = service.get(experiment.id)
        assert current.status is ExperimentStatus.DEVELOP
        assert current.block is not None
        assert (current.block.stage, current.block.retry_role) == (ExperimentStatus.DEVELOP, "developer")
        assert "Out of memory while training." in current.block.reason
        assert (await blocked_event).payload["id"] == experiment.id
        assert _roles(subagents) == ["developer"]
        assert service.scan() == []

        retried = await service.retry(experiment.id)

        assert retried.experiment_role == "developer"
        assert retried.parent_run_id is None
        current = service.get(experiment.id)
        assert current.block is None
        assert current.current_run_id == retried.run_id
        with pytest.raises(ExperimentActionRejectedError, match="not blocked"):
            await service.retry(experiment.id)
        await wait_for_callbacks(bus)

    asyncio.run(run_test())


@pytest.mark.parametrize("role", ["developer", "evaluator", "judge"])
def test_interrupted_runs_block_their_stage_for_retry(tmp_path: Path, role: str) -> None:
    """Interrupted work blocks its stage; a developer retry continues the interrupted run."""

    async def run_test() -> None:
        if role == "judge":
            service, subagents, experiment, job = await _reviewing(tmp_path)
        else:
            service, subagents, experiment, job = await _developing(tmp_path)
            if role == "evaluator":
                await _end(service, job, SubagentJobStatus.DONE, "Ready.")
                job = _latest(subagents, "evaluator")
        stage = {
            "developer": ExperimentStatus.DEVELOP,
            "evaluator": ExperimentStatus.EVALUATE,
            "judge": ExperimentStatus.JUDGE,
        }[role]

        await _end(service, job, SubagentJobStatus.INTERRUPTED, "Arena restarted before the run finished.")

        current = service.get(experiment.id)
        assert current.status is stage
        assert current.block is not None
        assert (current.block.stage, current.block.retry_role) == (stage, role)
        assert "interrupted" in current.block.reason

        retried = await service.retry(experiment.id)

        assert retried.experiment_role == role
        assert retried.run_id != job.run_id
        assert retried.parent_run_id == (job.run_id if role == "developer" else None)
        current = service.get(experiment.id)
        assert current.block is None
        assert current.current_run_id == retried.run_id
        assert current.status is stage

    asyncio.run(run_test())


def test_evaluation_that_cannot_start_blocks_evaluate(tmp_path: Path) -> None:
    """A dispatch error after development blocks Evaluate with an evaluator retry."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        subagents.failing_subagents.add("evaluator")
        service, _, experiment, developer = await _developing(tmp_path, subagents=subagents)

        await _end(service, developer, SubagentJobStatus.DONE, "Ready.")

        current = service.get(experiment.id)
        assert current.status is ExperimentStatus.EVALUATE
        assert current.block is not None
        assert (current.block.stage, current.block.retry_role) == (ExperimentStatus.EVALUATE, "evaluator")
        assert "evaluator backend unavailable" in current.block.reason
        subagents.failing_subagents.clear()

        evaluation = await service.retry(experiment.id)

        current = service.get(experiment.id)
        assert evaluation.experiment_role == "evaluator"
        assert current.evaluation is not None
        assert current.evaluation.request_id == evaluation.launch_metadata["evaluation_request_id"]
        assert current.block is None

    asyncio.run(run_test())


def test_valid_evaluation_records_provisional_metrics_and_starts_review(tmp_path: Path) -> None:
    """A valid result stays provisional while a judge reviews it with absolute evidence paths."""

    async def run_test() -> None:
        service, subagents, experiment, judge = await _reviewing(tmp_path)

        evaluation = _latest(subagents, "evaluator")
        current = service.get(experiment.id)
        spec = current.evaluation
        assert spec is not None
        result_path = spec.run_dir_path / "policy-bundle/eval" / spec.request_id / "evaluation.json"
        assert current.status is ExperimentStatus.JUDGE
        # Native extras in the result are not catalog metrics.
        assert current.provisional_metrics == _METRICS
        assert current.metrics == {}
        assert current.current_run_id == judge.run_id
        assert subagents.dispatches[-1]["subagent_name"] == "judge"
        assert subagents.dispatches[-1]["thread_id"] is None
        assert judge.experiment_role == "judge"
        assert judge.launch_metadata["evaluation_request_id"] == spec.request_id
        assert judge.launch_metadata[EVALUATION_RUN_ID_METADATA_KEY] == evaluation.run_id
        assert judge.launch_metadata[EVALUATION_RESULT_PATH_METADATA_KEY] == result_path.as_posix()
        assert judge.launch_metadata["evaluation_log_path"] == spec.log_path.as_posix()
        assert judge.launch_metadata["report_path"] == experiment.report_md_path.as_posix()
        assert judge.launch_metadata[EXPERIMENT_GENERATION_METADATA_KEY] == 0
        root = tmp_path.resolve()
        assert f"Report: {root / experiment.report_md_path}" in judge.prompt
        assert f"Evaluation result: {root / result_path}" in judge.prompt
        assert f"Project evaluation sources and protocol: {root / 'evaluation'}" in judge.prompt
        assert "3 send-backs to development remain" in judge.prompt
        assert [message.author for message in judge.messages] == ["user", "developer", "evaluator"]

    asyncio.run(run_test())


@pytest.mark.parametrize(
    ("status", "result", "expected"),
    [
        (SubagentJobStatus.FAIL, "Traceback: protocol file missing", "Traceback: protocol file missing"),
        (SubagentJobStatus.DONE, "Unexpected stdout", "not a complete evaluation receipt"),
        (SubagentJobStatus.DONE, {"status": "failed"}, "not a complete evaluation receipt"),
        (SubagentJobStatus.DONE, {"request_id": "older-request"}, "another request"),
        (SubagentJobStatus.DONE, {"metrics": {"mean_total_cost": 1.0}}, "missing configured metrics"),
        (SubagentJobStatus.DONE, {"metrics": {**_METRICS, "mean_fill_rate_percentage": 101.0}}, "must be <= 100"),
        (SubagentJobStatus.DONE, {"metrics": {**_METRICS, "mean_total_cost": -1.0}}, "must be >= 0"),
    ],
)
def test_failed_or_invalid_evaluation_returns_to_development(
    tmp_path: Path, status: SubagentJobStatus, result: str | dict[str, object], expected: str,
) -> None:
    """Evaluation problems resume the developer with Arena's explanation."""

    async def run_test() -> None:
        service, subagents, experiment, developer = await _developing(tmp_path)
        await _end(service, developer, SubagentJobStatus.DONE, "Ready.")
        evaluation = _latest(subagents, "evaluator")
        response = result if isinstance(result, str) else _receipt(service, experiment.id, **result)

        await _end(service, evaluation, status, response)

        resumed = _latest(subagents, "developer")
        current = service.get(experiment.id)
        feedback = current.messages[-1]
        assert resumed.run_id != developer.run_id
        assert current.status is ExperimentStatus.DEVELOP
        assert current.current_run_id == resumed.run_id
        assert current.evaluation_send_backs == 1
        assert current.evaluation is None
        assert (current.metrics, current.provisional_metrics) == ({}, {})
        assert feedback.author == ARENA_MESSAGE_AUTHOR
        assert "send-back 1 of 3" in feedback.content
        assert expected in feedback.content
        assert resumed.messages[-1] == feedback
        assert "judge" not in _roles(subagents)

    asyncio.run(run_test())


@pytest.mark.parametrize("report", ["# Developer report\n\nTried three fixes.\n", ""])
def test_evaluation_send_back_limit_fails_with_recorded_reason(tmp_path: Path, report: str) -> None:
    """Failed evaluations return to development three times, then the experiment fails."""

    async def run_test() -> None:
        service, subagents, experiment, _ = await _developing(tmp_path, report=report)

        for attempt in range(EVALUATION_SEND_BACK_LIMIT + 1):
            await _end(service, _latest(subagents, "developer"), SubagentJobStatus.DONE, f"Attempt {attempt}.")
            await _end(service, _latest(subagents, "evaluator"), SubagentJobStatus.FAIL, f"Crash {attempt}.")

        current = service.get(experiment.id)
        assert current.status is ExperimentStatus.FAIL
        assert current.evaluation_send_backs == EVALUATION_SEND_BACK_LIMIT
        assert current.current_run_id is None
        assert _roles(subagents).count("developer") == EVALUATION_SEND_BACK_LIMIT + 1
        assert current.messages[-1].author == ARENA_MESSAGE_AUTHOR
        assert "after 3 send-backs" in current.messages[-1].content
        assert "Crash 3." in current.messages[-1].content
        assert experiment.report_md_path is not None
        saved_report = service.artifact_path(experiment.report_md_path).read_text(encoding="utf-8")
        if report:
            assert saved_report == report
        else:
            assert saved_report.startswith("# Experiment failed")
            assert "Crash 3." in saved_report

    asyncio.run(run_test())


def test_development_that_cannot_resume_after_evaluation_blocks_develop(tmp_path: Path) -> None:
    """A failed send-back dispatch waits for a developer retry without counting the send-back."""

    async def run_test() -> None:
        service, subagents, experiment, developer = await _developing(tmp_path)
        await _end(service, developer, SubagentJobStatus.DONE, "Ready.")
        subagents.failing_subagents.add("developer")

        await _end(service, _latest(subagents, "evaluator"), SubagentJobStatus.FAIL, "Crash.")

        current = service.get(experiment.id)
        assert current.status is ExperimentStatus.DEVELOP
        assert current.block is not None
        assert current.block.retry_role == "developer"
        assert "developer backend unavailable" in current.block.reason
        assert current.evaluation_send_backs == 0
        subagents.failing_subagents.clear()

        resumed = await service.retry(experiment.id)

        assert resumed.experiment_role == "developer"
        assert "send-back 1 of 3" in resumed.messages[-1].content
        assert service.get(experiment.id).block is None

    asyncio.run(run_test())


@pytest.mark.parametrize("reason", ["unavailable", "unconfigured"])
def test_review_that_cannot_start_keeps_provisional_metrics_and_blocks_judge(tmp_path: Path, reason: str) -> None:
    """A valid result is retained when its review cannot start, and a retry starts it."""

    class NoJudge(_FakeSubagents):
        """Report the judge as missing like SubagentService does for unknown names."""

        async def dispatch(self, subagent_name: str, *args: object, **kwargs: object) -> SubagentJob:
            if subagent_name == "judge" and not self.failing_subagents:
                raise KeyError("unknown subagent: judge")
            return await super().dispatch(subagent_name, *args, **kwargs)  # type: ignore[arg-type]

    async def run_test() -> None:
        subagents = NoJudge() if reason == "unconfigured" else _FakeSubagents()
        subagents.failing_subagents.add("judge")
        if reason == "unconfigured":
            subagents.failing_subagents.clear()
        service, _, experiment, developer = await _developing(tmp_path, subagents=subagents)
        await _end(service, developer, SubagentJobStatus.DONE, "Ready.")

        await _end(service, _latest(subagents, "evaluator"), SubagentJobStatus.DONE, _receipt(service, experiment.id))

        current = service.get(experiment.id)
        assert current.status is ExperimentStatus.JUDGE
        assert current.provisional_metrics == _METRICS
        assert current.block is not None
        assert current.block.retry_role == "judge"
        expected = "No judge subagent is configured" if reason == "unconfigured" else "judge backend unavailable"
        assert expected in current.block.reason
        if reason == "unconfigured":
            subagents.failing_subagents.add("unused")
        else:
            subagents.failing_subagents.clear()

        judge = await service.retry(experiment.id)

        assert judge.experiment_role == "judge"
        assert service.get(experiment.id).current_run_id == judge.run_id
        assert service.get(experiment.id).block is None

    asyncio.run(run_test())


@pytest.mark.parametrize("action", ["block", "finish"])
def test_judge_end_after_an_applied_action_changes_nothing(tmp_path: Path, action: str) -> None:
    """A judge that acted ends without a rerun or a block, and its reply is recorded."""

    async def run_test() -> None:
        registry = _experiment_registry(tmp_path / "experiments")
        service, subagents, experiment, judge = await _reviewing(tmp_path, registry=registry)
        if action == "block":
            await service.block(experiment.id, "The cluster credentials expired.", actor_run_id=judge.run_id)
            # Even an unblocked record does not rerun a review that already acted.
            stored = registry.get(experiment.id)
            assert stored is not None
            stored.block = None
            registry.save(stored)
        else:
            await service.finish(experiment.id, actor_run_id=judge.run_id)
        before = service.get(experiment.id)

        await _end(service, judge, SubagentJobStatus.DONE, "Decision applied.")

        assert _roles(subagents).count("judge") == 1
        current = service.get(experiment.id)
        assert current.model_dump(exclude={"messages", "updated_at"}) == before.model_dump(
            exclude={"messages", "updated_at"},
        )
        assert current.messages[-1].author == "judge"
        assert current.messages[-1].content == "Decision applied."

    asyncio.run(run_test())


def test_judge_without_an_action_reruns_once_then_blocks(tmp_path: Path) -> None:
    """One automatic rerun follows a review without a lifecycle call; a second one waits for a person."""

    async def run_test() -> None:
        service, subagents, experiment, first = await _reviewing(tmp_path)

        await _end(service, first, SubagentJobStatus.DONE, "It looks fine.")

        second = _latest(subagents, "judge")
        current = service.get(experiment.id)
        assert second.run_id != first.run_id
        assert current.judge_reruns == 1
        assert current.current_run_id == second.run_id
        assert current.block is None
        assert current.provisional_metrics == _METRICS

        await _end(service, second, SubagentJobStatus.DONE, "Still fine.")

        current = service.get(experiment.id)
        assert _roles(subagents).count("judge") == 2
        assert current.block is not None
        assert (current.block.stage, current.block.retry_role) == (ExperimentStatus.JUDGE, "judge")
        assert "without calling a lifecycle tool" in current.block.reason

        third = await service.retry(experiment.id)

        current = service.get(experiment.id)
        assert third.experiment_role == "judge"
        assert third.run_id not in {first.run_id, second.run_id}
        assert current.current_run_id == third.run_id
        assert current.block is None
        finished = await service.finish(experiment.id, actor_run_id=third.run_id)
        assert finished.status is ExperimentStatus.SUCCESS

    asyncio.run(run_test())


@pytest.mark.parametrize(
    "status", [SubagentJobStatus.FAIL, SubagentJobStatus.INTERRUPTED, SubagentJobStatus.CANCELLED],
)
def test_judge_failure_blocks_the_review(tmp_path: Path, status: SubagentJobStatus) -> None:
    """Crashed, interrupted, or user-stopped reviews block Judge without an automatic rerun."""

    async def run_test() -> None:
        service, subagents, experiment, judge = await _reviewing(tmp_path)

        await _end(service, judge, status, "The adapter crashed.")

        current = service.get(experiment.id)
        assert current.status is ExperimentStatus.JUDGE
        assert current.block is not None
        assert (current.block.stage, current.block.retry_role) == (ExperimentStatus.JUDGE, "judge")
        assert "The adapter crashed." in current.block.reason
        assert current.judge_reruns == 0
        assert _roles(subagents).count("judge") == 1

        developer = await service.dispatch(experiment.id, "developer", message="Rework the policy.")

        current = service.get(experiment.id)
        assert current.block is None
        assert current.current_run_id == developer.run_id
        assert current.provisional_metrics == {}

    asyncio.run(run_test())


def test_judge_finish_promotes_provisional_metrics_in_the_same_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The current judge finishes once, its action is saved with Success, and its run keeps going."""

    async def run_test() -> None:
        registry = _experiment_registry(tmp_path / "experiments")
        service, subagents, experiment, judge = await _reviewing(tmp_path, registry=registry)
        saved: list[Experiment] = []
        save = registry.save

        def recording_save(record: Experiment) -> None:
            saved.append(record.model_copy(deep=True))
            save(record)

        monkeypatch.setattr(registry, "save", recording_save)

        finished = await service.finish(experiment.id, actor_run_id=judge.run_id)

        assert finished.status is ExperimentStatus.SUCCESS
        assert finished.metrics == _METRICS
        assert finished.provisional_metrics == {}
        assert finished.current_run_id is None
        assert finished.judge_action is not None
        assert (finished.judge_action.run_id, finished.judge_action.tool) == (judge.run_id, "finish_experiment")
        success_writes = [record for record in saved if record.status is ExperimentStatus.SUCCESS]
        assert success_writes[0].judge_action == finished.judge_action
        assert judge.status is SubagentJobStatus.PENDING
        assert subagents.stopped_threads == []
        with pytest.raises(ExperimentActionRejectedError, match="already applied finish_experiment"):
            await service.finish(experiment.id, actor_run_id=judge.run_id)
        with pytest.raises(ExperimentActionRejectedError, match="already applied finish_experiment"):
            await service.cancel(experiment.id, reason="Changed my mind.", actor_run_id=judge.run_id)
        assert service.get(experiment.id) == finished

    asyncio.run(run_test())


def test_only_the_current_running_review_can_act(tmp_path: Path) -> None:
    """Stale, ended, unknown, and blocked judge runs cannot apply lifecycle actions."""

    async def run_test() -> None:
        service, subagents, experiment, first = await _reviewing(tmp_path)
        await _end(service, first, SubagentJobStatus.DONE, "No decision.")
        second = _latest(subagents, "judge")
        before = service.get(experiment.id)

        for actor in (first.run_id, "subagent-run-unknown"):
            with pytest.raises(ExperimentActionRejectedError, match="not the current review"):
                await service.finish(experiment.id, actor_run_id=actor)
            with pytest.raises(ExperimentActionRejectedError, match="not the current review"):
                await service.cancel(experiment.id, reason="Stale.", actor_run_id=actor)
            with pytest.raises(ExperimentActionRejectedError, match="not the current review"):
                await service.block(experiment.id, "Stale.", actor_run_id=actor)
            with pytest.raises(ExperimentActionRejectedError, match="not the current review"):
                await service.dispatch(experiment.id, "developer", message="Stale.", actor_run_id=actor)
        assert service.get(experiment.id) == before
        assert first.status is SubagentJobStatus.DONE

        await service.block(experiment.id, "Waiting for the cluster owner.")
        with pytest.raises(ExperimentActionRejectedError, match="is blocked"):
            await service.finish(experiment.id, actor_run_id=second.run_id)

        third = await service.retry(experiment.id)
        third.status = SubagentJobStatus.DONE
        with pytest.raises(ExperimentActionRejectedError, match="has already ended"):
            await service.finish(experiment.id, actor_run_id=third.run_id)
        assert service.get(experiment.id).status is ExperimentStatus.JUDGE

    asyncio.run(run_test())


def test_judge_send_back_resumes_development_and_counts(tmp_path: Path) -> None:
    """A judge send-back resumes the developer, records the action, and leaves the judge running."""

    async def run_test() -> None:
        service, subagents, experiment, judge = await _reviewing(tmp_path)
        previous = _latest(subagents, "developer")
        feedback = "Remove the lookup of the protocol's seeds in policy.py."

        developer = await service.dispatch(experiment.id, "developer", message=feedback, actor_run_id=judge.run_id)

        current = service.get(experiment.id)
        assert developer.experiment_role == "developer"
        assert developer.run_id != previous.run_id
        assert current.status is ExperimentStatus.DEVELOP
        assert current.current_run_id == developer.run_id
        assert current.review_send_backs == 1
        assert current.judge_action == JudgeAction(
            run_id=judge.run_id, tool="dispatch_experiment", applied_at=current.judge_action.applied_at,
            outcome="sent_back",
        )
        assert (current.metrics, current.provisional_metrics, current.evaluation) == ({}, {}, None)
        assert (current.messages[-1].author, current.messages[-1].content) == ("judge", feedback)
        assert developer.messages[-1].content == feedback
        assert judge.status is SubagentJobStatus.PENDING
        assert subagents.stopped_threads == []
        with pytest.raises(ExperimentActionRejectedError, match="already applied dispatch_experiment"):
            await service.dispatch(experiment.id, "developer", message="Again.", actor_run_id=judge.run_id)

        # The judge is still finishing its reply; it holds up neither the next evaluation nor review.
        await _end(service, developer, SubagentJobStatus.DONE, "Removed the seed lookup.")
        evaluation = _latest(subagents, "evaluator")
        assert service.get(experiment.id).current_run_id == evaluation.run_id
        await _end(service, evaluation, SubagentJobStatus.DONE, _receipt(service, experiment.id))
        second = _latest(subagents, "judge")
        assert second.run_id != judge.run_id
        assert judge.status is SubagentJobStatus.PENDING
        assert "2 send-backs to development remain" in second.prompt

        finished = await service.finish(experiment.id, actor_run_id=second.run_id)

        assert finished.status is ExperimentStatus.SUCCESS
        assert finished.review_send_backs == 1
        await _end(service, judge, SubagentJobStatus.DONE, "Sent back to development.")
        current = service.get(experiment.id)
        assert current.status is ExperimentStatus.SUCCESS
        assert any(
            (message.author, message.content) == ("judge", "Sent back to development.")
            for message in current.messages
        )

    asyncio.run(run_test())


def test_review_send_back_limit_fails_and_keeps_the_report(tmp_path: Path) -> None:
    """After three review send-backs, the next one fails the experiment with the judge's reason."""

    async def run_test() -> None:
        report = "# Developer report\n\nThe policy uses a base-stock rule.\n"
        service, subagents, experiment, judge = await _reviewing(tmp_path, report=report)

        for count in range(1, REVIEW_SEND_BACK_LIMIT + 1):
            assert f"{REVIEW_SEND_BACK_LIMIT - count + 1} send-back" in judge.prompt
            developer = await service.dispatch(
                experiment.id, "developer", message=f"Fix issue {count}.", actor_run_id=judge.run_id,
            )
            assert service.get(experiment.id).review_send_backs == count
            await _end(service, judge, SubagentJobStatus.DONE, f"Sent back {count}.")
            await _end(service, developer, SubagentJobStatus.DONE, f"Fixed issue {count}.")
            await _end(
                service, _latest(subagents, "evaluator"), SubagentJobStatus.DONE, _receipt(service, experiment.id),
            )
            judge = _latest(subagents, "judge")
        assert "No send-backs remain" in judge.prompt
        developers = _roles(subagents).count("developer")

        returned = await service.dispatch(
            experiment.id, "developer", message="The policy still reads hidden seeds.", actor_run_id=judge.run_id,
        )

        current = service.get(experiment.id)
        assert returned == judge
        assert _roles(subagents).count("developer") == developers
        assert current.status is ExperimentStatus.FAIL
        assert current.review_send_backs == REVIEW_SEND_BACK_LIMIT
        assert current.judge_action is not None
        assert (current.judge_action.run_id, current.judge_action.tool) == (judge.run_id, "dispatch_experiment")
        assert current.judge_action.outcome == "failed"
        assert (current.metrics, current.provisional_metrics) == ({}, _METRICS)
        assert [message.author for message in current.messages[-2:]] == ["judge", ARENA_MESSAGE_AUTHOR]
        assert "The policy still reads hidden seeds." in current.messages[-1].content
        assert experiment.report_md_path is not None
        assert service.artifact_path(experiment.report_md_path).read_text(encoding="utf-8") == report
        assert judge.status is SubagentJobStatus.PENDING

    asyncio.run(run_test())


@pytest.mark.parametrize("report", ["# Developer report\n\nResults are in the receipt.\n", ""])
def test_judge_cancel_keeps_the_report_and_records_its_reason(tmp_path: Path, report: str) -> None:
    """A judge cancellation fails the experiment without replacing the developer's report."""

    async def run_test() -> None:
        service, subagents, experiment, judge = await _reviewing(tmp_path, report=report)
        reason = "The policy reads the official protocol's seeds."

        cancelled = await service.cancel(experiment.id, reason=reason, actor_run_id=judge.run_id)

        assert cancelled.status is ExperimentStatus.FAIL
        assert cancelled.judge_action is not None
        assert (cancelled.judge_action.run_id, cancelled.judge_action.tool) == (judge.run_id, "cancel_experiment")
        assert (cancelled.metrics, cancelled.provisional_metrics) == ({}, _METRICS)
        assert (cancelled.messages[-1].author, cancelled.messages[-1].content) == (
            "judge", f"Experiment cancelled: {reason}",
        )
        assert judge.status is SubagentJobStatus.PENDING
        assert subagents.stopped_threads == []
        assert experiment.report_md_path is not None
        saved_report = service.artifact_path(experiment.report_md_path).read_text(encoding="utf-8")
        if report:
            assert saved_report == report
        else:
            assert saved_report.startswith("# Experiment cancelled\n\nThe judge cancelled")
            assert f"Reason: {reason}" in saved_report

    asyncio.run(run_test())


def test_judge_block_waits_for_a_fresh_review(tmp_path: Path) -> None:
    """A judge block keeps the review stage, and a retry starts a review with a fresh allowance."""

    async def run_test() -> None:
        service, _, experiment, judge = await _reviewing(tmp_path)
        reason = "  The receipt references a missing artifact.  "

        blocked = await service.block(experiment.id, reason, actor_run_id=judge.run_id)

        assert blocked.status is ExperimentStatus.JUDGE
        assert blocked.block is not None
        assert blocked.block.reason == "The receipt references a missing artifact."
        assert (blocked.block.stage, blocked.block.retry_role) == (ExperimentStatus.JUDGE, "judge")
        assert blocked.judge_action is not None
        assert (blocked.judge_action.run_id, blocked.judge_action.tool) == (judge.run_id, "block_experiment")
        assert blocked.provisional_metrics == _METRICS
        with pytest.raises(ExperimentActionRejectedError, match="must not be blank"):
            await service.block(experiment.id, " ")

        review = await service.retry(experiment.id)

        assert judge.status is SubagentJobStatus.CANCELLED
        assert judge.superseded
        finished = await service.finish(experiment.id, actor_run_id=review.run_id)
        assert finished.status is ExperimentStatus.SUCCESS
        assert finished.metrics == _METRICS

    asyncio.run(run_test())


@pytest.mark.parametrize("action", ["develop", "evaluate", "delete", "cancel", "pause", "restart", "finish"])
def test_manual_actions_stop_a_running_review_as_superseded(tmp_path: Path, action: str) -> None:
    """Manual lifecycle actions replace a running review, whose end is then ignored."""

    async def run_test() -> None:
        service, subagents, experiment, judge = await _reviewing(tmp_path)

        if action == "develop":
            await service.dispatch(experiment.id, "developer", message="Try another approach.")
        elif action == "evaluate":
            await service.dispatch(experiment.id, "evaluator")
        elif action == "delete":
            await service.delete(experiment.id)
        elif action == "cancel":
            await service.cancel(experiment.id, reason="Out of budget.")
        elif action == "pause":
            await service.pause(experiment.id)
        elif action == "restart":
            await service.restart(experiment.id)
        else:
            await service.finish(experiment.id)

        assert judge.status is SubagentJobStatus.CANCELLED
        assert judge.superseded
        assert subagents.superseded_threads == [("judge", judge.thread_id)]
        dispatches = len(subagents.dispatches)
        await _end(service, judge, SubagentJobStatus.CANCELLED)
        assert len(subagents.dispatches) == dispatches
        if action == "delete":
            with pytest.raises(ExperimentNotFoundError):
                service.get(experiment.id)
            return
        current = service.get(experiment.id)
        expected_status = {
            "develop": ExperimentStatus.DEVELOP,
            "evaluate": ExperimentStatus.EVALUATE,
            "cancel": ExperimentStatus.FAIL,
            "pause": ExperimentStatus.DRAFT,
            "restart": ExperimentStatus.DRAFT,
            "finish": ExperimentStatus.SUCCESS,
        }[action]
        assert current.status is expected_status
        assert current.block is None
        assert all(message.run_id != judge.run_id for message in service.get_messages(experiment.id))
        if action in {"develop", "evaluate", "restart"}:
            assert current.provisional_metrics == {}
        if action == "finish":
            assert current.metrics == _METRICS
            assert current.judge_action is None
        if action == "cancel":
            assert current.messages[-1].author == "user"
            assert experiment.report_md_path is not None
            assert "Reason: Out of budget." in service.artifact_path(experiment.report_md_path).read_text()
        if action == "pause":
            assert current.current_run_id is None
            assert current.provisional_metrics == _METRICS

    asyncio.run(run_test())


def test_manager_finish_overrides_a_blocked_review(tmp_path: Path) -> None:
    """The manager may promote a valid evaluation without a judge decision."""

    async def run_test() -> None:
        service, _, experiment, judge = await _reviewing(tmp_path)
        await _end(service, judge, SubagentJobStatus.FAIL, "The adapter crashed.")
        assert service.get(experiment.id).block is not None

        finished = await service.finish(experiment.id)

        assert finished.status is ExperimentStatus.SUCCESS
        assert finished.metrics == _METRICS
        assert finished.block is None
        assert finished.judge_action is None
        assert await service.finish(experiment.id) == finished

    asyncio.run(run_test())


def test_manager_block_suppresses_progression_until_retry(tmp_path: Path) -> None:
    """A manager block holds the stage, even when its current run completes."""

    async def run_test() -> None:
        service, subagents, experiment, developer = await _developing(tmp_path)

        blocked = await service.block(experiment.id, "Waiting for cluster credentials.")

        assert blocked.status is ExperimentStatus.DEVELOP
        assert blocked.block is not None
        assert (blocked.block.stage, blocked.block.retry_role) == (ExperimentStatus.DEVELOP, "developer")
        assert blocked.judge_action is None
        await _end(service, developer, SubagentJobStatus.DONE, "Ready.")
        assert _roles(subagents) == ["developer"]
        assert service.get(experiment.id).block == blocked.block

        resumed = await service.retry(experiment.id)

        assert resumed.experiment_role == "developer"
        assert service.get(experiment.id).block is None
        await service.pause(experiment.id)
        with pytest.raises(ExperimentActionRejectedError, match="Only experiments in Develop"):
            await service.block(experiment.id, "Draft experiments have no stage to block.")

    asyncio.run(run_test())


def test_restart_starts_a_new_generation_and_ignores_older_runs(tmp_path: Path) -> None:
    """Restart resets progression state, and completions from older generations are ignored."""

    async def run_test() -> None:
        registry = _experiment_registry(tmp_path / "experiments")
        service, subagents, experiment, first = await _reviewing(tmp_path, registry=registry)
        await _end(service, first, SubagentJobStatus.DONE, "No decision.")
        second = _latest(subagents, "judge")
        await service.block(experiment.id, "A person must look at this.", actor_run_id=second.run_id)

        restarted = await service.restart(experiment.id)

        assert restarted.generation == 1
        assert (restarted.evaluation_send_backs, restarted.review_send_backs, restarted.judge_reruns) == (0, 0, 0)
        assert (restarted.block, restarted.judge_action, restarted.current_run_id) == (None, None, None)
        assert (restarted.metrics, restarted.provisional_metrics, restarted.evaluation) == ({}, {}, None)
        assert second.superseded
        developer = await service.dispatch(experiment.id, "developer", message="Start over.")
        assert developer.launch_metadata[EXPERIMENT_GENERATION_METADATA_KEY] == 1

        stale = SubagentJob(
            subagent="developer",
            thread_id="developer-thread",
            status=SubagentJobStatus.DONE,
            response="An old result.",
            launch_metadata={
                EXPERIMENT_ID_METADATA_KEY: experiment.id,
                EXPERIMENT_JOB_ROLE_METADATA_KEY: "developer",
                EXPERIMENT_GENERATION_METADATA_KEY: 0,
            },
        )
        subagents.jobs[stale.run_id] = stale
        stored = registry.get(experiment.id)
        assert stored is not None
        stored.current_run_id = stale.run_id
        registry.save(stored)
        await service.handle_events(JobEnd(job_event_payload(stale)))

        assert service.get(experiment.id).status is ExperimentStatus.DEVELOP
        assert "evaluator" not in _roles(subagents)[3:]

    asyncio.run(run_test())


def test_superseded_and_replaced_runs_never_block(tmp_path: Path) -> None:
    """Runs Arena stopped, or that a newer run replaced, are ignored by progression."""

    async def run_test() -> None:
        service, subagents, experiment, developer = await _developing(tmp_path)
        developer.superseded = True

        await _end(service, developer, SubagentJobStatus.CANCELLED, "cancelled by stop_subagent")

        assert service.get(experiment.id).block is None
        assert all(message.run_id != developer.run_id for message in service.get_messages(experiment.id))

        replacement = await service.dispatch(experiment.id, "developer", message="Keep going.")
        older = SubagentJob(
            subagent="developer",
            thread_id="developer-thread",
            status=SubagentJobStatus.FAIL,
            response="An older failure.",
            launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment.id, EXPERIMENT_JOB_ROLE_METADATA_KEY: "developer"},
        )
        subagents.jobs[older.run_id] = older
        await service.handle_events(JobEnd(job_event_payload(older)))

        current = service.get(experiment.id)
        assert current.block is None
        assert current.current_run_id == replacement.run_id

    asyncio.run(run_test())


def test_duplicate_completion_events_advance_once(tmp_path: Path) -> None:
    """Replayed and concurrent completion events dispatch the next stage once."""

    async def run_test() -> None:
        bus = EventBus()
        service, subagents, experiment, developer = await _developing(tmp_path, event_bus=bus)
        developer.status = SubagentJobStatus.DONE
        developer.response = "Ready."
        try:
            for _ in range(3):
                JobEnd(job_event_payload(developer)).publish(bus)
            await wait_for_callbacks(bus)

            assert _roles(subagents) == ["developer", "evaluator"]
            assert [message.author for message in service.get_messages(experiment.id)] == ["user", "developer"]
        finally:
            await service.close()

    asyncio.run(run_test())


def test_progression_gate_and_startup_scan(tmp_path: Path) -> None:
    """Completions only advance after progression starts; a scan schedules runs that ended earlier."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        service = _service(tmp_path, subagents=subagents)
        experiment = service.create(name="Restarted", slug="restarted")
        _evaluation_inputs(tmp_path)
        developer = await service.dispatch(experiment.id, "developer", message="Develop the policy.")

        await _end(service, developer, SubagentJobStatus.DONE, "Ready.")

        assert _roles(subagents) == ["developer"]
        assert [message.author for message in service.get_messages(experiment.id)] == ["user", "developer"]
        assert service.scan() == []

        restarted = _service(tmp_path, subagents=subagents)
        restarted.start_progression()
        tasks = restarted.scan()
        assert len(tasks) == 1
        await asyncio.gather(*tasks)

        assert _roles(subagents) == ["developer", "evaluator"]
        assert restarted.get(experiment.id).status is ExperimentStatus.EVALUATE
        assert restarted.scan() == []

        await restarted.close()
        assert not restarted.progression_enabled
        evaluation = _latest(subagents, "evaluator")
        await _end(restarted, evaluation, SubagentJobStatus.DONE, _receipt(restarted, experiment.id))
        assert "judge" not in _roles(subagents)

    asyncio.run(run_test())


def test_judge_reviews_cannot_be_continued(tmp_path: Path) -> None:
    """A stopped review is replaced by a new run through retry, not continued."""

    async def run_test() -> None:
        service, _, experiment, judge = await _reviewing(tmp_path)
        judge.status = SubagentJobStatus.INTERRUPTED

        with pytest.raises(ExperimentActionRejectedError, match="Judge reviews cannot be continued"):
            await service.continue_job(experiment.id, judge.run_id, "Continue the review.")

    asyncio.run(run_test())


def test_experiment_records_without_progression_fields_load_with_defaults(tmp_path: Path) -> None:
    """Records saved before automatic progression load with empty progression state."""
    record = {
        "id": "experiment-legacy",
        "name": "Legacy",
        "status": "SUCCESS",
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
        "metrics": {"mean_total_cost": 10.0},
        "messages": [],
    }
    directory = tmp_path / "experiments"
    directory.mkdir()
    (directory / "experiment-legacy.json").write_text(json.dumps(record), encoding="utf-8")

    loaded = _service(tmp_path).get("experiment-legacy")

    assert loaded.metrics == {"mean_total_cost": 10.0}
    assert loaded.provisional_metrics == {}
    assert (loaded.generation, loaded.current_run_id, loaded.block, loaded.judge_action) == (0, None, None, None)
    assert (loaded.evaluation_send_backs, loaded.review_send_backs, loaded.judge_reruns) == (0, 0, 0)
    with pytest.raises(ValidationError, match="Develop, Evaluate, and Judge"):
        ExperimentBlock(stage=ExperimentStatus.DRAFT, reason="No stage.", retry_role="developer")


def test_experiment_statuses_include_judge_between_evaluate_and_success(tmp_path: Path) -> None:
    """The Judge column sits between evaluation and the terminal statuses."""
    statuses = [detail.status for detail in _service(tmp_path).list_statuses()]

    assert statuses == [
        ExperimentStatus.DRAFT,
        ExperimentStatus.DEVELOP,
        ExperimentStatus.EVALUATE,
        ExperimentStatus.JUDGE,
        ExperimentStatus.SUCCESS,
        ExperimentStatus.FAIL,
    ]


def test_empty_metric_catalog_still_requires_a_valid_review(tmp_path: Path) -> None:
    """An empty catalog yields empty provisional metrics that a judge can still promote."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        subagents.set_workspace_root(tmp_path)
        service = ExperimentService(
            registry=_experiment_registry(tmp_path / "experiments"),
            repo_root=tmp_path,
            metric_catalog=MetricCatalog(metrics=[]),
            subagents=subagents,  # type: ignore[arg-type]
        )
        service.start_progression()
        experiment = service.create(name="No metrics", slug="no-metrics")
        assert experiment.report_md_path is not None
        service.artifact_path(experiment.report_md_path).write_text("# Report\n", encoding="utf-8")
        _evaluation_inputs(tmp_path)
        developer = await service.dispatch(experiment.id, "developer", message="Develop.")
        await _end(service, developer, SubagentJobStatus.DONE, "Ready.")
        await _end(service, _latest(subagents, "evaluator"), SubagentJobStatus.DONE, _receipt(service, experiment.id))
        judge = _latest(subagents, "judge")

        finished = await service.finish(experiment.id, actor_run_id=judge.run_id)

        assert finished.status is ExperimentStatus.SUCCESS
        assert finished.metrics == {}

    asyncio.run(run_test())


# Manual actions that replace a running review, and retries that cannot start.


@pytest.mark.parametrize("role", ["developer", "evaluator"])
@pytest.mark.parametrize("error", [RuntimeError("backend unavailable"), asyncio.CancelledError()])
def test_manual_dispatch_that_cannot_start_after_stopping_the_review_blocks_judge(
    tmp_path: Path, role: str, error: BaseException,
) -> None:
    """A stopped review never advances, so a replacement that fails or is cancelled leaves a Judge retry."""

    async def run_test() -> None:
        service, subagents, experiment, judge = await _reviewing(tmp_path)
        subagents.dispatch_errors[role] = error

        with pytest.raises(type(error)):
            if role == "developer":
                await service.dispatch(experiment.id, "developer", message="Try another approach.")
            else:
                await service.dispatch(experiment.id, "evaluator")

        assert judge.status is SubagentJobStatus.CANCELLED and judge.superseded
        current = service.get(experiment.id)
        assert current.status is ExperimentStatus.JUDGE
        assert current.block is not None
        assert (current.block.stage, current.block.retry_role) == (ExperimentStatus.JUDGE, "judge")
        assert "manual action stopped the judge review" in current.block.reason
        assert ("backend unavailable" if isinstance(error, RuntimeError) else "cancelled") in current.block.reason

        del subagents.dispatch_errors[role]
        review = await service.retry(experiment.id)

        assert review.experiment_role == "judge"
        assert service.get(experiment.id).current_run_id == review.run_id

    asyncio.run(run_test())


def test_continuing_a_run_that_is_not_interrupted_leaves_the_review_running(tmp_path: Path) -> None:
    """A continuation that cannot apply is rejected before it stops the review."""

    async def run_test() -> None:
        service, _subagents, experiment, judge = await _reviewing(tmp_path)
        developer = next(job for job in _subagents.jobs.values() if job.experiment_role == "developer")

        with pytest.raises(ExperimentActionRejectedError, match="Only interrupted jobs"):
            await service.continue_job(experiment.id, developer.run_id, "Keep going.")

        assert judge.status is SubagentJobStatus.PENDING and not judge.superseded
        current = service.get(experiment.id)
        assert (current.status, current.block, current.current_run_id) == (ExperimentStatus.JUDGE, None, judge.run_id)

    asyncio.run(run_test())


def test_a_continuation_that_cannot_start_after_stopping_the_review_blocks_judge(tmp_path: Path) -> None:
    """Continuing an interrupted developer run replaces the review; its failure leaves a Judge retry."""

    async def run_test() -> None:
        service, subagents, experiment, judge = await _reviewing(tmp_path)
        developer = next(job for job in subagents.jobs.values() if job.experiment_role == "developer")
        developer.status = SubagentJobStatus.INTERRUPTED
        subagents.dispatch_errors["developer"] = RuntimeError("developer backend unavailable")

        with pytest.raises(RuntimeError, match="developer backend unavailable"):
            await service.continue_job(experiment.id, developer.run_id, "Keep going.")

        assert judge.superseded
        block = service.get(experiment.id).block
        assert block is not None
        assert (block.stage, block.retry_role) == (ExperimentStatus.JUDGE, "judge")
        assert "developer backend unavailable" in block.reason

    asyncio.run(run_test())


def test_a_retry_that_cannot_start_records_its_own_failure(tmp_path: Path) -> None:
    """The block shows why the retry failed instead of the reason it was meant to resolve."""

    async def run_test() -> None:
        service, subagents, experiment, _judge = await _reviewing(tmp_path)
        blocked = await service.block(experiment.id, "Waiting for the cluster owner.")
        assert blocked.block is not None
        subagents.dispatch_errors["judge"] = RuntimeError("ACP session creation failed: Authentication required")

        with pytest.raises(RuntimeError, match="Authentication required"):
            await service.retry(experiment.id)

        block = service.get(experiment.id).block
        assert block is not None
        assert (block.stage, block.retry_role) == (ExperimentStatus.JUDGE, "judge")
        assert "The retry could not start a new judge run" in block.reason
        assert "Authentication required" in block.reason
        assert block.created_at > blocked.block.created_at

    asyncio.run(run_test())


def test_a_retry_applies_only_to_the_block_it_expects(tmp_path: Path) -> None:
    """A retry confirmed for one block is rejected once the experiment is blocked again."""

    async def run_test() -> None:
        service, subagents, experiment, _judge = await _reviewing(tmp_path)
        first = await service.block(experiment.id, "First reason.")
        assert first.block is not None
        dispatches = len(subagents.dispatches)
        second = await service.block(experiment.id, "Second reason.")
        assert second.block is not None

        with pytest.raises(ExperimentActionRejectedError, match=r"block of experiment .* changed"):
            await service.retry(experiment.id, expected_block_created_at=first.block.created_at)

        assert service.get(experiment.id).block == second.block
        assert len(subagents.dispatches) == dispatches
        review = await service.retry(experiment.id, expected_block_created_at=second.block.created_at)
        assert service.get(experiment.id).current_run_id == review.run_id

    asyncio.run(run_test())


def test_review_blocked_after_an_earlier_review_used_the_rerun_does_not_claim_a_rerun(tmp_path: Path) -> None:
    """The rerun allowance is per generation; a later review without an action says it was already used."""

    async def run_test() -> None:
        service, subagents, experiment, first = await _reviewing(tmp_path)
        await _end(service, first, SubagentJobStatus.DONE, "It looks fine.")
        rerun = _latest(subagents, "judge")
        await service.dispatch(experiment.id, "developer", message="Add the missing table.", actor_run_id=rerun.run_id)
        await _end(service, rerun, SubagentJobStatus.DONE, "Sent back.")
        await _end(service, _latest(subagents, "developer"), SubagentJobStatus.DONE, "Revised.")
        await _end(service, _latest(subagents, "evaluator"), SubagentJobStatus.DONE, _receipt(service, experiment.id))
        review = _latest(subagents, "judge")
        judges = _roles(subagents).count("judge")

        await _end(service, review, SubagentJobStatus.DONE, "Looks good.")

        block = service.get(experiment.id).block
        assert _roles(subagents).count("judge") == judges
        assert block is not None
        assert "automatic rerun was already used" in block.reason
        assert "including after an automatic rerun" not in block.reason

    asyncio.run(run_test())


def test_an_evaluation_send_back_repeated_after_shutdown_is_sent_once(tmp_path: Path) -> None:
    """A send-back interrupted by shutdown reuses its saved message when the startup scan repeats it."""

    async def run_test() -> None:
        registry = _experiment_registry(tmp_path / "experiments")
        service, subagents, experiment, developer = await _developing(tmp_path, registry=registry)
        await _end(service, developer, SubagentJobStatus.DONE, "Ready.")
        evaluation = _latest(subagents, "evaluator")
        subagents.dispatch_errors["developer"] = SubagentServiceClosingError("Arena is shutting down.")

        await _end(service, evaluation, SubagentJobStatus.FAIL, "Traceback: protocol file missing")

        interrupted = service.get(experiment.id)
        assert (interrupted.status, interrupted.block, interrupted.evaluation_send_backs) == (
            ExperimentStatus.EVALUATE, None, 0,
        )
        assert [message.author for message in interrupted.messages].count(ARENA_MESSAGE_AUTHOR) == 1

        del subagents.dispatch_errors["developer"]
        restarted = _service(tmp_path, subagents=subagents, registry=registry, progression=True)
        await asyncio.gather(*restarted.scan())

        current = restarted.get(experiment.id)
        sent = [message for message in current.messages if message.author == ARENA_MESSAGE_AUTHOR]
        assert len(sent) == 1
        assert sent[0].id == f"arena:send-back:{evaluation.run_id}"
        assert current.evaluation_send_backs == 1
        resumed = _latest(subagents, "developer")
        assert [message.id for message in resumed.messages].count(sent[0].id) == 1

    asyncio.run(run_test())


# A steering message that the agent answered by starting a turn of its own.


def _steering_event(job: SubagentJob, delivery: SteeringDelivery) -> JobSteering:
    """Build the event that SubagentService publishes for a delivery change."""
    return JobSteering({
        "run_id": job.run_id,
        "subagent": job.subagent,
        "thread_id": job.thread_id,
        "experiment_id": job.launch_metadata[EXPERIMENT_ID_METADATA_KEY],
        "delivery": delivery.model_dump(mode="json"),
    })


def test_an_unowned_turn_reported_before_the_run_ends_blocks_development(tmp_path: Path) -> None:
    """A developer run whose steering started an agent-owned turn never advances to evaluation."""

    async def run_test() -> None:
        service, subagents, experiment, developer = await _developing(tmp_path)
        developer.status = SubagentJobStatus.RUNNING
        subagents.steering_outcome = "startedNewTurn"
        await service.steer(developer.run_id, content="Also log the costs.", message_id="m-1")

        await _end(service, developer, SubagentJobStatus.DONE, "Ready.")

        current = service.get(experiment.id)
        assert _roles(subagents) == ["developer"]
        assert current.block is not None
        assert (current.block.stage, current.block.retry_role) == (ExperimentStatus.DEVELOP, "developer")
        assert "started a turn of its own" in current.block.reason
        assert "stop_subagent" in current.block.reason

    asyncio.run(run_test())


def test_a_late_unowned_turn_blocks_development_after_evaluation_started(tmp_path: Path) -> None:
    """An answer that arrives after progression moved on blocks Develop, and the evaluation's end changes nothing."""

    async def run_test() -> None:
        service, subagents, experiment, developer = await _developing(tmp_path)
        await _end(service, developer, SubagentJobStatus.DONE, "Ready.")
        evaluation = _latest(subagents, "evaluator")
        delivery = SteeringDelivery(message_id="m-1", content="Also log the costs.", outcome="startedNewTurn")
        developer.steering = [delivery]

        await service.handle_events(_steering_event(developer, delivery))

        current = service.get(experiment.id)
        assert current.status is ExperimentStatus.DEVELOP
        assert current.block is not None
        assert (current.block.stage, current.block.retry_role) == (ExperimentStatus.DEVELOP, "developer")
        await _end(service, evaluation, SubagentJobStatus.DONE, _receipt(service, experiment.id))
        assert "judge" not in _roles(subagents)
        assert service.get(experiment.id).block == current.block

    asyncio.run(run_test())


def test_an_unowned_turn_of_an_older_run_does_not_block(tmp_path: Path) -> None:
    """Only a run that can still affect the experiment's next steps blocks it."""

    async def run_test() -> None:
        service, _subagents, experiment, developer = await _developing(tmp_path)
        await _end(service, developer, SubagentJobStatus.FAIL, "Crashed.")
        await service.retry(experiment.id)
        delivery = SteeringDelivery(message_id="m-1", content="Old message.", outcome="startedNewTurn")
        developer.steering = [delivery]

        await service.handle_events(_steering_event(developer, delivery))

        assert service.get(experiment.id).block is None

    asyncio.run(run_test())


@pytest.mark.parametrize("outcome", ["injected", "promptRequired", "unconfirmed"])
def test_progression_waits_for_a_pending_delivery_then_advances_once(tmp_path: Path, outcome: str) -> None:
    """A run that ended while its steering answer was outstanding advances when the delivery settles."""

    async def run_test() -> None:
        service, subagents, experiment, developer = await _developing(tmp_path)
        pending = SteeringDelivery(message_id="m-1", content="Also log the costs.")
        developer.steering = [pending]

        await _end(service, developer, SubagentJobStatus.DONE, "Ready.")
        await service.handle_events(_steering_event(developer, pending))

        assert _roles(subagents) == ["developer"]
        assert service.get(experiment.id).block is None
        settled = pending.model_copy(update={"outcome": outcome})
        developer.steering = [settled]
        await service.handle_events(_steering_event(developer, settled))
        await service.handle_events(_steering_event(developer, settled))

        assert _roles(subagents) == ["developer", "evaluator"]
        assert service.get(experiment.id).status is ExperimentStatus.EVALUATE

    asyncio.run(run_test())


def test_evaluation_is_refused_while_the_developer_thread_runs_an_unowned_turn(tmp_path: Path) -> None:
    """Arena does not evaluate files that an agent-owned turn may still be changing."""

    async def run_test() -> None:
        service, subagents, experiment, developer = await _developing(tmp_path)
        developer.status = SubagentJobStatus.DONE
        assert developer.thread_id is not None
        subagents.unowned_turn_threads.add(("developer", developer.thread_id))

        with pytest.raises(ExperimentActionRejectedError, match="stop_subagent"):
            await service.dispatch(experiment.id, "evaluator")

        subagents.unowned_turn_threads.clear()
        evaluation = await service.dispatch(experiment.id, "evaluator")
        assert evaluation.experiment_role == "evaluator"

    asyncio.run(run_test())


def test_judge_actions_without_an_outcome_still_load() -> None:
    """Records saved before judge actions had an outcome load with none."""
    action = JudgeAction.model_validate(
        {"run_id": "run-1", "tool": "dispatch_experiment", "applied_at": "2026-01-01T00:00:00Z"},
    )
    assert action.outcome is None
