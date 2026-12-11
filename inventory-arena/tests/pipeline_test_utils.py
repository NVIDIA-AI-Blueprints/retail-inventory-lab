# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A contract-shaped fake subagent service for tests of the experiment stage pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from inventory_arena.config import MetricCatalog, MetricDefinition
from inventory_arena.services.eventbus import EventBus
from inventory_arena.services.experiments import Experiment, ExperimentService, ExperimentStatus
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import (
    ConversationMessage,
    SessionOptions,
    SubagentActivity,
    SubagentJob,
    SubagentJobStatus,
)
from inventory_arena.services.subagents.events import JobCancelled, JobEnd
from inventory_arena.services.subagents.models import EvaluationRequest, SteeringResult, SteeringStatus

ALIVE = {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING, SubagentJobStatus.WAITING}
SCORE_CATALOG = MetricCatalog(metrics=[
    MetricDefinition(
        key="score", label="Score", format="number", minimum=0, direction="maximize",
        display_order=0, leaderboard_priority=1,
    ),
])


class FakeSubagents:
    """Persist dispatched runs in memory so tests can end them like real backends."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.jobs: dict[str, SubagentJob] = {}
        self.stopped: list[str] = []
        self.readiness_errors: dict[str, Exception] = {}
        self.start_errors: dict[str, Exception] = {}
        self.tokens: dict[str, str] = {}
        self.pending_permissions: list[SubagentActivity] = []
        self.steered: list[tuple[str, str]] = []
        self.steering = SteeringResult(SteeringStatus.UNSUPPORTED)

    async def ensure_ready(self, subagent_name: str) -> None:
        """Raise the configured readiness error, if any."""
        if subagent_name in self.readiness_errors:
            raise self.readiness_errors[subagent_name]

    def dispatch(
        self,
        subagent_name: str,
        *,
        messages: Sequence[ConversationMessage],
        experiment_id: str,
        run_dir: Path,
        src_dir: Path,
        report_path: Path | None = None,
        plan_path: Path | None = None,
        launch_metadata: dict[str, object] | None = None,
        session: SessionOptions | None = None,
    ) -> SubagentJob:
        """Save a pending run; the evaluator saves a prepared process request as its prompt."""
        if subagent_name in self.start_errors:
            raise self.start_errors[subagent_name]
        metadata = {**(launch_metadata or {}), "experiment_id": experiment_id}
        for key, path in (("run_dir", run_dir), ("src_dir", src_dir), ("report_path", report_path),
                          ("plan_path", plan_path)):
            if path is not None:
                metadata[key] = Path(path).as_posix()
        prompt = ""
        if subagent_name == "evaluator":
            request_id = str(uuid4())
            run = Path(run_dir).relative_to(self.root)
            request = EvaluationRequest(
                request_id=request_id, run_dir_path=run, src_dir_path=Path(src_dir).relative_to(self.root),
                runner=["bash", "evaluation/run.sh"], log_path=run / f"evaluation-{request_id}.log",
            )
            prompt = request.model_dump_json()
            metadata["evaluation_request_id"] = request_id
        job = SubagentJob(
            subagent=subagent_name,
            session=session or SessionOptions(),
            thread_id=f"{subagent_name}-thread-{len(self.jobs)}",
            prompt=prompt,
            messages=[message.model_copy(deep=True) for message in messages],
            launch_metadata=metadata,
        )
        self.jobs[job.run_id] = job
        return job

    def get_job(self, run_id: str) -> SubagentJob:
        """Return one saved run."""
        return self.jobs[run_id]

    def list_jobs(
        self, alive_only: bool = False, *, launch_metadata: dict[str, object] | None = None,
    ) -> list[SubagentJob]:
        """Return saved runs, optionally only live ones or those matching launch metadata."""
        return [
            job for job in self.jobs.values()
            if (not alive_only or job.status in ALIVE)
            and all(job.launch_metadata.get(key) == value for key, value in (launch_metadata or {}).items())
        ]

    async def stop_run(self, run_id: str) -> None:
        """Cancel one live run."""
        self.stopped.append(run_id)
        job = self.jobs[run_id]
        if job.status in ALIVE:
            job.status = SubagentJobStatus.CANCELLED
            job.finished_at = datetime.now(UTC)

    async def steer_run(self, run_id: str, text: str) -> SteeringResult:
        """Record a steering attempt and return the configured outcome."""
        self.steered.append((run_id, text))
        return self.steering

    def list_pending_permissions(self, run_id: str | None = None) -> list[SubagentActivity]:
        """Return unanswered permission requests."""
        return [item for item in self.pending_permissions if run_id is None or item.run_id == run_id]

    def resolve_session_token(self, token: str | None) -> str | None:
        """Return the live run that owns a session credential."""
        run_id = None if token is None else self.tokens.get(token)
        return run_id if run_id is not None and self.jobs[run_id].status in ALIVE else None

    def latest(self, subagent: str) -> SubagentJob:
        """Return the newest run of one subagent."""
        return [job for job in self.jobs.values() if job.subagent == subagent][-1]


def build_service(
    root: Path,
    subagents: FakeSubagents | None = None,
    *,
    event_bus: EventBus | None = None,
    metric_catalog: MetricCatalog = SCORE_CATALOG,
    progressing: bool = True,
) -> ExperimentService:
    """Build an experiment service over an isolated registry, ready to move experiments."""
    service = ExperimentService(
        registry=experiment_registry(root),
        repo_root=root,
        metric_catalog=metric_catalog,
        subagents=subagents or FakeSubagents(root),  # type: ignore[arg-type]
        event_bus=event_bus,
    )
    if progressing:
        service.start_progression()
    return service


def experiment_registry(root: Path) -> Registry[Experiment]:
    """Open the isolated experiment registry used by a test service."""
    return Registry(root / "experiment-store", record_type=Experiment, key=lambda experiment: experiment.id)


async def end_run(
    service: ExperimentService,
    job: SubagentJob,
    status: SubagentJobStatus = SubagentJobStatus.DONE,
    response: str = "Done.",
    metrics: dict[str, float] | None = None,
) -> None:
    """End a run like its backend would and deliver the terminal event to the service."""
    job.status = status
    job.response = response
    job.metrics = metrics
    job.finished_at = datetime.now(UTC)
    event = JobCancelled if status is SubagentJobStatus.CANCELLED else JobEnd
    await service.handle_events(event({"run_id": job.run_id, "launch_metadata": job.launch_metadata}))


async def reach_judge(
    service: ExperimentService, subagents: FakeSubagents, experiment_id: str, score: float = 7,
) -> SubagentJob:
    """Develop and evaluate an experiment until its judge run starts; return that run."""
    await service.move(experiment_id, ExperimentStatus.DEVELOP, message="Build the policy.")
    await end_run(service, subagents.latest("developer"), response="The policy is ready.")
    await end_run(
        service, subagents.latest("evaluator"), response=f'{{"metrics": {{"score": {score}}}}}',
        metrics={"score": score},
    )
    assert service.get(experiment_id).status is ExperimentStatus.JUDGE
    return subagents.latest("judge")
