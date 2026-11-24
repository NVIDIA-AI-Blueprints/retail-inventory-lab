# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experiment service for tracking Arena policy experiments."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final

from pydantic import ValidationError
from typing_extensions import override

from ...config import EXPERIMENT_STORE, REPO_ROOT, ExperimentConfig, MetricCatalog, MetricDefinition
from ...helpers import resolve_project_path
from ..eventbus import ApplicationService, AssistantEvent, EventBus
from ..registry import Registry
from ..subagents.backends.evaluation.contract import EvaluationRequest
from ..subagents.errors import (
    SubagentRunStoppedError,
    SubagentServiceClosingError,
    SubagentSteeringError,
    SubagentThreadBusyError,
)
from ..subagents.events import JobCancelled, JobEnd, JobSteering
from ..subagents.models import EXPERIMENT_JOB_ROLE_METADATA_KEY as EXPERIMENT_JOB_ROLE_METADATA_KEY
from ..subagents.models import TERMINAL_SUBAGENT_JOB_STATUSES, SteeringDelivery, SubagentJob, SubagentJobStatus
from ..subagents.prompts import build_judge_assignment
from .conversation import ConversationMessage
from .errors import (
    ExperimentActionRejectedError,
    ExperimentNotFoundError,
    ExperimentParentRequiredError,
    InvalidExperimentTransitionError,
)
from .events import (
    ExperimentBlocked,
    ExperimentCreated,
    ExperimentDeleted,
    ExperimentResultsChanged,
    ExperimentStatusChanged,
    ExperimentUpdated,
)
from .models import (
    EvaluationResult,
    Experiment,
    ExperimentBlock,
    ExperimentStageRole,
    ExperimentStatus,
    ExperimentStatusDetail,
    ExperimentSubagent,
    JudgeAction,
    JudgeActionOutcome,
    JudgeLifecycleTool,
    MetricValue,
)

if TYPE_CHECKING:
    from ..subagents.service import SubagentService

EXPERIMENT_ID_METADATA_KEY = "experiment_id"
EXPERIMENT_GENERATION_METADATA_KEY = "experiment_generation"
EVALUATION_REQUEST_ID_METADATA_KEY = "evaluation_request_id"
EVALUATION_RUN_ID_METADATA_KEY = "evaluation_run_id"
EVALUATION_RESULT_PATH_METADATA_KEY = "evaluation_result_path"
EVALUATION_LOG_PATH_METADATA_KEY = "evaluation_log_path"
CONVERSATION_MESSAGE_ID_METADATA_KEY = "conversation_message_id"
JUDGE_RERUN_METADATA_KEY = "judge_rerun"
JUDGE_SUBAGENT = "judge"
ARENA_MESSAGE_AUTHOR = "arena"
# Per-generation limits. Restart starts a new generation and resets the counters.
EVALUATION_SEND_BACK_LIMIT = 3
REVIEW_SEND_BACK_LIMIT = 3
JUDGE_RERUN_LIMIT = 1
_DEVELOPER_ROLE: Final = "developer"
_EVALUATOR_ROLE: Final = "evaluator"
_JUDGE_ROLE: Final = "judge"
# Roles a manager may dispatch. Arena starts judge reviews itself.
_SUBAGENT_STATUSES = {
    "developer": ExperimentStatus.DEVELOP,
    "evaluator": ExperimentStatus.EVALUATE,
}
_ROLE_STATUSES = {**_SUBAGENT_STATUSES, _JUDGE_ROLE: ExperimentStatus.JUDGE}
_STAGE_ROLES: dict[ExperimentStatus, ExperimentStageRole] = {
    ExperimentStatus.DEVELOP: "developer",
    ExperimentStatus.EVALUATE: "evaluator",
    ExperimentStatus.JUDGE: "judge",
}
_CANCELLATION_REPORT = """# Experiment cancelled

The experiment was cancelled by the user before completion."""
_JUDGE_CANCELLATION_REPORT = """# Experiment cancelled

The judge cancelled the experiment during its integrity review."""
_FAILURE_REPORT = """# Experiment failed

Arena finished the experiment as failed."""
_EVALUATION_SEND_BACK = (
    "Arena returned this experiment to development because the official evaluation {problem} "
    "(send-back {count} of {limit}).\n\n{detail}\n\n"
    "Fix the cause, update the policy bundle and the report, and finish your turn. "
    "Arena then runs the official evaluation again."
)
_EVALUATION_LIMIT_REASON = (
    "Arena finished the experiment as failed: the official evaluation did not produce a valid result "
    "after {limit} send-backs to development. Last evaluation problem: {detail}"
)
_REVIEW_LIMIT_REASON = (
    "Arena finished the experiment as failed: the judge requested another development round, "
    "but all {limit} review send-backs for this experiment are used. The judge's feedback: {feedback}"
)
_REVIEW_STOPPED_BEFORE_START = "The new judge review was stopped before its session started."
_UNOWNED_TURN_REASON = (
    "The {role} agent started a turn of its own for a live message to run {run_id} instead of adding the "
    "message to that run (steering protocol mismatch). Arena does not own that turn, so it stopped advancing "
    "the experiment; work that ran meanwhile may not match the agent's final files. Stop the {role} thread "
    "{thread_id} with stop_subagent, then retry."
)
_STEERING_SAVED_NOTE = "The message was added to the experiment conversation, so the next run receives it."
_MAX_REASON_CHARS = 2_000
_LOGGER = logging.getLogger(__name__)

_ALL_EXPERIMENT_STATUSES = frozenset(ExperimentStatus)
TERMINAL_EXPERIMENT_STATUSES = frozenset({ExperimentStatus.SUCCESS, ExperimentStatus.FAIL})

# Retain an explicit transition catalog for consumers and future policy, while
# allowing lifecycle actions to move directly between every state. Success
# additionally requires a valid evaluation pending review (_validate_evaluation).
ALLOWED_TRANSITIONS: dict[ExperimentStatus, frozenset[ExperimentStatus]] = {
    source: _ALL_EXPERIMENT_STATUSES - {source} for source in ExperimentStatus
}


class ExperimentService(ApplicationService):
    """Manage experiment records, their persisted state, and automatic stage progression."""

    service_name: ClassVar[str] = "experiments"
    event_sub_topic_glob: ClassVar[str | None] = "subagents.job-*"

    def __init__(
        self,
        *,
        registry: Registry[Experiment],
        repo_root: Path = REPO_ROOT,
        metric_catalog: MetricCatalog | None = None,
        subagents: SubagentService | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        super().__init__(event_bus=event_bus)
        self._registry: Registry[Experiment] = registry
        self._repo_root: Path = repo_root.expanduser().resolve()
        self._metric_definitions: tuple[MetricDefinition, ...] = tuple(
            (metric_catalog or MetricCatalog()).model_copy(deep=True).metrics
        )
        self._subagents: SubagentService | None = subagents
        self._dispatch_locks: dict[str, asyncio.Lock] = {}
        # Progression stays off until the application enables it after startup.
        self._progression_enabled: bool = False
        self._progression_tasks: set[asyncio.Task[None]] = set()
        # Validate the whole loaded registry before rewriting legacy absolute paths.
        normalized = [self._normalize_paths(record) for record in registry.list_all()]
        for record in normalized:
            if record != registry.get(record.id):
                registry.save(record)

    @classmethod
    @override
    def from_config(
        cls,
        *,
        experiment_config: ExperimentConfig | None = None,
        registry_path: Path | str | None = None,
        repo_root: Path = REPO_ROOT,
        subagents: SubagentService | None = None,
        event_bus: EventBus | None = None,
    ) -> ExperimentService:
        """Build a service from default experiment configuration."""
        return cls(
            registry=Registry(
                EXPERIMENT_STORE if registry_path is None else registry_path,
                record_type=Experiment,
                key=lambda experiment: experiment.id,
            ),
            repo_root=repo_root,
            metric_catalog=(experiment_config or ExperimentConfig()).metric_catalog,
            subagents=subagents,
            event_bus=event_bus,
        )

    @override
    async def stop_all(self) -> None:
        """Disable progression and cancel progression scheduled by a startup scan."""
        self.stop_progression()
        tasks = tuple(self._progression_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    ## AUTOMATIC PROGRESSION

    @property
    def progression_enabled(self) -> bool:
        """Return whether completed runs advance their experiments."""
        return self._progression_enabled

    def start_progression(self) -> None:
        """Let completed runs advance their experiments.

        Enable this after subagents are reconciled and the judge endpoint
        serves, then call scan() for runs that ended while progression was off.
        """
        self._progression_enabled = True

    def stop_progression(self) -> None:
        """Stop advancing experiments; completions are still recorded in conversations."""
        self._progression_enabled = False

    def scan(self) -> list[asyncio.Task[None]]:
        """Schedule progression for saved experiments whose current run already ended.

        The tasks are returned without being awaited so startup readiness does
        not wait for agent processes. Each task applies the same checks as a
        completion event, so a duplicate event and a scan advance only once.
        """
        if not self._progression_enabled or self._subagents is None:
            return []
        tasks: list[asyncio.Task[None]] = []
        for experiment in self._registry.list_all():
            run_id = experiment.current_run_id
            if run_id is None or experiment.block is not None or experiment.status in TERMINAL_EXPERIMENT_STATUSES:
                continue
            try:
                job = self._subagents.get_job(run_id)
            except KeyError:
                continue
            if job.status not in TERMINAL_SUBAGENT_JOB_STATUSES:
                continue
            task = asyncio.create_task(self._progress(experiment.id, run_id))
            self._progression_tasks.add(task)
            task.add_done_callback(self._progression_tasks.discard)
            task.add_done_callback(_log_progression_failure)
            tasks.append(task)
        if tasks:
            _LOGGER.info("Scheduled progression for %d experiments whose current run ended.", len(tasks))
        return tasks

    async def _progress(self, experiment_id: str, run_id: str) -> None:
        """Apply the next lifecycle step after the experiment's current run ended."""
        if not self._progression_enabled or self._subagents is None:
            return
        async with self._lock(experiment_id):
            # Re-read under the lock: events run as unordered tasks, and a
            # lifecycle action may have replaced the run while this one waited.
            if not self._progression_enabled:
                return
            stored = self._registry.get(experiment_id)
            if stored is None:
                return
            experiment = self._normalize_paths(stored)
            if (
                experiment.current_run_id != run_id
                or experiment.block is not None
                or experiment.status in TERMINAL_EXPERIMENT_STATUSES
            ):
                return
            try:
                job = self._subagents.get_job(run_id)
            except KeyError:
                return
            if job.status not in TERMINAL_SUBAGENT_JOB_STATUSES or job.superseded:
                return
            generation = job.launch_metadata.get(EXPERIMENT_GENERATION_METADATA_KEY, experiment.generation)
            role = job.launch_metadata.get(EXPERIMENT_JOB_ROLE_METADATA_KEY)
            if generation != experiment.generation or not isinstance(role, str):
                return
            if _ROLE_STATUSES.get(role) is not experiment.status:
                return
            if any(delivery.outcome == "startedNewTurn" for delivery in job.steering):
                self._block_unowned_turn(experiment, job)
                return
            if any(delivery.outcome == "pending" for delivery in job.steering):
                # The agent answers within the steering timeout, or a restart settles the
                # delivery as unconfirmed; the delivery's event then resumes progression.
                _LOGGER.info("Waiting for a steering answer before advancing experiment %s.", experiment_id)
                return
            _LOGGER.info(
                "Advancing experiment %s after %s run %s ended with %s.",
                experiment_id, role, run_id, job.status.value,
            )
            if role == _DEVELOPER_ROLE:
                await self._after_development(experiment, job)
            elif role == _EVALUATOR_ROLE:
                await self._after_evaluation(experiment, job)
            else:
                await self._after_review(experiment, job)

    def _blocks_progression(self, error: BaseException) -> bool:
        """Return whether an automatic step that failed should block its stage.

        A failure during shutdown, or of a run that Arena stopped as
        superseded, leaves the stage unblocked: the next startup scan, or the
        action that replaced the run, continues the experiment.
        """
        if isinstance(error, (SubagentRunStoppedError, SubagentServiceClosingError)) or not self._progression_enabled:
            _LOGGER.info("Left experiment progression for a later scan: %s", error)
            return False
        return True

    async def _after_development(self, experiment: Experiment, job: SubagentJob) -> None:
        """Evaluate completed development, or block development that did not complete."""
        if job.status is not SubagentJobStatus.DONE:
            self._set_block(experiment.id, ExperimentStatus.DEVELOP, _ended_reason(job), _DEVELOPER_ROLE)
            return
        try:
            await self._dispatch_worker(experiment.id, _EVALUATOR_ROLE)
        except Exception as exc:
            if not self._blocks_progression(exc):
                return
            _LOGGER.warning("Automatic evaluation for experiment %s could not start.", experiment.id, exc_info=True)
            self._set_block(
                experiment.id, ExperimentStatus.EVALUATE,
                f"The official evaluation could not start: {exc}", _EVALUATOR_ROLE,
            )

    async def _after_evaluation(self, experiment: Experiment, job: SubagentJob) -> None:
        """Start a review for a valid result or return failed evaluations to development."""
        if job.status is SubagentJobStatus.DONE:
            try:
                metrics = self._receipt_metrics(experiment, job)
            except ValueError as exc:
                await self._send_back_evaluation(
                    experiment, job, "finished with an invalid result", f"Validation error: {exc}",
                )
                return
            await self._start_review(experiment.id, metrics)
        elif job.status is SubagentJobStatus.FAIL:
            output = _excerpt(job.response or "") or "No output was captured."
            await self._send_back_evaluation(experiment, job, "failed", f"Evaluation output: {output}")
        else:
            self._set_block(experiment.id, ExperimentStatus.EVALUATE, _ended_reason(job), _EVALUATOR_ROLE)

    async def _after_review(self, experiment: Experiment, job: SubagentJob) -> None:
        """Rerun a review that took no action once, then wait for a person."""
        action = experiment.judge_action
        if action is not None and action.run_id == job.run_id:
            return
        if job.status is not SubagentJobStatus.DONE:
            self._set_block(experiment.id, ExperimentStatus.JUDGE, _ended_reason(job), _JUDGE_ROLE)
            return
        if experiment.judge_reruns >= JUDGE_RERUN_LIMIT:
            # The rerun allowance is per generation; an earlier review may have used it.
            reason = (
                "The judge ended its review without calling a lifecycle tool, including after an automatic rerun."
                if job.launch_metadata.get(JUDGE_RERUN_METADATA_KEY) is True
                else "The judge ended its review without calling a lifecycle tool, and this generation's "
                "automatic rerun was already used."
            )
            self._set_block(experiment.id, ExperimentStatus.JUDGE, reason, _JUDGE_ROLE)
            return
        try:
            await self._dispatch_judge(
                experiment.id, changes={"judge_reruns": experiment.judge_reruns + 1}, rerun=True,
            )
        except Exception as exc:
            if not self._blocks_progression(exc):
                return
            _LOGGER.warning("A new review for experiment %s could not start.", experiment.id, exc_info=True)
            self._set_block(
                experiment.id, ExperimentStatus.JUDGE,
                f"The judge ended without a lifecycle action and a new review could not start: {exc}",
                _JUDGE_ROLE,
            )

    async def _start_review(self, experiment_id: str, metrics: dict[str, float]) -> None:
        """Record provisional metrics and dispatch a judge, blocking Judge if it cannot start."""
        try:
            await self._dispatch_judge(experiment_id, provisional_metrics=metrics)
        except Exception as exc:
            if not self._blocks_progression(exc):
                return
            _LOGGER.warning("The review for experiment %s could not start.", experiment_id, exc_info=True)
            self._set_block(
                experiment_id, ExperimentStatus.JUDGE, f"The judge review could not start: {exc}", _JUDGE_ROLE,
                provisional_metrics=metrics,
            )

    async def _send_back_evaluation(
        self, experiment: Experiment, evaluation: SubagentJob, problem: str, detail: str,
    ) -> None:
        """Return a failed evaluation to development, or fail once the send-backs are used.

        The send-back message ID is derived from the evaluation run, so a step
        repeated after a shutdown interrupted it reuses the saved message
        instead of sending the developer a second copy.
        """
        if experiment.evaluation_send_backs >= EVALUATION_SEND_BACK_LIMIT:
            self._fail(
                experiment.id, _EVALUATION_LIMIT_REASON.format(limit=EVALUATION_SEND_BACK_LIMIT, detail=detail),
            )
            return
        count = experiment.evaluation_send_backs + 1
        message_id = f"arena:send-back:{evaluation.run_id}"
        saved = next((message for message in experiment.messages if message.id == message_id), None)
        message = saved.content if saved is not None else _EVALUATION_SEND_BACK.format(
            problem=problem, count=count, limit=EVALUATION_SEND_BACK_LIMIT, detail=detail,
        )
        try:
            await self._dispatch_worker(
                experiment.id, _DEVELOPER_ROLE,
                message=message, message_id=message_id, message_author=ARENA_MESSAGE_AUTHOR,
                changes={"evaluation_send_backs": count},
            )
        except Exception as exc:
            if not self._blocks_progression(exc):
                return
            _LOGGER.warning("Experiment %s could not return to development.", experiment.id, exc_info=True)
            self._set_block(
                experiment.id, ExperimentStatus.DEVELOP,
                f"The evaluation {problem}, and development could not resume: {exc}", _DEVELOPER_ROLE,
            )

    ## RECORDS AND CONVERSATIONS

    def create(
        self,
        *,
        name: str,
        slug: str,
        parent_id: str | None = None,
    ) -> Experiment:
        """Create a draft experiment and its standard artifact paths."""
        existing_experiments = self.list_all()
        if parent_id is None and existing_experiments:
            raise ExperimentParentRequiredError([experiment.id for experiment in existing_experiments])
        if parent_id is not None:
            self.get(parent_id)
        slug_path = Path(slug)
        if not slug or slug_path.is_absolute() or len(slug_path.parts) != 1 or slug in {".", ".."}:
            raise ValueError("Experiment slug must be one non-empty relative path segment.")

        root = self._repo_root
        src_dir_path = resolve_project_path(root, root / "src" / slug)
        plan_md_path = resolve_project_path(root, root / "plans" / f"{slug}.md")
        run_dir_path = resolve_project_path(root, root / "runs" / slug)
        report_md_path = resolve_project_path(root, src_dir_path / "README.md")

        artifact_paths = (src_dir_path, plan_md_path, run_dir_path, report_md_path)
        existing_paths = [path for path in artifact_paths if path.exists()]
        if existing_paths:
            paths = ", ".join(str(path) for path in existing_paths)
            raise FileExistsError(f"Experiment slug {slug!r} is not unique; artifact paths already exist: {paths}")

        src_dir_path.mkdir(parents=True)
        run_dir_path.mkdir(parents=True)
        plan_md_path.parent.mkdir(parents=True, exist_ok=True)
        plan_md_path.touch()
        report_md_path.touch()

        now = datetime.now(UTC)
        experiment = Experiment(
            name=name,
            created_at=now,
            updated_at=now,
            parent_id=parent_id,
            plan_md_path=plan_md_path.relative_to(root),
            src_dir_path=src_dir_path.relative_to(root),
            run_dir_path=run_dir_path.relative_to(root),
            report_md_path=report_md_path.relative_to(root),
        )
        self._registry.save(experiment)
        self._publish(ExperimentCreated(experiment.to_dict()))
        _LOGGER.info("Created experiment %s with status %s.", experiment.id, experiment.status.value)
        return experiment

    def artifact_path(self, path: Path | str) -> Path:
        """Resolve an artifact for filesystem access within the project root."""
        return resolve_project_path(self._repo_root, path)

    def read_artifact(self, path: Path | None) -> str | None:
        """Read a report or plan after checking its project boundary."""
        if path is None:
            return None
        resolved = self.artifact_path(path)
        if not resolved.is_file():
            return None
        return resolved.read_text(encoding="utf-8").strip() or None

    def add_message(
        self,
        experiment_id: str,
        content: str,
        *,
        message_id: str | None = None,
        author: str = "user",
        run_id: str | None = None,
        created_at: datetime | None = None,
        recipient: str | None = None,
    ) -> ConversationMessage:
        """Append a public message once, preserving its exact text, author, and recipient.

        ``recipient`` names the role a message was sent to directly, such as a
        live message to the running judge, so other roles see it labelled.
        """
        if not content.strip():
            raise ExperimentActionRejectedError("A conversation message must not be blank.")
        experiment = self.get(experiment_id)
        if message_id is not None:
            for existing in experiment.messages:
                if existing.id == message_id:
                    if (existing.author, existing.content, existing.run_id, existing.recipient) != (
                        author, content, run_id, recipient,
                    ):
                        raise ExperimentActionRejectedError("Message ID already belongs to a different message.")
                    return existing
        message = ConversationMessage.model_validate({
            "author": author,
            "content": content,
            "run_id": run_id,
            **({"recipient": recipient} if recipient is not None else {}),
            **({"id": message_id} if message_id is not None else {}),
            **({"created_at": created_at} if created_at is not None else {}),
        })
        experiment.messages.append(message)
        experiment.messages.sort(key=lambda entry: entry.created_at)
        experiment.updated_at = datetime.now(UTC)
        self._registry.save(experiment)
        self._publish(ExperimentUpdated(experiment.to_dict()))
        return message

    def get_messages(self, experiment_id: str) -> list[ConversationMessage]:
        """Return the conversation, recovering any unrecorded worker finals."""
        self.get(experiment_id)
        if self._subagents is not None:
            jobs = self._subagents.list_jobs(launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id})
            for job in sorted(jobs, key=lambda job: job.finished_at or job.updated_at):
                if job.status in {
                    SubagentJobStatus.DONE, SubagentJobStatus.FAIL,
                    SubagentJobStatus.INTERRUPTED, SubagentJobStatus.CANCELLED,
                }:
                    self._record_worker_message(experiment_id, job)
        return self.get(experiment_id).messages

    def _record_worker_message(self, experiment_id: str, job: SubagentJob) -> None:
        """Retain a worker's final response independently of its cached artifact."""
        if job.superseded:
            # Arena stopped the run; its stop notice is not the worker's reply.
            return
        message_id = f"worker:{job.run_id}"
        if any(message.id == message_id for message in self.get(experiment_id).messages):
            return
        content = job.response
        if job.response_path is not None and content == f"Subagent result saved to {job.response_path}.":
            try:
                content = self.artifact_path(job.response_path).read_text(encoding="utf-8")
            except (OSError, ValueError):
                return
        if job.experiment_role == _EVALUATOR_ROLE:
            content = _evaluation_message(job.status, content or "")
        if content is not None and content.strip():
            self.add_message(
                experiment_id, content, message_id=message_id,
                author=job.subagent, run_id=job.run_id, created_at=job.finished_at or job.updated_at,
            )

    @override
    async def handle_events(self, event: AssistantEvent) -> None:
        """Add completed worker output to its conversation, then advance the experiment.

        A settled steering delivery resumes progression that waited for it; an
        agent that started a turn of its own for a steering message blocks the
        run's stage.
        """
        if isinstance(event, JobSteering) and self._subagents is not None:
            await self._handle_steering(event)
            return
        if not isinstance(event, (JobEnd, JobCancelled)) or self._subagents is None:
            return
        experiment_id = event.payload.get(EXPERIMENT_ID_METADATA_KEY)
        metadata = event.payload.get("launch_metadata")
        if isinstance(metadata, dict):
            experiment_id = metadata.get(EXPERIMENT_ID_METADATA_KEY)
        run_id = event.text_value("run_id")
        if isinstance(experiment_id, str) and run_id is not None and self._registry.get(experiment_id) is not None:
            self._record_worker_message(experiment_id, self._subagents.get_job(run_id))
            await self._progress(experiment_id, run_id)

    async def _handle_steering(self, event: JobSteering) -> None:
        """React to a settled steering delivery of an experiment run."""
        experiment_id = event.payload.get(EXPERIMENT_ID_METADATA_KEY)
        run_id = event.text_value("run_id")
        delivery = event.payload.get("delivery")
        outcome = delivery.get("outcome") if isinstance(delivery, dict) else None
        if (
            not isinstance(experiment_id, str)
            or run_id is None
            or outcome == "pending"
            or self._registry.get(experiment_id) is None
        ):
            return
        if outcome != "startedNewTurn":
            # Progression may have waited for this delivery; it advances at most once.
            await self._progress(experiment_id, run_id)
            return
        async with self._lock(experiment_id):
            stored = self._registry.get(experiment_id)
            if stored is None:
                return
            try:
                job = self._require_subagents().get_job(run_id)
            except KeyError:
                return
            experiment = self._normalize_paths(stored)
            if self._owns_progression(experiment, job):
                self._block_unowned_turn(experiment, job)

    def _owns_progression(self, experiment: Experiment, job: SubagentJob) -> bool:
        """Return whether a developer or judge run's agent can still affect the experiment's next steps.

        That is the current run, or the experiment's latest developer run whose
        end already advanced the experiment to evaluation or review.
        """
        role = _job_role(job)
        if (
            role not in {_DEVELOPER_ROLE, _JUDGE_ROLE}
            or experiment.block is not None
            or experiment.status not in _STAGE_ROLES
            or job.launch_metadata.get(EXPERIMENT_GENERATION_METADATA_KEY, experiment.generation)
            != experiment.generation
        ):
            return False
        if job.run_id == experiment.current_run_id:
            return True
        if role != _DEVELOPER_ROLE:
            return False
        developers = self._require_subagents().list_jobs(launch_metadata={
            EXPERIMENT_ID_METADATA_KEY: experiment.id, EXPERIMENT_JOB_ROLE_METADATA_KEY: _DEVELOPER_ROLE,
        })
        return all(other.created_at <= job.created_at for other in developers)

    def _block_unowned_turn(self, experiment: Experiment, job: SubagentJob) -> None:
        """Block the run's stage because its agent started a turn that Arena did not request."""
        role = _job_role(job)
        stage_role: ExperimentStageRole = "judge" if role == _JUDGE_ROLE else "developer"
        self._set_block(
            experiment.id, _ROLE_STATUSES[stage_role],
            _UNOWNED_TURN_REASON.format(role=stage_role, run_id=job.run_id, thread_id=job.thread_id or "(none)"),
            stage_role,
        )

    def _normalize_paths(self, experiment: Experiment) -> Experiment:
        """Normalize known artifact fields without interpreting prose as paths."""
        data = experiment.model_dump()
        for name in ("plan_md_path", "src_dir_path", "run_dir_path", "report_md_path"):
            path = data[name]
            if path is not None:
                data[name] = resolve_project_path(self._repo_root, path).relative_to(self._repo_root)
        if experiment.evaluation is not None:
            evaluation = experiment.evaluation.model_dump()
            for name in ("run_dir_path", "src_dir_path", "log_path"):
                evaluation[name] = resolve_project_path(self._repo_root, evaluation[name]).relative_to(self._repo_root)
            data["evaluation"] = evaluation
        return Experiment.model_validate(data)

    def get(self, experiment_id: str) -> Experiment:
        """Return an experiment by id."""
        experiment = self._registry.get(experiment_id)
        if experiment is None:
            raise ExperimentNotFoundError(experiment_id)
        return self._normalize_paths(experiment)

    async def delete(self, experiment_id: str) -> Experiment:
        """Remove an experiment record while preserving all artifacts.

        A running judge review is stopped as superseded; other active work
        rejects the deletion.
        """
        async with self._lock(experiment_id):
            experiment = self.get(experiment_id)
            active_jobs = [job for job in self._alive_jobs(experiment_id) if _job_role(job) != _JUDGE_ROLE]
            if active_jobs:
                run_ids = ", ".join(sorted(job.run_id for job in active_jobs))
                raise ExperimentActionRejectedError(
                    f"Cannot delete experiment {experiment_id} while jobs are active: {run_ids}."
                )
            await self._stop_judge_runs(experiment_id)
            if not self._registry.delete(experiment_id):
                raise ExperimentNotFoundError(experiment_id)
            self._publish(ExperimentDeleted(experiment.to_dict()))
            _LOGGER.info("Deleted experiment record %s without removing artifacts.", experiment_id)
            return experiment

    def list_all(self) -> list[Experiment]:
        """Return all experiments."""
        return [self._normalize_paths(record) for record in self._registry.list_all()]

    def update(
        self,
        experiment_id: str,
        *,
        name: str | None = None,
        parent_id: str | None = None,
    ) -> Experiment:
        """Update editable experiment metadata."""
        current = self.get(experiment_id)
        if name is None and parent_id is None:
            raise ValueError("Provide at least one experiment field to update: name or parent_id.")

        # Validate lineage before persisting a new parent relationship.
        if parent_id is not None:
            ancestor_id: str | None = parent_id
            visited: set[str] = set()
            while ancestor_id is not None:
                if ancestor_id == experiment_id:
                    raise ValueError(f"Experiment {experiment_id} cannot be its own ancestor.")
                if ancestor_id in visited:
                    raise ValueError(f"Experiment lineage already contains a cycle at {ancestor_id}.")
                visited.add(ancestor_id)
                ancestor_id = self.get(ancestor_id).parent_id

        # Return the existing record when the requested values are unchanged.
        next_name = current.name if name is None else name
        next_parent_id = current.parent_id if parent_id is None else parent_id
        if next_name == current.name and next_parent_id == current.parent_id:
            return current

        updated = Experiment.model_validate(
            {
                **current.model_dump(),
                "name": next_name,
                "parent_id": next_parent_id,
                "updated_at": datetime.now(UTC),
            }
        )
        self._registry.save(updated)
        self._publish(ExperimentUpdated(updated.to_dict()))
        _LOGGER.info("Updated experiment %s metadata.", experiment_id)
        return updated

    def update_plan(self, experiment_id: str, markdown: str) -> Experiment:
        """Replace an active experiment plan with normalized Markdown."""
        current = self.get(experiment_id)
        if current.plan_md_path is None:
            raise ExperimentActionRejectedError(f"Experiment {experiment_id} has no active plan path.")
        plan = markdown.strip()
        if not plan:
            raise ExperimentActionRejectedError("Experiment plan must not be empty.")
        if self.read_artifact(current.plan_md_path) == plan:
            return current

        self.artifact_path(current.plan_md_path).write_text(f"{plan}\n", encoding="utf-8")
        current.updated_at = datetime.now(UTC)
        self._registry.save(current)
        self._publish(ExperimentUpdated(current.to_dict()))
        return current

    def list_statuses(self) -> list[ExperimentStatusDetail]:
        """Return ordered lifecycle status metadata."""
        return [
            ExperimentStatusDetail(
                status=status,
                label=status.value.title(),
                description=status.description,
                terminal=status in TERMINAL_EXPERIMENT_STATUSES,
                tone=status.tone,
            )
            for status in ExperimentStatus
        ]

    def list_metric_definitions(self) -> list[MetricDefinition]:
        """Return detached metric definitions in configured display order."""
        return [
            metric.model_copy(deep=True)
            for metric in sorted(self._metric_definitions, key=lambda metric: metric.display_order)
        ]

    ## LIFECYCLE ACTIONS

    def set_status(self, experiment_id: str, status: ExperimentStatus) -> Experiment:
        """Update an experiment lifecycle status."""
        current = self.get(experiment_id)
        if current.status is status:
            return current
        if status in TERMINAL_EXPERIMENT_STATUSES:
            raise ExperimentActionRejectedError(
                "Use finish_experiment for SUCCESS or cancel_experiment for FAIL."
            )
        if status not in ALLOWED_TRANSITIONS[current.status]:
            raise InvalidExperimentTransitionError(experiment_id, current.status, status)
        previous_status = current.status
        current.status = status
        current.updated_at = datetime.now(UTC)
        self._registry.save(current)
        payload = current.to_dict()
        payload["previous_status"] = previous_status.value
        self._publish(ExperimentStatusChanged(payload))
        _LOGGER.info(
            "Experiment %s transitioned from %s to %s.",
            current.id,
            previous_status.value,
            current.status.value,
        )
        return current

    def finalize(self, experiment_id: str, *, status: ExperimentStatus) -> Experiment:
        """Validate the persisted report and finish an experiment without stopping work.

        SUCCESS promotes the provisional metrics of a valid evaluation pending
        review and requires no other active linked job. FAIL keeps provisional
        metrics visible and never makes them official. Use finish() to replace a
        running review and cancel() to stop work.
        """
        if status not in TERMINAL_EXPERIMENT_STATUSES:
            raise ExperimentActionRejectedError("Final experiment status must be SUCCESS or FAIL.")
        return self._finalize(experiment_id, status)

    async def finish(self, experiment_id: str, *, actor_run_id: str | None = None) -> Experiment:
        """Promote the evaluation's provisional metrics and mark the experiment successful.

        With ``actor_run_id``, the experiment's current judge run applies its one
        lifecycle action and keeps running. Without it, the manager finishes
        after a valid evaluation and any running review is stopped as superseded.
        """
        async with self._lock(experiment_id):
            current = self.get(experiment_id)
            if actor_run_id is not None:
                self._require_judge_actor(current, actor_run_id)
                return self._finalize(
                    experiment_id, ExperimentStatus.SUCCESS,
                    actor_run_id=actor_run_id,
                    judge_action=_judge_action(actor_run_id, "finish_experiment", "finished"),
                )
            report = self.read_artifact(current.report_md_path) if current.report_md_path is not None else None
            if current.status is ExperimentStatus.SUCCESS and report:
                return current
            # Check the evidence before stopping a review so a rejected finish leaves it running.
            self._require_report(current)
            self._validate_evaluation(current, exclude_run_id=current.current_run_id)
            await self._stop_judge_runs(experiment_id)
            return self._finalize(experiment_id, ExperimentStatus.SUCCESS)

    def _finalize(
        self,
        experiment_id: str,
        status: ExperimentStatus,
        *,
        actor_run_id: str | None = None,
        judge_action: JudgeAction | None = None,
    ) -> Experiment:
        """Save a terminal status, its metrics, and an optional judge action in one write."""
        current = self.get(experiment_id)
        if current.report_md_path is None:
            raise ExperimentActionRejectedError("Experiment has no report path.")
        report = (self.read_artifact(current.report_md_path) or "").strip()
        if current.status in TERMINAL_EXPERIMENT_STATUSES and current.status is status and report:
            return current
        if status not in ALLOWED_TRANSITIONS[current.status]:
            raise InvalidExperimentTransitionError(experiment_id, current.status, status)
        if not report:
            raise ExperimentActionRejectedError("Final experiment report must not be empty.")
        metrics: dict[str, float] = {}
        provisional_metrics = dict(current.provisional_metrics)
        if status is ExperimentStatus.SUCCESS:
            metrics = self._validate_evaluation(current, exclude_run_id=actor_run_id)
            provisional_metrics = {}
        changes: dict[str, object] = {
            "metrics": metrics,
            "provisional_metrics": provisional_metrics,
            "status": status,
            "block": None,
            "current_run_id": None,
        }
        if judge_action is not None:
            changes["judge_action"] = judge_action
        validated = self._save(current, changes)
        self._publish(ExperimentResultsChanged(validated.to_dict()))
        self._publish_status_change(current, validated)
        _LOGGER.info(
            "Finalized experiment %s from %s with status %s.",
            validated.id,
            current.status.value,
            validated.status.value,
        )
        return validated

    async def pause(self, experiment_id: str) -> Experiment:
        """Stop active experiment work and return the experiment to draft."""
        async with self._lock(experiment_id):
            self.get(experiment_id)
            await self._stop_active_jobs(experiment_id)
            current = self.get(experiment_id)
            if (
                current.status is ExperimentStatus.DRAFT
                and current.block is None
                and current.current_run_id is None
            ):
                return current
            paused = self._save(current, {"status": ExperimentStatus.DRAFT, "block": None, "current_run_id": None})
            if not self._publish_status_change(current, paused):
                self._publish(ExperimentUpdated(paused.to_dict()))
            _LOGGER.info("Paused experiment %s from %s.", paused.id, current.status.value)
            return paused

    async def restart(self, experiment_id: str) -> Experiment:
        """Stop linked work and return a non-draft experiment to a clean draft in a new generation."""
        async with self._lock(experiment_id):
            current = self.get(experiment_id)
            if current.status is ExperimentStatus.DRAFT:
                raise ExperimentActionRejectedError("Experiment is already a draft.")

            # Serialize with dispatch so a new worker cannot start while the old
            # jobs are stopping and their current evaluation is being cleared.
            await self._stop_active_jobs(experiment_id)

            current = self.get(experiment_id)
            restarted = self._save(current, {
                "status": ExperimentStatus.DRAFT,
                "metrics": {},
                "provisional_metrics": {},
                "evaluation": None,
                "generation": current.generation + 1,
                "current_run_id": None,
                "block": None,
                "evaluation_send_backs": 0,
                "review_send_backs": 0,
                "judge_reruns": 0,
                "judge_action": None,
            })
            self._publish(ExperimentResultsChanged(restarted.to_dict()))
            self._publish_status_change(current, restarted)
            _LOGGER.info("Restarted experiment %s from %s.", restarted.id, current.status.value)
            return restarted

    async def cancel(
        self,
        experiment_id: str,
        *,
        reason: str | None = None,
        actor_run_id: str | None = None,
    ) -> Experiment:
        """Stop active experiment work and finish the experiment as failed.

        A user cancellation replaces the report with a cancellation notice. A
        judge cancellation keeps the developer's report, writing a notice only
        when the report is empty, and never stops the judge's own run.
        """
        if reason is not None and not reason.strip():
            raise ExperimentActionRejectedError("A cancellation reason must not be blank.")
        async with self._lock(experiment_id):
            current = self.get(experiment_id)
            judge_action = None
            if actor_run_id is not None:
                self._require_judge_actor(current, actor_run_id)
                judge_action = _judge_action(actor_run_id, "cancel_experiment", "cancelled")
            await self._stop_active_jobs(experiment_id, exclude_run_id=actor_run_id)
            if current.status is ExperimentStatus.FAIL:
                return current
            if current.report_md_path is None:
                raise ExperimentActionRejectedError("Experiment has no report path.")
            report = self.artifact_path(current.report_md_path)
            if actor_run_id is None:
                report.write_text(_report_text(_CANCELLATION_REPORT, reason), encoding="utf-8")
            elif not self.read_artifact(current.report_md_path):
                report.write_text(_report_text(_JUDGE_CANCELLATION_REPORT, reason), encoding="utf-8")
            if reason is not None:
                author = _JUDGE_ROLE if actor_run_id is not None else "user"
                self.add_message(experiment_id, f"Experiment cancelled: {reason.strip()}", author=author)
            return self._finalize(experiment_id, ExperimentStatus.FAIL, judge_action=judge_action)

    async def block(self, experiment_id: str, reason: str, *, actor_run_id: str | None = None) -> Experiment:
        """Stop automatic progression until a retry or another manual action.

        The judge's current run blocks its own review once. A manager blocks
        the current Develop, Evaluate, or Judge stage; a retry dispatches that
        stage's role again.
        """
        if not reason.strip():
            raise ExperimentActionRejectedError("A block reason must not be blank.")
        async with self._lock(experiment_id):
            current = self.get(experiment_id)
            if actor_run_id is not None:
                self._require_judge_actor(current, actor_run_id)
                return self._set_block(
                    experiment_id, ExperimentStatus.JUDGE, reason.strip(), _JUDGE_ROLE,
                    judge_action=_judge_action(actor_run_id, "block_experiment", "blocked"),
                )
            role = _STAGE_ROLES.get(current.status)
            if role is None:
                raise ExperimentActionRejectedError(
                    f"Only experiments in Develop, Evaluate, or Judge can be blocked; "
                    f"experiment {experiment_id} is {current.status.value}."
                )
            return self._set_block(experiment_id, current.status, reason.strip(), role)

    async def retry(
        self, experiment_id: str, *, expected_block_created_at: datetime | None = None,
    ) -> SubagentJob:
        """Clear a block and dispatch the role that its stage needs.

        An interrupted developer run continues on its thread; other developer
        retries resume the developer's session with the conversation. A Judge
        retry starts a new review with a fresh action allowance. With
        ``expected_block_created_at``, the retry applies only to that block and
        is rejected when the experiment has been blocked again since. When the
        new run cannot start, the block's reason is replaced with the failure
        and the error is raised.
        """
        async with self._lock(experiment_id):
            experiment = self.get(experiment_id)
            block = experiment.block
            if block is None:
                raise ExperimentActionRejectedError(f"Experiment {experiment_id} is not blocked.")
            if expected_block_created_at is not None and block.created_at != expected_block_created_at:
                raise ExperimentActionRejectedError(
                    f"The block of experiment {experiment_id} changed; review the current block before retrying."
                )
            await self._stop_judge_runs(experiment_id)
            _LOGGER.info("Retrying the %s stage of experiment %s.", block.stage.value, experiment_id)
            try:
                if block.retry_role == _JUDGE_ROLE:
                    try:
                        return await self._dispatch_judge(experiment_id)
                    except SubagentRunStoppedError as exc:
                        raise ExperimentActionRejectedError(_REVIEW_STOPPED_BEFORE_START) from exc
                if block.retry_role == _DEVELOPER_ROLE:
                    interrupted = self._interrupted_developer_run(experiment)
                    if interrupted is not None:
                        return await self._continue_locked(experiment_id, interrupted, None)
                return await self._dispatch_worker(experiment_id, block.retry_role)
            except (ExperimentActionRejectedError, SubagentServiceClosingError, SubagentThreadBusyError):
                raise
            except Exception as exc:
                _LOGGER.warning("The retry of experiment %s could not start.", experiment_id, exc_info=True)
                # Show the new failure instead of the reason the retry was meant to resolve.
                self._set_block(
                    experiment_id, block.stage,
                    f"The retry could not start a new {block.retry_role} run: {_error_text(exc)}", block.retry_role,
                )
                raise

    async def dispatch(
        self,
        experiment_id: str,
        subagent: ExperimentSubagent,
        *,
        message: str | None = None,
        thread_id: str | None = None,
        message_id: str | None = None,
        message_author: str = "user",
        actor_run_id: str | None = None,
    ) -> SubagentJob:
        """Dispatch the experiment conversation and update the worker's column.

        A manual dispatch stops a running review as superseded and clears a
        block. With ``actor_run_id``, the current judge run sends the experiment
        back to the developer with its message as feedback. Once the review
        send-backs are used, that call instead finishes the experiment as
        failed and returns the judge's own job.
        """
        if subagent not in _SUBAGENT_STATUSES:
            raise ExperimentActionRejectedError(f"Unknown experiment subagent: {subagent}.")
        if subagent == _EVALUATOR_ROLE and thread_id is not None:
            raise ExperimentActionRejectedError("Evaluator dispatch cannot resume a thread.")
        if message is not None and not message.strip():
            raise ExperimentActionRejectedError("A conversation message must not be blank.")
        if actor_run_id is not None:
            if subagent != _DEVELOPER_ROLE:
                raise ExperimentActionRejectedError("A judge can only dispatch the developer.")
            if message is None:
                raise ExperimentActionRejectedError("A judge send-back requires a message for the developer.")
        async with self._lock(experiment_id):
            stored = self._registry.get(experiment_id)
            if stored is None:
                raise ExperimentNotFoundError(experiment_id)
            experiment = self._normalize_paths(stored)
            if actor_run_id is not None and message is not None:
                return await self._send_back_review(
                    experiment, actor_run_id, message, thread_id=thread_id, message_id=message_id,
                )
            subagents = self._require_subagents()
            if message_id is not None:
                previous = subagents.list_jobs(launch_metadata={
                    EXPERIMENT_ID_METADATA_KEY: experiment_id, CONVERSATION_MESSAGE_ID_METADATA_KEY: message_id,
                })
                if previous:
                    latest = max(previous, key=lambda job: job.created_at)
                    if latest.subagent != subagent:
                        raise ExperimentActionRejectedError("This message already dispatched a different worker.")
                    if message is not None:
                        self.add_message(experiment_id, message, message_id=message_id, author=message_author)
                    if latest.status not in {
                        SubagentJobStatus.CANCELLED, SubagentJobStatus.FAIL, SubagentJobStatus.INTERRUPTED,
                    }:
                        return latest
            self._check_dispatch(experiment, subagent)
            # Manual work replaces a running review.
            return await self._replace_review(experiment_id, lambda: self._dispatch_worker(
                experiment_id, subagent,
                message=message, message_author=message_author,
                thread_id=thread_id, message_id=message_id,
            ))

    async def _send_back_review(
        self,
        experiment: Experiment,
        actor_run_id: str,
        feedback: str,
        *,
        thread_id: str | None,
        message_id: str | None,
    ) -> SubagentJob:
        """Apply the judge's send-back, or fail the experiment once the send-backs are used."""
        self._require_judge_actor(experiment, actor_run_id)
        if experiment.review_send_backs >= REVIEW_SEND_BACK_LIMIT:
            self.add_message(experiment.id, feedback, message_id=message_id, author=_JUDGE_ROLE)
            self._fail(
                experiment.id,
                _REVIEW_LIMIT_REASON.format(limit=REVIEW_SEND_BACK_LIMIT, feedback=feedback.strip()),
                judge_action=_judge_action(actor_run_id, "dispatch_experiment", "failed"),
            )
            return self._require_subagents().get_job(actor_run_id)
        return await self._dispatch_worker(
            experiment.id, _DEVELOPER_ROLE,
            message=feedback, message_author=_JUDGE_ROLE, thread_id=thread_id, message_id=message_id,
            changes={
                "review_send_backs": experiment.review_send_backs + 1,
                "judge_action": _judge_action(actor_run_id, "dispatch_experiment", "sent_back"),
            },
        )

    async def continue_job(
        self,
        experiment_id: str,
        run_id: str,
        message: str,
    ) -> SubagentJob:
        """Continue an interrupted experiment job and retain its role in job history."""
        async with self._lock(experiment_id):
            self.get(experiment_id)
            subagents = self._require_subagents()
            try:
                original = subagents.get_job(run_id)
            except KeyError as exc:
                raise ValueError(f"Subagent job {run_id} is not linked to experiment {experiment_id}.") from exc
            if original.launch_metadata.get(EXPERIMENT_ID_METADATA_KEY) != experiment_id:
                raise ValueError(f"Subagent job {run_id} is not linked to experiment {experiment_id}.")
            if any(
                job.run_id != run_id and _job_role(job) != _JUDGE_ROLE for job in self._alive_jobs(experiment_id)
            ):
                raise ExperimentActionRejectedError("Stop or finish active experiment work before continuing a job.")

            role = original.experiment_role
            if role == _EVALUATOR_ROLE:
                raise ExperimentActionRejectedError(
                    "Evaluation processes cannot be continued; dispatch a new evaluation attempt."
                )
            if role == _JUDGE_ROLE:
                raise ExperimentActionRejectedError(
                    "Judge reviews cannot be continued; retry the Judge stage to start a new review."
                )
            # Reject a run that cannot be continued before stopping a review for it.
            if original.status is not SubagentJobStatus.INTERRUPTED:
                raise ExperimentActionRejectedError(
                    f"Only interrupted jobs can be continued. Job {run_id} has status {original.status.value}."
                )
            if original.resolution_run_id is not None:
                raise ExperimentActionRejectedError(
                    f"Subagent job {run_id} was already continued by {original.resolution_run_id}."
                )
            if original.thread_id is None:
                raise ExperimentActionRejectedError(f"Interrupted subagent job {run_id} has no thread ID.")
            return await self._replace_review(
                experiment_id, lambda: self._continue_locked(experiment_id, original, message),
            )

    ## LIVE STEERING

    async def steer(self, run_id: str, *, content: str, message_id: str) -> SteeringDelivery:
        """Record a user message in a run's experiment conversation, then deliver it to the running agent.

        The conversation message keeps ``message_id``, the ID that the run's
        delivery record uses, so a later resume of the same thread does not
        replay a message the agent accepted; a message that was not delivered
        reaches the next run with the rest of the conversation. Nothing is
        recorded when the run cannot accept steering at the time of the
        request. A repeated message ID returns the existing delivery without
        sending again. No lifecycle lock is held while the agent answers. The
        message names the run's role as its recipient, so other roles see
        that it was sent to that agent.

        Raises ``SubagentSteeringError`` when the run cannot accept steering,
        for example because it is the evaluation process or has ended. When
        the run ended after the message was recorded, the error says that the
        message stays in the conversation for the next run.
        """
        _require_text(message_id, "Steering requires a message ID.")
        _require_text(content, "Steering requires a nonblank message.")
        subagents = self._require_subagents()
        job = subagents.get_job(run_id)
        experiment_id = _linked_experiment_id(job)
        experiment = self.get(experiment_id)
        existing = next((delivery for delivery in job.steering if delivery.message_id == message_id), None)
        if existing is not None:
            if existing.content != content:
                raise ExperimentActionRejectedError("Message ID already belongs to a different message.")
            return existing
        capability = subagents.steering_status(run_id)
        if not capability.supported:
            reason = capability.reason or "The run cannot accept live steering."
            if any(message.id == message_id for message in experiment.messages):
                # An earlier attempt with this ID recorded the message before the run ended.
                reason = f"{reason} {_STEERING_SAVED_NOTE}"
            raise SubagentSteeringError(reason)
        role = _job_role(job)
        recipient = role if isinstance(role, str) and role else job.subagent
        self.add_message(experiment_id, content, message_id=message_id, recipient=recipient)
        try:
            return await subagents.steer(run_id, message_id=message_id, content=content)
        except SubagentSteeringError as exc:
            # The run ended or lost steering after the message was recorded.
            raise SubagentSteeringError(f"{exc} {_STEERING_SAVED_NOTE}") from exc

    async def stop_and_send(self, run_id: str, *, content: str, message_id: str) -> SubagentJob:
        """Stop the current developer or judge run as superseded and send the message to a new run of its role.

        This is the explicit alternative to live steering. The stopped run's
        end never blocks or advances the experiment. A developer resumes its
        thread with the message. A judge is replaced by a new review with a
        fresh action allowance, which is not the automatic rerun, and only
        while the stopped judge has not applied a lifecycle action. The
        evaluation process cannot receive messages. A repeated request returns
        the run that the first one started. When the new run cannot start, the
        stage is blocked for a retry and the error is raised.
        """
        _require_text(message_id, "Stop and send requires a message ID.")
        _require_text(content, "Stop and send requires a nonblank message.")
        subagents = self._require_subagents()
        experiment_id = _linked_experiment_id(subagents.get_job(run_id))
        async with self._lock(experiment_id):
            experiment = self.get(experiment_id)
            job = subagents.get_job(run_id)
            persisted_role = _job_role(job)
            role: ExperimentStageRole
            if persisted_role == _EVALUATOR_ROLE:
                raise ExperimentActionRejectedError(
                    "The evaluation process cannot receive messages; stop it and dispatch a new evaluation."
                )
            if persisted_role == _DEVELOPER_ROLE:
                role = "developer"
            elif persisted_role == _JUDGE_ROLE:
                role = "judge"
            else:
                raise ExperimentActionRejectedError(f"Run {run_id} is not a developer or judge run.")
            if (replacement := self._stop_and_send_replacement(experiment_id, job, message_id)) is not None:
                return replacement
            if job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
                raise ExperimentActionRejectedError(f"Run {run_id} is not running.")
            if experiment.current_run_id != run_id:
                raise ExperimentActionRejectedError(
                    f"Run {run_id} is not the current run of experiment {experiment_id}."
                )
            action = experiment.judge_action
            if role == _JUDGE_ROLE and action is not None and action.run_id == run_id:
                raise ExperimentActionRejectedError(
                    f"Judge run {run_id} already applied {action.tool}; a review that acted is not replaced."
                )
            if role == _DEVELOPER_ROLE:
                # Reject a developer dispatch that would fail before stopping the run it replaces.
                self._check_dispatch(experiment, _DEVELOPER_ROLE)
            # Record the message first so a conflicting message ID never stops the run.
            self.add_message(experiment_id, content, message_id=message_id, recipient=role)
            _LOGGER.info("Stopping %s run %s of experiment %s to send a message.", role, run_id, experiment_id)
            await subagents.stop_run(run_id, superseded=True)
            try:
                if role == _JUDGE_ROLE:
                    return await self._dispatch_judge(experiment_id, message_id=message_id)
                return await self._dispatch_worker(
                    experiment_id, _DEVELOPER_ROLE, message=content, message_id=message_id, message_recipient=role,
                )
            except SubagentRunStoppedError as exc:
                # Another action stopped the new review before its session started and owns the stage now.
                raise ExperimentActionRejectedError(_REVIEW_STOPPED_BEFORE_START) from exc
            except BaseException as exc:
                # Includes a cancelled request: the stopped run must not leave the stage without a run or a block.
                _LOGGER.warning(
                    "Stop and send could not start a new %s run for %s.", role, experiment_id, exc_info=True,
                )
                # The stopped run is superseded and never advances the stage; let a retry start it.
                self._set_block(
                    experiment_id, _ROLE_STATUSES[role],
                    f"Stop and send stopped run {run_id}, but the new {role} run could not start: "
                    f"{_error_text(exc)}",
                    role,
                )
                raise

    async def _replace_review(
        self, experiment_id: str, start: Callable[[], Awaitable[SubagentJob]],
    ) -> SubagentJob:
        """Stop running reviews for a manual action, blocking Judge when the action's own run does not start.

        A stopped review is superseded and never drives progression, so a
        failure, including a cancelled request, would otherwise leave the
        experiment in Judge with nothing running and nothing to retry.
        """
        stopped = await self._stop_judge_runs(experiment_id)
        try:
            return await start()
        except BaseException as exc:
            current = self.get(experiment_id)
            if current.block is None and current.current_run_id in stopped:
                _LOGGER.warning(
                    "A manual action stopped the review of experiment %s but its run did not start.",
                    experiment_id, exc_info=True,
                )
                self._set_block(
                    experiment_id, ExperimentStatus.JUDGE,
                    f"A manual action stopped the judge review, but its own run could not start: {_error_text(exc)}",
                    _JUDGE_ROLE,
                )
            raise

    def _stop_and_send_replacement(
        self, experiment_id: str, stopped: SubagentJob, message_id: str,
    ) -> SubagentJob | None:
        """Return the run that an earlier stop and send of this run and message started."""
        if not stopped.superseded:
            return None
        jobs = self._require_subagents().list_jobs(launch_metadata={
            EXPERIMENT_ID_METADATA_KEY: experiment_id, CONVERSATION_MESSAGE_ID_METADATA_KEY: message_id,
        })
        return max(
            (
                job for job in jobs
                if job.subagent == stopped.subagent
                and job.run_id != stopped.run_id
                and job.created_at >= stopped.created_at
            ),
            key=lambda job: job.created_at,
            default=None,
        )

    ## DISPATCH INTERNALS (callers hold the experiment's dispatch lock)

    async def _dispatch_worker(
        self,
        experiment_id: str,
        subagent: str,
        *,
        message: str | None = None,
        message_author: str = "user",
        thread_id: str | None = None,
        message_id: str | None = None,
        message_recipient: str | None = None,
        changes: dict[str, object] | None = None,
    ) -> SubagentJob:
        """Dispatch a developer or evaluator and record it as the experiment's current run."""
        stored = self._registry.get(experiment_id)
        if stored is None:
            raise ExperimentNotFoundError(experiment_id)
        experiment = self._normalize_paths(stored)
        self._check_dispatch(experiment, subagent)
        subagents = self._require_subagents()
        metadata: dict[str, object] = {EXPERIMENT_GENERATION_METADATA_KEY: experiment.generation}
        messages = self.get_messages(experiment_id)
        if message is not None:
            self.add_message(
                experiment_id, message, message_id=message_id, author=message_author, recipient=message_recipient,
            )
            messages = self.get(experiment_id).messages
        if message_id is not None:
            metadata[CONVERSATION_MESSAGE_ID_METADATA_KEY] = message_id
        try:
            job = await subagents.dispatch(
                subagent,
                messages=messages,
                experiment_id=experiment_id,
                run_dir=stored.run_dir_path,
                src_dir=stored.src_dir_path,
                report_path=stored.report_md_path,
                plan_path=stored.plan_md_path,
                thread_id=thread_id,
                launch_metadata=metadata,
            )
        except ValueError as exc:
            raise ExperimentActionRejectedError(str(exc)) from exc

        await self._record_dispatch(experiment_id, job, _ROLE_STATUSES[subagent], changes)
        _LOGGER.info("Dispatched %s job %s for experiment %s.", subagent, job.run_id, experiment_id)
        return job

    async def _dispatch_judge(
        self,
        experiment_id: str,
        *,
        provisional_metrics: dict[str, float] | None = None,
        changes: dict[str, object] | None = None,
        message_id: str | None = None,
        rerun: bool = False,
    ) -> SubagentJob:
        """Start a judge review of the current evaluation with a fresh action allowance.

        ``message_id`` links the review to the user message that started it;
        ``rerun`` marks Arena's automatic rerun of a review that took no action.
        """
        stored = self._registry.get(experiment_id)
        if stored is None:
            raise ExperimentNotFoundError(experiment_id)
        experiment = self._normalize_paths(stored)
        spec = experiment.evaluation
        if spec is None or stored.run_dir_path is None or stored.report_md_path is None:
            raise ExperimentActionRejectedError("A judge review requires a completed evaluation and report path.")
        try:
            evaluation_job = self._completed_evaluation_job(experiment)
            metrics = self._receipt_metrics(experiment, evaluation_job)
        except ValueError as exc:
            raise ExperimentActionRejectedError(f"Invalid evaluation evidence: {exc}") from exc
        if provisional_metrics is None:
            if metrics != experiment.provisional_metrics:
                raise ExperimentActionRejectedError(
                    "Provisional metrics no longer match the evaluation result; dispatch a new evaluation."
                )
        elif metrics != provisional_metrics:
            raise ExperimentActionRejectedError("Provisional metrics must match the evaluation result.")
        result_path = self._evaluation_result_path(evaluation_job)
        assignment = build_judge_assignment(
            workspace_root=self._repo_root,
            experiment_id=experiment_id,
            plan_path=experiment.plan_md_path,
            report_path=experiment.report_md_path,
            src_dir=experiment.src_dir_path,
            run_dir=experiment.run_dir_path,
            evaluation_run_id=evaluation_job.run_id,
            evaluation_request_id=spec.request_id,
            evaluation_result_path=result_path,
            evaluation_log_path=spec.log_path,
            provisional_metrics=metrics,
            remaining_send_backs=REVIEW_SEND_BACK_LIMIT - experiment.review_send_backs,
        )
        metadata: dict[str, object] = {
            EXPERIMENT_JOB_ROLE_METADATA_KEY: _JUDGE_ROLE,
            EXPERIMENT_GENERATION_METADATA_KEY: experiment.generation,
            EVALUATION_REQUEST_ID_METADATA_KEY: spec.request_id,
            EVALUATION_RUN_ID_METADATA_KEY: evaluation_job.run_id,
            EVALUATION_LOG_PATH_METADATA_KEY: spec.log_path.as_posix(),
        }
        if result_path is not None:
            metadata[EVALUATION_RESULT_PATH_METADATA_KEY] = result_path.as_posix()
        if message_id is not None:
            metadata[CONVERSATION_MESSAGE_ID_METADATA_KEY] = message_id
        if rerun:
            metadata[JUDGE_RERUN_METADATA_KEY] = True
        try:
            job = await self._require_subagents().dispatch(
                JUDGE_SUBAGENT,
                assignment,
                messages=self.get_messages(experiment_id),
                experiment_id=experiment_id,
                run_dir=stored.run_dir_path,
                src_dir=stored.src_dir_path,
                report_path=stored.report_md_path,
                plan_path=stored.plan_md_path,
                launch_metadata=metadata,
            )
        except KeyError as exc:
            raise ExperimentActionRejectedError("No judge subagent is configured.") from exc
        except ValueError as exc:
            raise ExperimentActionRejectedError(str(exc)) from exc
        await self._record_dispatch(
            experiment_id, job, ExperimentStatus.JUDGE, {**(changes or {}), "provisional_metrics": metrics},
        )
        _LOGGER.info("Dispatched judge job %s for experiment %s.", job.run_id, experiment_id)
        return job

    async def _continue_locked(
        self,
        experiment_id: str,
        original: SubagentJob,
        message: str | None,
    ) -> SubagentJob:
        """Continue an interrupted developer run on its thread as the current run."""
        experiment = self.get(experiment_id)
        subagents = self._require_subagents()
        paths = {
            "run_dir": experiment.run_dir_path,
            "src_dir": experiment.src_dir_path,
            "report_path": experiment.report_md_path,
            "plan_path": experiment.plan_md_path,
        }
        self.get_messages(experiment_id)
        if message is not None:
            self.add_message(experiment_id, message)
        job = await subagents.continue_interrupted_job(
            original.run_id,
            messages=self.get(experiment_id).messages,
            launch_metadata={
                EXPERIMENT_ID_METADATA_KEY: experiment_id,
                EXPERIMENT_GENERATION_METADATA_KEY: experiment.generation,
                **{name: path.as_posix() for name, path in paths.items() if path is not None},
            },
        )
        if original.experiment_role == _DEVELOPER_ROLE:
            await self._record_dispatch(experiment_id, job, ExperimentStatus.DEVELOP)
        return job

    async def _record_dispatch(
        self,
        experiment_id: str,
        job: SubagentJob,
        status: ExperimentStatus,
        changes: dict[str, object] | None = None,
    ) -> Experiment:
        """Save the accepted worker's column, evidence, and current run together."""
        # Dispatch has scheduled the worker without yielding. Persist its board
        # state in one write before the event loop can start execution.
        try:
            experiment = self.get(experiment_id)
            evaluation = experiment.evaluation
            if status is ExperimentStatus.EVALUATE:
                evaluation = EvaluationRequest.model_validate_json(job.prompt)
            elif status is ExperimentStatus.DEVELOP:
                evaluation = None
            reviewing = status is ExperimentStatus.JUDGE
            updated = self._save(experiment, {
                "status": status,
                "evaluation": evaluation,
                # New development or evaluation replaces both metric sets; a review keeps them.
                "metrics": experiment.metrics if reviewing else {},
                "provisional_metrics": experiment.provisional_metrics if reviewing else {},
                "block": None,
                "current_run_id": job.run_id,
                **(changes or {}),
            })
        except Exception:
            # Stop accepted work when its experiment update could not be saved.
            await self._stop_thread(job)
            raise
        self._publish(ExperimentResultsChanged(updated.to_dict()))
        self._publish_status_change(experiment, updated)
        return updated

    def _check_dispatch(self, experiment: Experiment, subagent: str) -> None:
        """Reject dispatches that overlap work able to change the candidate or its evidence.

        Judge runs are read-only; manual actions stop them, and a judge that is
        no longer the current run cannot act.
        """
        active_jobs = [job for job in self._alive_jobs(experiment.id) if _job_role(job) != _JUDGE_ROLE]
        if subagent == _EVALUATOR_ROLE:
            if experiment.status is ExperimentStatus.DRAFT:
                raise InvalidExperimentTransitionError(experiment.id, experiment.status, ExperimentStatus.EVALUATE)
            if active_jobs:
                raise ExperimentActionRejectedError("Stop or finish active experiment work before evaluation.")
            thread_id = self._developer_thread_id(experiment.id)
            if thread_id is not None and self._require_subagents().has_unowned_turn(_DEVELOPER_ROLE, thread_id):
                raise ExperimentActionRejectedError(
                    f"The developer agent is running a turn that Arena did not start on thread {thread_id}; "
                    "stop the developer thread with stop_subagent before evaluation."
                )
        elif any(_job_role(job) == _EVALUATOR_ROLE for job in active_jobs):
            raise ExperimentActionRejectedError("Stop or finish the active evaluation before development.")
        if experiment.run_dir_path is None or experiment.report_md_path is None:
            raise ExperimentActionRejectedError("Experiment must have run and report paths before dispatch.")

    def _developer_thread_id(self, experiment_id: str) -> str | None:
        """Return the thread of the experiment's latest developer run, if it has one."""
        developers = [
            job for job in self._require_subagents().list_jobs(launch_metadata={
                EXPERIMENT_ID_METADATA_KEY: experiment_id, EXPERIMENT_JOB_ROLE_METADATA_KEY: _DEVELOPER_ROLE,
            })
            if job.thread_id is not None
        ]
        latest = max(developers, key=lambda job: job.created_at, default=None)
        return None if latest is None else latest.thread_id

    ## STATE HELPERS

    def _set_block(
        self,
        experiment_id: str,
        stage: ExperimentStatus,
        reason: str,
        retry_role: ExperimentStageRole,
        *,
        judge_action: JudgeAction | None = None,
        provisional_metrics: dict[str, float] | None = None,
    ) -> Experiment:
        """Move to a blocked stage that waits for a retry or another manual action."""
        current = self.get(experiment_id)
        changes: dict[str, object] = {
            "status": stage,
            "block": ExperimentBlock(stage=stage, reason=_excerpt(reason), retry_role=retry_role),
        }
        if judge_action is not None:
            changes["judge_action"] = judge_action
        if provisional_metrics is not None:
            changes["provisional_metrics"] = provisional_metrics
        blocked = self._save(current, changes)
        if provisional_metrics is not None:
            self._publish(ExperimentResultsChanged(blocked.to_dict()))
        if not self._publish_status_change(current, blocked):
            self._publish(ExperimentUpdated(blocked.to_dict()))
        self._publish(ExperimentBlocked(blocked.to_dict()))
        _LOGGER.warning("Blocked experiment %s at %s: %s", experiment_id, stage.value, reason)
        return blocked

    def _fail(self, experiment_id: str, reason: str, *, judge_action: JudgeAction | None = None) -> Experiment:
        """Finish as failed with a recorded reason, keeping a developer report that exists."""
        experiment = self.get(experiment_id)
        self.add_message(experiment_id, reason, author=ARENA_MESSAGE_AUTHOR)
        if experiment.report_md_path is not None and not self.read_artifact(experiment.report_md_path):
            self.artifact_path(experiment.report_md_path).write_text(
                _report_text(_FAILURE_REPORT, reason), encoding="utf-8",
            )
        _LOGGER.warning("Failing experiment %s: %s", experiment_id, reason)
        return self._finalize(experiment_id, ExperimentStatus.FAIL, judge_action=judge_action)

    def _require_judge_actor(self, experiment: Experiment, actor_run_id: str) -> None:
        """Allow one lifecycle action from the experiment's current, running judge review."""
        action = experiment.judge_action
        if action is not None and action.run_id == actor_run_id:
            raise ExperimentActionRejectedError(
                f"Judge run {actor_run_id} already applied {action.tool}; a review applies one lifecycle action."
            )
        if experiment.status is not ExperimentStatus.JUDGE or experiment.current_run_id != actor_run_id:
            raise ExperimentActionRejectedError(
                f"Judge run {actor_run_id} is not the current review of experiment {experiment.id}."
            )
        if experiment.block is not None:
            raise ExperimentActionRejectedError(f"Experiment {experiment.id} is blocked: {experiment.block.reason}")
        try:
            job = self._require_subagents().get_job(actor_run_id)
        except KeyError:
            raise ExperimentActionRejectedError(f"Judge run {actor_run_id} does not exist.") from None
        if job.launch_metadata.get(EXPERIMENT_ID_METADATA_KEY) != experiment.id or _job_role(job) != _JUDGE_ROLE:
            raise ExperimentActionRejectedError(f"Run {actor_run_id} is not a judge review of {experiment.id}.")
        if job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
            raise ExperimentActionRejectedError(f"Judge run {actor_run_id} has already ended.")

    def _require_report(self, experiment: Experiment) -> str:
        """Return the non-empty persisted report required to finish an experiment."""
        if experiment.report_md_path is None:
            raise ExperimentActionRejectedError("Experiment has no report path.")
        report = self.read_artifact(experiment.report_md_path)
        if not report:
            raise ExperimentActionRejectedError("Final experiment report must not be empty.")
        return report

    def _validate_evaluation(self, experiment: Experiment, *, exclude_run_id: str | None = None) -> dict[str, float]:
        """Return the provisional metrics after checking them against the completed evaluation."""
        spec = experiment.evaluation
        if experiment.status is not ExperimentStatus.JUDGE or spec is None:
            raise ExperimentActionRejectedError(
                "Successful experiments require a valid evaluation pending review."
            )
        try:
            if self._subagents is None:
                raise ValueError("Evaluation completion requires the owning job service.")
            active_jobs = [
                job for job in self._alive_jobs(experiment.id)
                if job.run_id != exclude_run_id
                # A judge that is no longer the current run is read-only and cannot act.
                and (_job_role(job) != _JUDGE_ROLE or job.run_id == experiment.current_run_id)
            ]
            if active_jobs:
                raise ValueError("Finish or stop active experiment jobs before finalization.")
            metrics = self._receipt_metrics(experiment, self._completed_evaluation_job(experiment))
            if metrics != experiment.provisional_metrics:
                raise ValueError("Provisional metrics must match the evaluation worker's result.")
        except ValueError as exc:
            raise ExperimentActionRejectedError(f"Invalid evaluation evidence: {exc}") from exc
        return metrics

    def _completed_evaluation_job(self, experiment: Experiment) -> SubagentJob:
        """Return the successful evaluator job for the current evaluation request."""
        spec = experiment.evaluation
        if spec is None:
            raise ValueError("The experiment has no current evaluation request.")
        jobs = self._require_subagents().list_jobs(launch_metadata={
            EXPERIMENT_ID_METADATA_KEY: experiment.id,
            EVALUATION_REQUEST_ID_METADATA_KEY: spec.request_id,
        })
        completed = next((
            job for job in jobs
            if job.subagent == _EVALUATOR_ROLE
            and _job_role(job) == _EVALUATOR_ROLE
            and job.status is SubagentJobStatus.DONE
        ), None)
        if completed is None:
            raise ValueError("Evaluation runner must finish successfully before finalization.")
        return completed

    def _receipt_metrics(self, experiment: Experiment, job: SubagentJob) -> dict[str, float]:
        """Validate a completed evaluation result and return its catalog metrics."""
        spec = experiment.evaluation
        if spec is None:
            raise ValueError("The experiment has no current evaluation request.")
        if job.launch_metadata.get(EVALUATION_REQUEST_ID_METADATA_KEY) != spec.request_id:
            raise ValueError("The completed evaluation belongs to another request.")
        try:
            receipt = EvaluationResult.model_validate_json(job.response or "")
        except ValidationError as exc:
            raise ValueError(f"the result is not a complete evaluation receipt ({_validation_summary(exc)})") from exc
        if receipt.request_id != spec.request_id:
            raise ValueError("Evaluation result belongs to another request.")
        return self._catalog_metrics(receipt.metrics)

    def _catalog_metrics(self, values: dict[str, MetricValue]) -> dict[str, float]:
        """Keep configured metrics, requiring each one and its bounds; other result keys are ignored."""
        missing = [definition.key for definition in self._metric_definitions if definition.key not in values]
        if missing:
            raise ValueError(f"The evaluation result is missing configured metrics: {', '.join(missing)}")
        for definition in self._metric_definitions:
            value = values[definition.key]
            if definition.minimum is not None and value < definition.minimum:
                raise ValueError(f"Metric {definition.key} must be >= {definition.minimum:g}")
            if definition.maximum is not None and value > definition.maximum:
                raise ValueError(f"Metric {definition.key} must be <= {definition.maximum:g}")
        return {definition.key: values[definition.key] for definition in self._metric_definitions}

    def _evaluation_result_path(self, job: SubagentJob) -> Path | None:
        """Return the result file named by an evaluation response when it is inside the project."""
        try:
            payload = json.loads(job.response or "")
        except ValueError:
            return None
        value = payload.get("result_path") if isinstance(payload, dict) else None
        if not isinstance(value, str) or not value.strip():
            return None
        try:
            return self.artifact_path(value).relative_to(self._repo_root)
        except ValueError:
            return None

    def _interrupted_developer_run(self, experiment: Experiment) -> SubagentJob | None:
        """Return the current developer run when it was interrupted and not yet continued."""
        if experiment.current_run_id is None:
            return None
        try:
            job = self._require_subagents().get_job(experiment.current_run_id)
        except KeyError:
            return None
        if (
            _job_role(job) == _DEVELOPER_ROLE
            and job.status is SubagentJobStatus.INTERRUPTED
            and job.resolution_run_id is None
            and job.thread_id is not None
        ):
            return job
        return None

    def _save(self, current: Experiment, changes: dict[str, object]) -> Experiment:
        """Validate and persist one state change in a single registry write."""
        updated = Experiment.model_validate({**current.model_dump(), **changes, "updated_at": datetime.now(UTC)})
        self._registry.save(updated)
        return updated

    def _publish_status_change(self, previous: Experiment, updated: Experiment) -> bool:
        """Publish a status transition and report whether the status changed."""
        if previous.status is updated.status:
            return False
        payload = updated.to_dict()
        payload["previous_status"] = previous.status.value
        self._publish(ExperimentStatusChanged(payload))
        return True

    def _publish(
        self,
        event: ExperimentCreated
        | ExperimentDeleted
        | ExperimentUpdated
        | ExperimentStatusChanged
        | ExperimentResultsChanged
        | ExperimentBlocked,
    ) -> None:
        """Publish an experiment event when the service has an event bus."""
        if self._event_bus is not None:
            event.publish(self._event_bus)

    def _require_subagents(self) -> SubagentService:
        """Return the configured subagent service or raise a clear error."""
        if self._subagents is None:
            raise RuntimeError("Experiment subagent integration is not configured.")
        return self._subagents

    def _lock(self, experiment_id: str) -> asyncio.Lock:
        """Return the lock that serializes one experiment's lifecycle changes."""
        return self._dispatch_locks.setdefault(experiment_id, asyncio.Lock())

    def _alive_jobs(self, experiment_id: str) -> list[SubagentJob]:
        """Return linked jobs that have not reached a terminal status."""
        return self._require_subagents().list_jobs(
            alive_only=True,
            launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id},
        )

    async def _stop_active_jobs(self, experiment_id: str, *, exclude_run_id: str | None = None) -> None:
        """Stop every active run linked to an experiment, except an acting judge's own run."""
        jobs = self._alive_jobs(experiment_id)
        excluded = {job.thread_id for job in jobs if job.run_id == exclude_run_id and job.thread_id is not None}
        stopped: set[tuple[str, str]] = set()
        for job in sorted(jobs, key=lambda job: (job.subagent, job.thread_id or "")):
            if job.run_id == exclude_run_id:
                continue
            if _job_role(job) == _JUDGE_ROLE:
                # Each review owns its session; one still starting has no thread yet.
                await self._stop_thread(job)
                continue
            if job.thread_id is None or job.thread_id in excluded or (job.subagent, job.thread_id) in stopped:
                continue
            stopped.add((job.subagent, job.thread_id))
            await self._stop_thread(job)

    async def _stop_judge_runs(self, experiment_id: str) -> set[str]:
        """Stop running reviews as superseded before a manual action replaces them; return their run IDs."""
        stopped: set[str] = set()
        for job in self._alive_jobs(experiment_id):
            if _job_role(job) == _JUDGE_ROLE:
                _LOGGER.info("Stopping judge run %s for experiment %s as superseded.", job.run_id, experiment_id)
                await self._stop_thread(job)
                stopped.add(job.run_id)
        return stopped

    async def _stop_thread(self, job: SubagentJob) -> None:
        """Stop one job; Arena records the judge runs it stops as superseded.

        A judge run is stopped by run ID, including one whose session is still
        starting and has no thread yet; its dispatch then reports the stop.
        """
        subagents = self._require_subagents()
        if _job_role(job) == _JUDGE_ROLE:
            await subagents.stop_run(job.run_id, superseded=True)
        elif job.thread_id is not None:
            await subagents.stop_thread(job.subagent, job.thread_id)


def _job_role(job: SubagentJob) -> object:
    """Return a job's persisted experiment role without rejecting legacy metadata."""
    return job.launch_metadata.get(EXPERIMENT_JOB_ROLE_METADATA_KEY)


def _linked_experiment_id(job: SubagentJob) -> str:
    """Return the experiment a run belongs to, rejecting runs outside any experiment."""
    experiment_id = job.launch_metadata.get(EXPERIMENT_ID_METADATA_KEY)
    if not isinstance(experiment_id, str) or not experiment_id:
        raise ExperimentActionRejectedError(f"Subagent run {job.run_id} is not linked to an experiment.")
    return experiment_id


def _require_text(value: str, message: str) -> None:
    """Reject a blank required request value."""
    if not value.strip():
        raise ValueError(message)


def _judge_action(run_id: str, tool: JudgeLifecycleTool, outcome: JudgeActionOutcome) -> JudgeAction:
    """Record the lifecycle tool a judge run applied and what it did."""
    return JudgeAction(run_id=run_id, tool=tool, outcome=outcome)


def _ended_reason(job: SubagentJob) -> str:
    """Describe why a run ended without completing its stage."""
    role = _job_role(job)
    label = {_DEVELOPER_ROLE: "developer", _EVALUATOR_ROLE: "evaluation", _JUDGE_ROLE: "judge"}.get(
        role if isinstance(role, str) else "", job.subagent,
    )
    outcome = {
        SubagentJobStatus.FAIL: "failed",
        SubagentJobStatus.CANCELLED: "was cancelled",
        SubagentJobStatus.INTERRUPTED: "was interrupted",
    }.get(job.status, "ended")
    detail = _excerpt(job.response or "")
    return f"The {label} run {outcome}." + (f" {detail}" if detail else "")


def _error_text(error: BaseException) -> str:
    """Describe why a run could not start, including a cancelled request."""
    if isinstance(error, asyncio.CancelledError):
        return "the request was cancelled before the run started."
    return str(error) or type(error).__name__


def _excerpt(text: str, limit: int = _MAX_REASON_CHARS) -> str:
    """Bound recorded diagnostics, keeping the end where errors usually appear."""
    text = text.strip()
    if len(text) <= limit:
        return text
    return "..." + text[-(limit - 3):]


def _report_text(heading: str, reason: str | None) -> str:
    """Render a lifecycle notice for an empty or replaced report."""
    return f"{heading}\n\nReason: {reason.strip()}\n" if reason and reason.strip() else f"{heading}\n"


def _validation_summary(error: ValidationError) -> str:
    """Summarize result validation errors without echoing large inputs."""
    details = []
    for item in error.errors()[:3]:
        location = ".".join(str(part) for part in item["loc"]) or "result"
        details.append(f"{location}: {item['msg']}")
    return "; ".join(details)


def _log_progression_failure(task: asyncio.Task[None]) -> None:
    """Log an unexpected failure in scheduled progression."""
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        _LOGGER.error("Experiment progression failed.", exc_info=(type(error), error, error.__traceback__))


def _evaluation_message(status: SubagentJobStatus, output: str) -> str:
    """Present process output in chat without changing the saved result payload."""
    headings = {
        SubagentJobStatus.DONE: "The evaluation completed successfully:",
        SubagentJobStatus.CANCELLED: "The evaluation was cancelled:",
        SubagentJobStatus.INTERRUPTED: "The evaluation was interrupted:",
    }
    heading = headings.get(status, "The evaluation failed:")
    language = "text"
    if status is SubagentJobStatus.DONE:
        try:
            output = json.dumps(json.loads(output), indent=2, ensure_ascii=False)
            language = "json"
        except ValueError:
            # Process success does not guarantee a valid evaluation payload.
            # Preserve unexpected stdout for diagnosis; finalization validates it.
            pass
    output = output.strip() or "No output was captured."
    # Runner output can contain Markdown fences. Keep it inside the code block.
    fence = "```"
    while fence in output:
        fence += "`"
    return f"{heading}\n\n{fence}{language}\n{output}\n{fence}"
