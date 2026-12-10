# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experiment records and the stage pipeline that advances them.

Every board column is a stage in ``STAGES``. An agent stage runs its
configured subagent; when the experiment's current run ends, one completion
handler applies the stage's rule. ``move`` is the only way to change columns.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Coroutine
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from typing_extensions import override

from ...config import EXPERIMENT_STORE, REPO_ROOT, ExperimentConfig, MetricCatalog, MetricDefinition
from ...helpers import bound_message, resolve_project_path
from ..eventbus import ApplicationService, AssistantEvent, EventBus
from ..registry import Registry
from ..subagents import ConversationMessage
from ..subagents.events import JobCancelled, JobEnd
from ..subagents.models import (
    TERMINAL_SUBAGENT_JOB_STATUSES,
    EvaluationRequest,
    SteeringResult,
    SteeringStatus,
    SubagentJob,
    SubagentJobStatus,
)
from .errors import (
    ExperimentActionRejectedError,
    ExperimentNotFoundError,
    ExperimentParentRequiredError,
    ExperimentServiceUnavailableError,
)
from .events import (
    ExperimentBlocked,
    ExperimentCreated,
    ExperimentDeleted,
    ExperimentResultsChanged,
    ExperimentStatusChanged,
    ExperimentUpdated,
)
from .models import STAGES, Experiment, ExperimentBlock, ExperimentStatus, ExperimentStatusDetail

if TYPE_CHECKING:
    from ..subagents.service import SubagentService

EXPERIMENT_ID_METADATA_KEY = "experiment_id"
EXPERIMENT_STAGE_METADATA_KEY = "experiment_stage"
ARENA_AUTHOR = "arena"
RETURN_LIMIT = 3
RERUN_LIMIT = 1
_LOGGER = logging.getLogger(__name__)


class ExperimentService(ApplicationService):
    """Manage experiment records and move them through the stage table."""

    service_name: ClassVar[str] = "experiments"
    event_sub_topic_glob: ClassVar[str | None] = "subagents.job-*"

    def __init__(
        self,
        *,
        registry: Registry[Experiment],
        subagents: SubagentService,
        repo_root: Path = REPO_ROOT,
        metric_catalog: MetricCatalog | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        super().__init__(event_bus=event_bus)
        self._registry: Registry[Experiment] = registry
        self._subagents: SubagentService = subagents
        self._repo_root: Path = repo_root.expanduser().resolve()
        self._metric_catalog: MetricCatalog = (metric_catalog or MetricCatalog()).model_copy(deep=True)
        self._locks: dict[str, asyncio.Lock] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._unanswered: set[str] = set()
        self._progressing: bool = False

    @classmethod
    @override
    def from_config(
        cls,
        *,
        subagents: SubagentService,
        experiment_config: ExperimentConfig | None = None,
        registry_path: Path | str | None = None,
        repo_root: Path = REPO_ROOT,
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

    ## RECORDS AND CONVERSATIONS

    def create(
        self,
        *,
        name: str,
        slug: str,
        parent_id: str | None = None,
    ) -> Experiment:
        """Create a draft experiment and its standard artifact paths."""
        # Every experiment after the first needs a parent that exists.
        if parent_id is None and self.list_all():
            raise ExperimentParentRequiredError()
        if parent_id is not None:
            self.get(parent_id)

        # The slug names the experiment's folders, so it must be one plain path segment.
        slug_path = Path(slug)
        if not slug or slug_path.is_absolute() or len(slug_path.parts) != 1 or slug in {".", ".."}:
            raise ValueError("Experiment slug must be one non-empty relative path segment.")

        # Lay out the source, plan, run, and report paths inside the project.
        root = self._repo_root
        src_dir_path = resolve_project_path(root, root / "src" / slug)
        plan_md_path = resolve_project_path(root, root / "plans" / f"{slug}.md")
        run_dir_path = resolve_project_path(root, root / "runs" / slug)
        report_md_path = resolve_project_path(root, src_dir_path / "README.md")

        # Refuse a slug whose paths already exist, so no earlier work is overwritten.
        artifact_paths = (src_dir_path, plan_md_path, run_dir_path, report_md_path)
        existing_paths = [path for path in artifact_paths if path.exists()]
        if existing_paths:
            paths = ", ".join(str(path) for path in existing_paths)
            raise FileExistsError(f"Experiment slug {slug!r} is not unique; artifact paths already exist: {paths}")

        # Create the folders and the empty plan and report.
        src_dir_path.mkdir(parents=True)
        run_dir_path.mkdir(parents=True)
        plan_md_path.parent.mkdir(parents=True, exist_ok=True)
        plan_md_path.touch()
        report_md_path.touch()

        # Save the draft record with project-relative paths and announce it.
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

    def read_artifact(self, path: Path) -> str | None:
        """Read a report or plan after checking its project boundary."""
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
    ) -> ConversationMessage:
        """Append a public message once, preserving its exact text and author."""
        if not content.strip():
            raise ExperimentActionRejectedError("A conversation message must not be blank.")
        experiment = self.get(experiment_id)
        if message_id is not None:
            for existing in experiment.messages:
                if existing.id == message_id:
                    if (existing.author, existing.content, existing.run_id) != (author, content, run_id):
                        raise ExperimentActionRejectedError("Message ID already belongs to a different message.")
                    return existing
        message = ConversationMessage.model_validate({
            "author": author,
            "content": content,
            "run_id": run_id,
            **({"id": message_id} if message_id is not None else {}),
            **({"created_at": created_at} if created_at is not None else {}),
        })
        experiment.messages.append(message)
        experiment.messages.sort(key=lambda entry: entry.created_at)
        experiment.updated_at = datetime.now(UTC)
        self._registry.save(experiment)
        self._publish(ExperimentUpdated(experiment.to_dict()))
        return message

    async def send_message(
        self, experiment_id: str, content: str, *, message_id: str | None = None,
    ) -> ConversationMessage:
        """Record a user message, steer the current run with it, or start the stage's follow-up to answer it.

        The message always joins the conversation, so every agent also reads
        it with its history on its next run, even one that took it live.
        Steering is best effort and never repeated. The target is the run that
        is current when the message arrives, read before any await, so the
        message never reaches a run that started later. A repeated message ID,
        a move or block that holds the experiment's lock (it is replacing or
        ending the run, and the next run reads the message from its history),
        a run that has ended or has not started its turn, and an agent that
        cannot be steered leave the message in the conversation only.
        Nothing is cancelled or moved. A delivery that failed, is
        unconfirmed, or started an unexpected turn adds an Arena notice; an
        accepted or unsupported one adds none. Without a current run, a stage
        that names a ``follow_up`` entry starts it to answer the message, and
        starts it again when that run ends if a later message did not reach
        it. No other stage dispatches anything.
        """
        repeated = message_id is not None and any(m.id == message_id for m in self.get(experiment_id).messages)
        message = self.add_message(experiment_id, content, message_id=message_id)
        if repeated or self._lock(experiment_id).locked():
            return message
        job = self._current_job(self.get(experiment_id))
        if job is None:
            await self._answer(experiment_id)
            return message
        if job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
            self._unanswered.add(experiment_id)
            return message
        result = await self._subagents.steer_run(job.run_id, bound_message(content))
        if result.status is not SteeringStatus.INJECTED:
            self._unanswered.add(experiment_id)
        if (notice := _steering_notice(job.subagent, result)) is not None:
            self._note(experiment_id, notice, note_id=f"steering:{message.id}")
        return message

    def get_messages(self, experiment_id: str) -> list[ConversationMessage]:
        """Return the experiment's conversation."""
        return self.get(experiment_id).messages

    def _record_worker_message(self, experiment_id: str, job: SubagentJob) -> None:
        """Record a worker's final response once as a conversation message."""
        message_id = f"worker:{job.run_id}"
        if any(message.id == message_id for message in self.get(experiment_id).messages):
            return
        content = job.response
        if job.subagent == STAGES[ExperimentStatus.EVALUATE].subagent:
            content = _evaluation_message(job.status, content or "")
        if content is not None and content.strip():
            self.add_message(
                experiment_id, content, message_id=message_id,
                author=job.subagent, run_id=job.run_id, created_at=job.finished_at or job.updated_at,
            )

    def get(self, experiment_id: str) -> Experiment:
        """Return an experiment by id."""
        experiment = self._registry.get(experiment_id)
        if experiment is None:
            raise ExperimentNotFoundError(experiment_id)
        return experiment

    def delete(self, experiment_id: str) -> Experiment:
        """Remove an idle experiment record while preserving all artifacts."""
        experiment = self.get(experiment_id)
        active_jobs = self._subagents.list_jobs(
            alive_only=True,
            launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id},
        )
        if active_jobs:
            run_ids = ", ".join(sorted(job.run_id for job in active_jobs))
            raise ExperimentActionRejectedError(
                f"Cannot delete experiment {experiment_id} while jobs are active: {run_ids}."
            )
        self._registry.delete(experiment_id)
        self._publish(ExperimentDeleted(experiment.to_dict()))
        _LOGGER.info("Deleted experiment record %s without removing artifacts.", experiment_id)
        return experiment

    def list_all(self) -> list[Experiment]:
        """Return all experiments."""
        return self._registry.list_all()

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
        _LOGGER.info("Updated experiment %s metadata.", experiment_id)
        return self._save(experiment_id, name=next_name, parent_id=next_parent_id)

    def list_statuses(self) -> list[ExperimentStatusDetail]:
        """Return ordered lifecycle status metadata."""
        return experiment_statuses()

    def list_metric_definitions(self) -> list[MetricDefinition]:
        """Return detached metric definitions in configured display order."""
        return [
            metric.model_copy(deep=True)
            for metric in sorted(self._metric_catalog.metrics, key=lambda metric: metric.display_order)
        ]

    ## STAGE PIPELINE

    @property
    def progression_enabled(self) -> bool:
        """Return whether moves are accepted and ended runs advance their experiments."""
        return self._progressing

    def start_progression(self) -> None:
        """Accept moves and apply stage rules when current runs end."""
        self._progressing = True

    def stop_progression(self) -> None:
        """Stop starting work; the next startup scan continues where this left off."""
        self._progressing = False

    def scan(self) -> None:
        """Handle current runs that ended while stopped and start agent stages left without a run."""
        for experiment in self._registry.list_all():
            # Record the final responses of runs that ended while Arena was stopped.
            jobs = self._subagents.list_jobs(launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment.id})
            for job in sorted(jobs, key=lambda job: job.finished_at or job.updated_at):
                if job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
                    self._record_worker_message(experiment.id, job)

            # Apply the rule of a current run that ended, or start a stage that has no run.
            if experiment.current_run_id is not None:
                self._spawn(self._complete(experiment.id, experiment.current_run_id))
            elif experiment.block is None and STAGES[experiment.status].subagent is not None:
                self._spawn(self._start(experiment.id))

    @override
    async def stop_all(self) -> None:
        """Stop progression and cancel the scan's pending work."""
        self.stop_progression()
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    @override
    async def handle_events(self, event: AssistantEvent) -> None:
        """Record an ended run's final response, then advance its experiment."""
        if not isinstance(event, (JobEnd, JobCancelled)):
            return
        job = self._subagents.get_job(str(event.payload["run_id"]))
        experiment_id = str(job.launch_metadata[EXPERIMENT_ID_METADATA_KEY])
        if self._registry.get(experiment_id) is None:
            # The experiment was deleted after its run started.
            return
        self._record_worker_message(experiment_id, job)
        await self._complete(experiment_id, job.run_id)

    async def move(
        self,
        experiment_id: str,
        column: ExperimentStatus,
        *,
        message: str | None = None,
        message_id: str | None = None,
        actor_run_id: str | None = None,
    ) -> tuple[Experiment, SubagentJob | None]:
        """Stop the experiment's work, move it to a column, and start the column's subagent.

        Moving into the experiment's own column retries it; a run that cannot
        start blocks it. ``actor_run_id`` is the agent run that moves the
        experiment; it must be the current run, and its move to Develop counts
        as an automatic return. A follow-up run can move the experiment only
        to Develop, for work the user asked for, which uses no return. A
        repeated ``message_id`` returns the current state without moving again.
        """
        if message is not None and not message.strip():
            raise ExperimentActionRejectedError("A conversation message must not be blank.")
        async with self._lock(experiment_id):
            if not self._progressing:
                raise ExperimentServiceUnavailableError("Arena is starting or shutting down; move it later.")
            experiment = self.get(experiment_id)
            author = self._author(experiment, actor_run_id)
            follow_up = actor_run_id is not None and STAGES[experiment.status].subagent is None
            if follow_up and column is not ExperimentStatus.DEVELOP:
                raise ExperimentActionRejectedError(
                    f"A follow-up can only send experiment {experiment_id} to Develop; "
                    f"it cannot move it to {column.value.title()}."
                )
            if message is not None and message_id is not None and any(
                entry.id == message_id for entry in experiment.messages
            ):
                self.add_message(experiment_id, message, message_id=message_id, author=author, run_id=actor_run_id)
                return experiment, self._current_job(experiment)
            if (reason := _unmet_requirement(experiment, column)) is not None:
                raise ExperimentActionRejectedError(reason)
            await self._stop_work(experiment_id, keep=actor_run_id)
            if message is not None:
                self.add_message(experiment_id, message, message_id=message_id, author=author, run_id=actor_run_id)
            return_reason = None
            if actor_run_id is not None and not follow_up and column is ExperimentStatus.DEVELOP:
                return_reason = f"The {author} sent the experiment back to Develop with the feedback above."
            _LOGGER.info("Moving experiment %s from %s to %s.", experiment_id, experiment.status.value, column.value)
            return await self._enter(experiment_id, column, return_reason=return_reason)

    async def block(self, experiment_id: str, reason: str, *, actor_run_id: str | None = None) -> Experiment:
        """Stop the experiment's work and hold its agent stage until someone moves it."""
        if not reason.strip():
            raise ExperimentActionRejectedError("A block reason must not be blank.")
        async with self._lock(experiment_id):
            experiment = self.get(experiment_id)
            self._author(experiment, actor_run_id)
            if STAGES[experiment.status].subagent is None:
                raise ExperimentActionRejectedError(
                    f"Only Develop, Evaluate, or Judge can be blocked; experiment {experiment_id} "
                    f"is in {experiment.status.value}."
                )
            await self._stop_work(experiment_id, keep=actor_run_id)
            return self._block(experiment_id, reason)

    async def _complete(self, experiment_id: str, run_id: str) -> None:
        """Apply the current stage's rule once the experiment's current run has ended."""
        async with self._lock(experiment_id):
            experiment = self._registry.get(experiment_id)
            if not self._progressing or experiment is None or experiment.current_run_id != run_id:
                return
            job = self._subagents.get_job(run_id)
            stage = STAGES[experiment.status]
            status = job.status
            # A rule interrupted before its stage change was saved is applied again at the next
            # startup; the ended run names its note, so the note is added once.
            note_id = f"arena:{run_id}"
            if stage.subagent is None:
                if status is SubagentJobStatus.INTERRUPTED:
                    self._note(
                        experiment_id,
                        f"An Arena restart interrupted the {job.subagent}'s answer, so Arena started it again.",
                        note_id=note_id,
                    )
                    await self._enter(experiment_id, experiment.status, follow_up=True)
                    return
                if status is not SubagentJobStatus.DONE:
                    self._note(
                        experiment_id,
                        f"The {job.subagent} run {run_id} ended with status {status} before it answered.",
                        note_id=note_id,
                    )
                self._save(experiment_id, current_run_id=None)
                if experiment_id in self._unanswered:
                    await self._enter(experiment_id, experiment.status, follow_up=True)
                return
            if status is SubagentJobStatus.INTERRUPTED:
                # Only a restart interrupts a run, which says nothing about its work.
                self._note(
                    experiment_id, f"An Arena restart interrupted the {stage.subagent} run, so Arena reran it.",
                    note_id=note_id,
                )
                await self._enter(experiment_id, experiment.status)
                return
            if status is SubagentJobStatus.CANCELLED:
                self._block(experiment_id, f"The {stage.subagent} run {run_id} was stopped.")
                return
            failure: str | None = f"The {stage.subagent} run {run_id} ended with status {status}."
            if cause := _first_line(job.response):
                # A failed run's response says why, for example that its session could not start.
                failure = f"The {stage.subagent} run {run_id} ended with status {status}: {cause}"
            if status is SubagentJobStatus.DONE:
                failure = self._record_result(experiment_id, job)
            if failure is None and stage.on_success is not None:
                failure = _unmet_requirement(self.get(experiment_id), stage.on_success)
            if failure is None and stage.on_success is not None:
                await self._enter(experiment_id, stage.on_success)
            elif failure is None and experiment.reruns < RERUN_LIMIT:
                # The agent stage waits for its agent's own move; this run made none.
                self._note(
                    experiment_id,
                    f"The {stage.subagent} ended without moving or blocking the experiment, so Arena started it again.",
                    note_id=note_id,
                )
                await self._enter(experiment_id, experiment.status, reruns=experiment.reruns + 1)
            elif failure is None:
                self._block(
                    experiment_id, f"The {stage.subagent} ended again without moving or blocking the experiment.",
                )
            elif stage.on_failure is not None:
                await self._enter(experiment_id, stage.on_failure, return_reason=failure, note_id=note_id)
            else:
                self._block(experiment_id, failure)

    async def _start(self, experiment_id: str) -> None:
        """Start an agent stage that has neither a current run nor a block."""
        async with self._lock(experiment_id):
            experiment = self._registry.get(experiment_id)
            if (
                self._progressing and experiment is not None and experiment.current_run_id is None
                and experiment.block is None and STAGES[experiment.status].subagent is not None
            ):
                await self._enter(experiment_id, experiment.status)

    async def _answer(self, experiment_id: str) -> None:
        """Start the follow-up of a stage that has no run, to answer the user's latest message."""
        async with self._lock(experiment_id):
            experiment = self._registry.get(experiment_id)
            if (
                self._progressing and experiment is not None and experiment.current_run_id is None
                and STAGES[experiment.status].follow_up is not None
            ):
                await self._enter(experiment_id, experiment.status, follow_up=True)

    async def _enter(
        self,
        experiment_id: str,
        target: ExperimentStatus,
        *,
        follow_up: bool = False,
        return_reason: str | None = None,
        note_id: str | None = None,
        **counters: object,
    ) -> tuple[Experiment, SubagentJob | None]:
        """Put an experiment in a stage and start the stage's subagent; the caller holds its lock.

        ``follow_up`` starts the stage's follow-up entry instead, to answer a
        message. ``counters`` are saved with the stage change, and ``note_id``
        names the return note. A readiness check or dispatch refusal blocks the
        stage, or only adds an Arena notice when it is a follow-up; a run whose
        session cannot start fails like any other run. During shutdown the
        stage is saved without a run, and the next startup scan starts it.
        """
        self._unanswered.discard(experiment_id)
        experiment = self.get(experiment_id)
        stage = STAGES[target]
        subagent = stage.follow_up if follow_up else stage.subagent
        changes: dict[str, object] = {**counters, "status": target, "block": None, "current_run_id": None}
        if stage.resets_counters:
            changes.update(returns=0, reruns=0)
        if stage.clears_results:
            changes.update(metrics={}, evaluation=None)
        if return_reason is not None:
            if experiment.returns >= RETURN_LIMIT:
                self._note(
                    experiment_id,
                    f"{return_reason} Arena failed the experiment because its {RETURN_LIMIT} automatic "
                    f"returns to {target.value.title()} in this experiment run are used up.",
                    note_id=note_id,
                )
                return self._save(experiment_id, status=ExperimentStatus.FAIL, block=None, current_run_id=None), None
            changes["returns"] = experiment.returns + 1
            self._note(
                experiment_id,
                f"{return_reason} Arena returned the experiment to {target.value.title()} "
                f"(automatic return {experiment.returns + 1} of {RETURN_LIMIT}).",
                note_id=note_id,
            )
        if subagent is None:
            return self._save(experiment_id, **changes), None

        subagents = self._subagents
        try:
            await subagents.ensure_ready(stage.subagent)
            if not self._progressing:
                # Shutdown can begin while the execution environment is checked.
                return self._save(experiment_id, **changes), None
            # Every agent stage receives the same inputs, with absolute paths for isolated sessions.
            metadata: dict[str, object] = {
                EXPERIMENT_STAGE_METADATA_KEY: target.value,
                "project_root": self._repo_root.as_posix(),
            }
            if experiment.evaluation is not None:
                metadata["evaluation_result_path"] = self.artifact_path(experiment.evaluation.response_path).as_posix()
            job = subagents.dispatch(
                subagent,
                messages=self.get_messages(experiment_id),
                experiment_id=experiment_id,
                run_dir=self.artifact_path(experiment.run_dir_path),
                src_dir=self.artifact_path(experiment.src_dir_path),
                report_path=self.artifact_path(experiment.report_md_path),
                plan_path=self.artifact_path(experiment.plan_md_path),
                launch_metadata=metadata,
                session=stage.session,
            )
        except Exception as error:
            if not self._progressing:
                # Shutdown is not the stage's fault; the next startup scan starts the stage.
                return self._save(experiment_id, **changes), None
            _LOGGER.warning("Unable to start the %s run for experiment %s: %s", subagent, experiment_id, error)
            reason = f"The {subagent} run could not start: {error}"
            if follow_up:
                self._note(experiment_id, reason)
                return self._save(experiment_id, **changes), None
            return self._block(experiment_id, reason, **changes), None
        # Dispatch returns before the run starts, so the run cannot end before
        # its experiment names it as the current run.
        try:
            return self._save(experiment_id, **{**changes, "current_run_id": job.run_id}), job
        except Exception:
            await subagents.stop_run(job.run_id)
            raise

    def _record_result(self, experiment_id: str, job: SubagentJob) -> str | None:
        """Record a successful run's catalog metrics; return why its result was rejected."""
        if job.metrics is None:
            return None
        try:
            metrics = self._metric_catalog.validate_reported(job.metrics)
            self._save(experiment_id, metrics=metrics, evaluation=EvaluationRequest.model_validate_json(job.prompt))
        except ValueError as error:
            return f"The {job.subagent} result was rejected: {error}"
        return None

    def _block(self, experiment_id: str, reason: str, **changes: object) -> Experiment:
        """Apply any other changes and hold the experiment in its stage until someone moves it."""
        status = changes.get("status")
        stage = status if isinstance(status, ExperimentStatus) else self.get(experiment_id).status
        self._note(experiment_id, f"Blocked in {stage.value.title()}: {reason}")
        _LOGGER.info("Blocked experiment %s in %s: %s", experiment_id, stage.value, reason)
        block = ExperimentBlock(stage=stage, reason=reason)
        return self._save(experiment_id, **{**changes, "current_run_id": None, "block": block})

    def _author(self, experiment: Experiment, actor_run_id: str | None) -> str:
        """Return who acts on the experiment; an acting run must still be its current run."""
        if actor_run_id is None:
            return "user"
        if experiment.current_run_id != actor_run_id:
            raise ExperimentActionRejectedError(
                f"Run {actor_run_id} is not the current run of experiment {experiment.id}, "
                "so it can no longer move or block it."
            )
        return self._subagents.get_job(actor_run_id).subagent

    def _current_job(self, experiment: Experiment) -> SubagentJob | None:
        """Return the experiment's current run, if it has one."""
        if experiment.current_run_id is None:
            return None
        return self._subagents.get_job(experiment.current_run_id)

    async def _stop_work(self, experiment_id: str, *, keep: str | None = None) -> None:
        """Stop every live run linked to the experiment except the acting one."""
        subagents = self._subagents
        for job in subagents.list_jobs(alive_only=True, launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id}):
            if job.run_id != keep:
                await subagents.stop_run(job.run_id)

    def _note(self, experiment_id: str, content: str, *, note_id: str | None = None) -> None:
        """Add an Arena notice to the experiment conversation, once per ``note_id``."""
        self.add_message(experiment_id, content, message_id=note_id, author=ARENA_AUTHOR)

    def _save(self, experiment_id: str, **changes: object) -> Experiment:
        """Apply changes to the latest record and publish what changed."""
        current = self.get(experiment_id)
        updated = Experiment.model_validate({**current.model_dump(), **changes, "updated_at": datetime.now(UTC)})
        self._registry.save(updated)
        payload = updated.to_dict()
        if updated.status is not current.status:
            self._publish(ExperimentStatusChanged({**payload, "previous_status": current.status.value}))
        else:
            self._publish(ExperimentUpdated(payload))
        if (updated.metrics, updated.evaluation) != (current.metrics, current.evaluation):
            self._publish(ExperimentResultsChanged(payload))
        if updated.block is not None and updated.block != current.block:
            self._publish(ExperimentBlocked(payload))
        return updated

    def _lock(self, experiment_id: str) -> asyncio.Lock:
        """Return the lock that serializes moves and completions for one experiment."""
        return self._locks.setdefault(experiment_id, asyncio.Lock())

    def _spawn(self, coroutine: Coroutine[object, object, None]) -> None:
        """Run background completion handling and log its failure."""
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        task.add_done_callback(_log_failure)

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



def experiment_statuses() -> list[ExperimentStatusDetail]:
    """Return the board's columns in stage order, with their labels and descriptions."""
    return [
        ExperimentStatusDetail(
            status=status,
            label=status.value.title(),
            description=stage.description,
            subagent=stage.subagent,
            follow_up=stage.follow_up,
            requires_evaluation=stage.requires_evaluation,
            clears_results=stage.clears_results,
            resets_counters=stage.resets_counters,
            terminal=stage.terminal,
            tone=stage.tone,
        )
        for status, stage in STAGES.items()
    ]


def _unmet_requirement(experiment: Experiment, target: ExperimentStatus) -> str | None:
    """Return why the experiment cannot enter a stage, if it cannot."""
    if STAGES[target].requires_evaluation and experiment.evaluation is None:
        return f"Moving to {target.value.title()} requires metrics from this experiment run's evaluation."
    return None


def _first_line(text: str | None) -> str:
    """Return the first non-blank line of a run's response, or an empty string."""
    return next((line.strip() for line in (text or "").splitlines() if line.strip()), "")


def _log_failure(task: asyncio.Task[None]) -> None:
    """Log an unexpected completion-handler failure."""
    if not task.cancelled() and (error := task.exception()) is not None:
        _LOGGER.error("Experiment completion handling failed.", exc_info=error)


def _steering_notice(role: str, result: SteeringResult) -> str | None:
    """Explain a live message that did not reach its run, or return ``None`` when there is nothing to tell.

    The notice joins the conversation that agents read, so it speaks of the
    user in the third person and says what the agent will do with the message.
    """
    later = f"The {role} reads it from this conversation if it runs again."
    parts: tuple[str, ...]
    match result.status:
        case SteeringStatus.NOT_DELIVERED:
            parts = (f"The user's message was not delivered to the {role}'s run.", result.detail, later)
        case SteeringStatus.UNCONFIRMED:
            parts = (
                f"The user's message may not have reached the {role}'s run, and Arena did not send it again.",
                result.detail, later,
            )
        case SteeringStatus.PROTOCOL_MISMATCH:
            parts = (
                f"The user's message made the {role}'s agent start a turn that Arena does not track instead of "
                "steering the running one.",
                "Arena sends this agent no more live messages until it reconnects.",
            )
        case _:
            return None
    return " ".join(part for part in parts if part)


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
            # Preserve unexpected stdout for diagnosis.
            pass
    output = output.strip() or "No output was captured."
    # Runner output can contain Markdown fences. Keep it inside the code block.
    fence = "```"
    while fence in output:
        fence += "`"
    return f"{heading}\n\n{fence}{language}\n{output}\n{fence}"
