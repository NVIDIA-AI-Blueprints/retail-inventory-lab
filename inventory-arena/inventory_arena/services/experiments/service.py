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
from collections.abc import Coroutine, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from typing_extensions import override

from ...config import EXPERIMENT_STORE, REPO_ROOT, ExperimentConfig, MetricCatalog, MetricDefinition
from ...helpers import resolve_project_path
from ..eventbus import ApplicationService, AssistantEvent, EventBus
from ..registry import Registry
from ..subagents.backends.evaluation.contract import EvaluationRequest
from ..subagents.events import JobCancelled, JobEnd
from ..subagents.models import TERMINAL_SUBAGENT_JOB_STATUSES, SubagentJob, SubagentJobStatus
from .conversation import ConversationMessage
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
from .models import Experiment, ExperimentBlock, ExperimentStatus, ExperimentStatusDetail

if TYPE_CHECKING:
    from ..subagents.service import SubagentService

EXPERIMENT_ID_METADATA_KEY = "experiment_id"
EXPERIMENT_STAGE_METADATA_KEY = "experiment_stage"
ARENA_AUTHOR = "arena"
RETURN_LIMIT = 3
JUDGE_RERUN_LIMIT = 1
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Stage:
    """One board column and the rules the engine applies to it.

    ``subagent`` names the ``subagents`` configuration entry the stage runs. A
    successful run moves the experiment to ``on_success``; without one, the
    agent must move the experiment itself. A failed run blocks the stage, or
    returns the experiment to Develop when ``returns_on_failure`` is set.
    Entering a stage that ``clears_results`` discards this run's evaluation.
    """

    subagent: str | None = None
    on_success: ExperimentStatus | None = None
    returns_on_failure: bool = False
    clears_results: bool = False
    requires_evaluation: bool = False
    starts_run: bool = False
    terminal: bool = False


STAGES: dict[ExperimentStatus, Stage] = {
    ExperimentStatus.DRAFT: Stage(clears_results=True, starts_run=True),
    ExperimentStatus.DEVELOP: Stage("developer", on_success=ExperimentStatus.EVALUATE, clears_results=True),
    ExperimentStatus.EVALUATE: Stage(
        "evaluator", on_success=ExperimentStatus.JUDGE, returns_on_failure=True, clears_results=True,
    ),
    ExperimentStatus.JUDGE: Stage("judge", requires_evaluation=True),
    ExperimentStatus.SUCCESS: Stage(terminal=True),
    ExperimentStatus.FAIL: Stage(terminal=True),
}


class ExperimentService(ApplicationService):
    """Manage experiment records and move them through the stage table."""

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
        self._locks: dict[str, asyncio.Lock] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._progressing: bool = False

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

    def get_messages(self, experiment_id: str) -> list[ConversationMessage]:
        """Return the conversation, recovering any unrecorded worker finals."""
        self.get(experiment_id)
        if self._subagents is not None:
            jobs = self._subagents.list_jobs(launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id})
            for job in sorted(jobs, key=lambda job: job.finished_at or job.updated_at):
                if job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
                    self._record_worker_message(experiment_id, job)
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
        active_jobs = self._require_subagents().list_jobs(
            alive_only=True,
            launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id},
        )
        if active_jobs:
            run_ids = ", ".join(sorted(job.run_id for job in active_jobs))
            raise ExperimentActionRejectedError(
                f"Cannot delete experiment {experiment_id} while jobs are active: {run_ids}."
            )
        if not self._registry.delete(experiment_id):
            raise ExperimentNotFoundError(experiment_id)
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
        return self._save(experiment_id)

    def list_statuses(self) -> list[ExperimentStatusDetail]:
        """Return ordered lifecycle status metadata."""
        return [
            ExperimentStatusDetail(
                status=status,
                label=status.value.title(),
                description=status.description,
                terminal=stage.terminal,
                tone=status.tone,
            )
            for status, stage in STAGES.items()
        ]

    def list_metric_definitions(self) -> list[MetricDefinition]:
        """Return detached metric definitions in configured display order."""
        return [
            metric.model_copy(deep=True)
            for metric in sorted(self._metric_definitions, key=lambda metric: metric.display_order)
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
        """Record a linked run's final response, then advance its experiment."""
        if not isinstance(event, (JobEnd, JobCancelled)) or self._subagents is None:
            return
        metadata = event.payload.get("launch_metadata")
        experiment_id = metadata.get(EXPERIMENT_ID_METADATA_KEY) if isinstance(metadata, dict) else None
        run_id = event.text_value("run_id")
        if not isinstance(experiment_id, str) or run_id is None or self._registry.get(experiment_id) is None:
            return
        self._record_worker_message(experiment_id, self._subagents.get_job(run_id))
        await self._complete(experiment_id, run_id)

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
        as an automatic return. A repeated ``message_id`` returns the current
        state without moving again.
        """
        if message is not None and not message.strip():
            raise ExperimentActionRejectedError("A conversation message must not be blank.")
        async with self._lock(experiment_id):
            if not self._progressing:
                raise ExperimentServiceUnavailableError("Arena is starting or shutting down; move it later.")
            experiment = self.get(experiment_id)
            author = self._author(experiment, actor_run_id)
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
            if actor_run_id is not None and column is ExperimentStatus.DEVELOP:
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
            try:
                job: SubagentJob | None = self._require_subagents().get_job(run_id)
            except KeyError:
                job = None
            if job is not None and job.status not in TERMINAL_SUBAGENT_JOB_STATUSES:
                return
            stage = STAGES[experiment.status]
            status = "missing" if job is None else job.status
            # A rule interrupted before its stage change was saved is applied again at the next
            # startup; the ended run names its note, so the note is added once.
            note_id = f"arena:{run_id}"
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
            if job is not None and (cause := _first_line(job.response)):
                # A failed run's response says why, for example that its session could not start.
                failure = f"The {stage.subagent} run {run_id} ended with status {status}: {cause}"
            if job is not None and status is SubagentJobStatus.DONE:
                failure = self._record_result(experiment_id, job)
            if failure is None and stage.on_success is not None:
                failure = _unmet_requirement(self.get(experiment_id), stage.on_success)
            if failure is None and stage.on_success is not None:
                await self._enter(experiment_id, stage.on_success)
            elif failure is None and experiment.judge_reruns < JUDGE_RERUN_LIMIT:
                # The agent stage waits for its agent's own move; this run made none.
                self._note(
                    experiment_id,
                    f"The {stage.subagent} ended without moving or blocking the experiment, so Arena started it again.",
                    note_id=note_id,
                )
                await self._enter(experiment_id, experiment.status, judge_reruns=experiment.judge_reruns + 1)
            elif failure is None:
                self._block(
                    experiment_id, f"The {stage.subagent} ended again without moving or blocking the experiment.",
                )
            elif stage.returns_on_failure:
                await self._enter(experiment_id, ExperimentStatus.DEVELOP, return_reason=failure, note_id=note_id)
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

    async def _enter(
        self,
        experiment_id: str,
        target: ExperimentStatus,
        *,
        return_reason: str | None = None,
        note_id: str | None = None,
        **counters: object,
    ) -> tuple[Experiment, SubagentJob | None]:
        """Put an experiment in a stage and start the stage's subagent; the caller holds its lock.

        ``counters`` are saved with the stage change, and ``note_id`` names the
        return note. A run that dispatch refuses blocks the stage; a run whose
        session cannot start fails like any other run. During shutdown the
        stage is saved without a run, and the next startup scan starts it.
        """
        experiment = self.get(experiment_id)
        stage = STAGES[target]
        changes: dict[str, object] = {**counters, "status": target, "block": None, "current_run_id": None}
        if stage.starts_run:
            changes.update(returns=0, judge_reruns=0)
        if stage.clears_results:
            changes.update(metrics={}, evaluation=None)
        if return_reason is not None:
            if experiment.returns >= RETURN_LIMIT:
                self._note(
                    experiment_id,
                    f"{return_reason} Arena failed the experiment because its {RETURN_LIMIT} automatic "
                    "returns to Develop in this experiment run are used up.",
                    note_id=note_id,
                )
                return self._save(experiment_id, status=ExperimentStatus.FAIL, block=None, current_run_id=None), None
            changes["returns"] = experiment.returns + 1
            self._note(
                experiment_id,
                f"{return_reason} Arena returned the experiment to Develop "
                f"(automatic return {experiment.returns + 1} of {RETURN_LIMIT}).",
                note_id=note_id,
            )
        if stage.subagent is None:
            return self._save(experiment_id, **changes), None

        subagents = self._require_subagents()
        try:
            if experiment.run_dir_path is None or experiment.src_dir_path is None:
                raise ValueError("the experiment has no run or source directory")
            # Every agent stage receives the same inputs, with absolute paths for isolated sessions.
            metadata: dict[str, object] = {
                EXPERIMENT_STAGE_METADATA_KEY: target.value,
                "project_root": self._repo_root.as_posix(),
            }
            if experiment.evaluation is not None:
                metadata["evaluation_result_path"] = self.artifact_path(experiment.evaluation.response_path).as_posix()
            job = subagents.dispatch(
                stage.subagent,
                messages=self.get_messages(experiment_id),
                experiment_id=experiment_id,
                run_dir=self.artifact_path(experiment.run_dir_path),
                src_dir=self.artifact_path(experiment.src_dir_path),
                report_path=self._absolute(experiment.report_md_path),
                plan_path=self._absolute(experiment.plan_md_path),
                launch_metadata=metadata,
            )
        except Exception as error:
            if not self._progressing:
                # Shutdown is not the stage's fault; the next startup scan starts the stage.
                return self._save(experiment_id, **changes), None
            _LOGGER.warning("Unable to start the %s run for experiment %s: %s", stage.subagent, experiment_id, error)
            return self._block(experiment_id, f"The {stage.subagent} run could not start: {error}", **changes), None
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
            metrics = self._validated_metrics(job.metrics)
            self._save(experiment_id, metrics=metrics, evaluation=EvaluationRequest.model_validate_json(job.prompt))
        except ValueError as error:
            return f"The {job.subagent} result was rejected: {error}"
        return None

    def _validated_metrics(self, reported: Mapping[str, float]) -> dict[str, float]:
        """Select the configured metrics from a result and check their bounds."""
        missing = [definition.key for definition in self._metric_definitions if definition.key not in reported]
        if missing:
            raise ValueError(f"missing configured metrics: {', '.join(missing)}")
        metrics = {definition.key: reported[definition.key] for definition in self._metric_definitions}
        for definition in self._metric_definitions:
            value = metrics[definition.key]
            if definition.minimum is not None and value < definition.minimum:
                raise ValueError(f"metric {definition.key} must be >= {definition.minimum:g}")
            if definition.maximum is not None and value > definition.maximum:
                raise ValueError(f"metric {definition.key} must be <= {definition.maximum:g}")
        return metrics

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
        return self._require_subagents().get_job(actor_run_id).subagent

    def _current_job(self, experiment: Experiment) -> SubagentJob | None:
        """Return the experiment's current run, if it has one."""
        if experiment.current_run_id is None:
            return None
        try:
            return self._require_subagents().get_job(experiment.current_run_id)
        except KeyError:
            return None

    async def _stop_work(self, experiment_id: str, *, keep: str | None = None) -> None:
        """Stop every live run linked to the experiment except the acting one."""
        subagents = self._require_subagents()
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

    def _absolute(self, path: Path | None) -> Path | None:
        """Anchor an optional project-relative path at the project root."""
        return None if path is None else self.artifact_path(path)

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

    def _require_subagents(self) -> SubagentService:
        """Return the configured subagent service or raise a clear error."""
        if self._subagents is None:
            raise RuntimeError("Experiment subagent integration is not configured.")
        return self._subagents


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
