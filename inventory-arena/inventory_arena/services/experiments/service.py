# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experiment service for tracking Arena policy experiments."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from typing_extensions import override

from ...config import EXPERIMENT_STORE, REPO_ROOT, ExperimentConfig, MetricCatalog, MetricDefinition
from ...helpers import resolve_project_path
from ..eventbus import ApplicationService, AssistantEvent, EventBus
from ..messages import ConversationMessage
from ..registry import Registry
from ..subagents.backends.evaluation.contract import (
    EvaluationRequest,
    validate_evaluation_result,
)
from ..subagents.events import JobCancelled, JobEnd
from ..subagents.models import EXPERIMENT_JOB_ROLE_METADATA_KEY as EXPERIMENT_JOB_ROLE_METADATA_KEY
from ..subagents.models import SubagentJob, SubagentJobStatus
from .events import (
    ExperimentCreated,
    ExperimentDeleted,
    ExperimentResultsChanged,
    ExperimentStatusChanged,
    ExperimentUpdated,
)
from .models import Experiment, ExperimentStatus, ExperimentStatusDetail, ExperimentSubagent, MetricValue

if TYPE_CHECKING:
    from ..subagents.service import SubagentService

EXPERIMENT_ID_METADATA_KEY = "experiment_id"
JUDGE_ACTION_ID_METADATA_KEY = "judge_action_id"
_DEVELOPER_ROLE = "developer"
_EVALUATOR_ROLE = "evaluator"
_SUBAGENT_STATUSES = {
    "developer": ExperimentStatus.DEVELOP,
    "evaluator": ExperimentStatus.EVALUATE,
}
_CANCELLATION_REPORT = """# Experiment cancelled

The experiment was cancelled by the user before completion."""
_LOGGER = logging.getLogger(__name__)

_ALL_EXPERIMENT_STATUSES = frozenset(ExperimentStatus)
TERMINAL_EXPERIMENT_STATUSES = frozenset({ExperimentStatus.SUCCESS, ExperimentStatus.FAIL})

# Retain an explicit transition catalog for consumers and future policy, while
# allowing the judge and manager to move directly between every lifecycle state.
ALLOWED_TRANSITIONS: dict[ExperimentStatus, frozenset[ExperimentStatus]] = {
    source: _ALL_EXPERIMENT_STATUSES - {source} for source in ExperimentStatus
}


class ExperimentActionRejectedError(ValueError):
    """Raised when experiment state rejects a requested lifecycle action."""


class InvalidExperimentTransitionError(ExperimentActionRejectedError):
    """Raised when an experiment lifecycle transition is not allowed."""

    def __init__(self, experiment_id: str, current: ExperimentStatus, requested: ExperimentStatus) -> None:
        self.experiment_id: str = experiment_id
        self.current: ExperimentStatus = current
        self.requested: ExperimentStatus = requested
        super().__init__(f"Experiment {experiment_id} cannot transition from {current} to {requested}.")


class ExperimentNotFoundError(KeyError):
    """Raised when an experiment ID is not present in the registry."""

    def __init__(self, experiment_id: str) -> None:
        self.experiment_id: str = experiment_id
        super().__init__(experiment_id)


class ExperimentParentRequiredError(ValueError):
    """Raised when a noninitial experiment omits its parent."""

    def __init__(self, available_parent_ids: list[str]) -> None:
        self.available_parent_ids: tuple[str, ...] = tuple(available_parent_ids)
        super().__init__("A parent experiment is required after the first experiment.")


class ExperimentService(ApplicationService):
    """Manage experiment records and their persisted state."""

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
                if job.status in {
                    SubagentJobStatus.DONE, SubagentJobStatus.FAIL,
                    SubagentJobStatus.INTERRUPTED, SubagentJobStatus.CANCELLED,
                }:
                    self._record_worker_message(experiment_id, job)
        return self.get(experiment_id).messages

    def _record_worker_message(self, experiment_id: str, job: SubagentJob) -> None:
        """Retain a worker's final response independently of its cached artifact."""
        message_id = f"worker:{job.run_id}"
        if any(message.id == message_id for message in self.get(experiment_id).messages):
            return
        content = job.response
        if job.response_path is not None and content == f"Subagent result saved to {job.response_path}.":
            try:
                content = self.artifact_path(job.response_path).read_text(encoding="utf-8")
            except (OSError, ValueError):
                return
        if content is not None and content.strip():
            self.add_message(
                experiment_id, content, message_id=message_id,
                author=job.subagent, run_id=job.run_id, created_at=job.finished_at or job.updated_at,
            )

    @override
    async def handle_events(self, event: AssistantEvent) -> None:
        """Add completed worker output to its experiment conversation."""
        if not isinstance(event, (JobEnd, JobCancelled)) or self._subagents is None:
            return
        experiment_id = event.payload.get(EXPERIMENT_ID_METADATA_KEY)
        metadata = event.payload.get("launch_metadata")
        if isinstance(metadata, dict):
            experiment_id = metadata.get(EXPERIMENT_ID_METADATA_KEY)
        run_id = event.text_value("run_id")
        if isinstance(experiment_id, str) and run_id is not None and self._registry.get(experiment_id) is not None:
            self._record_worker_message(experiment_id, self._subagents.get_job(run_id))

    def _normalize_paths(self, experiment: Experiment) -> Experiment:
        """Normalize known artifact fields without interpreting prose as paths."""
        data = experiment.model_dump()
        for name in ("plan_md_path", "src_dir_path", "run_dir_path", "report_md_path"):
            path = data[name]
            if path is not None:
                data[name] = resolve_project_path(self._repo_root, path).relative_to(self._repo_root)
        if experiment.evaluation is not None:
            evaluation = experiment.evaluation.model_dump()
            if experiment.evaluation.run_dir_path is None:
                for name in ("evaluation_path", "result_path", "log_path"):
                    resolved = resolve_project_path(self._repo_root, evaluation[name])
                    evaluation[name] = resolved.relative_to(self._repo_root)
                evaluation["inputs"] = {
                    name: resolve_project_path(self._repo_root, path).relative_to(self._repo_root)
                    for name, path in experiment.evaluation.inputs.items()
                }
            else:
                # Keep historical request paths intact. Current bundle rules
                # belong to dispatch and execution, not loading saved records.
                paths = [evaluation[name] for name in ("evaluation_path", "run_dir_path", "result_path", "log_path")]
                paths.extend(experiment.evaluation.inputs.values())
                for path in paths:
                    resolve_project_path(self._repo_root, path)
            for path in experiment.evaluation.input_hashes:
                resolve_project_path(self._repo_root, path)
            data["evaluation"] = evaluation
        return Experiment.model_validate(data)

    def get(self, experiment_id: str) -> Experiment:
        """Return an experiment by id."""
        experiment = self._registry.get(experiment_id)
        if experiment is None:
            raise ExperimentNotFoundError(experiment_id)
        return self._normalize_paths(experiment)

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
                label="Evaluation" if status is ExperimentStatus.EVALUATE else status.value.title(),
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

    def finalize(
        self,
        experiment_id: str,
        *,
        status: ExperimentStatus,
        metrics: dict[str, MetricValue] | None = None,
    ) -> Experiment:
        """Validate the persisted report, promote metrics, and finish an experiment."""
        if status not in TERMINAL_EXPERIMENT_STATUSES:
            raise ExperimentActionRejectedError("Final experiment status must be SUCCESS or FAIL.")
        current = self.get(experiment_id)
        metrics = metrics or {}
        if current.report_md_path is None:
            raise ExperimentActionRejectedError("Experiment has no report path.")
        report = (self.read_artifact(current.report_md_path) or "").strip()
        if (
            current.status in TERMINAL_EXPERIMENT_STATUSES
            and current.status is status
            and current.metrics == metrics
            and report
        ):
            return current
        if status not in ALLOWED_TRANSITIONS[current.status]:
            raise InvalidExperimentTransitionError(experiment_id, current.status, status)
        if not report:
            raise ExperimentActionRejectedError("Final experiment report must not be empty.")

        definitions = {definition.key: definition for definition in self._metric_definitions}
        unexpected = metrics.keys() - definitions.keys()
        if unexpected:
            raise ExperimentActionRejectedError(f"Unknown evaluation metrics: {', '.join(sorted(unexpected))}")
        for key, value in metrics.items():
            definition = definitions[key]
            if definition.minimum is not None and value < definition.minimum:
                raise ExperimentActionRejectedError(f"Metric {key} must be >= {definition.minimum:g}")
            if definition.maximum is not None and value > definition.maximum:
                raise ExperimentActionRejectedError(f"Metric {key} must be <= {definition.maximum:g}")
        if status is ExperimentStatus.SUCCESS:
            missing_metrics = definitions.keys() - metrics.keys()
            if missing_metrics:
                raise ExperimentActionRejectedError(
                    f"Successful experiments require all configured metrics: {', '.join(sorted(missing_metrics))}"
                )
            self._validate_evaluation(current, metrics)
        validated = Experiment.model_validate(
            {
                **current.model_dump(),
                "metrics": metrics,
                "status": status,
                "updated_at": datetime.now(UTC),
            }
        )
        self._registry.save(validated)
        self._publish(ExperimentResultsChanged(validated.to_dict()))
        payload = validated.to_dict()
        payload["previous_status"] = current.status.value
        self._publish(ExperimentStatusChanged(payload))
        _LOGGER.info(
            "Finalized experiment %s from %s with status %s.",
            validated.id,
            current.status.value,
            validated.status.value,
        )
        return validated

    async def pause(self, experiment_id: str) -> Experiment:
        """Stop active experiment work and return the experiment to draft."""
        self.get(experiment_id)
        await self._stop_active_jobs(experiment_id)
        return self.set_status(experiment_id, ExperimentStatus.DRAFT)

    async def restart(self, experiment_id: str) -> Experiment:
        """Stop linked work and return a non-draft experiment to a clean draft."""
        lock = self._dispatch_locks.setdefault(experiment_id, asyncio.Lock())
        async with lock:
            current = self.get(experiment_id)
            if current.status is ExperimentStatus.DRAFT:
                raise ExperimentActionRejectedError("Experiment is already a draft.")

            # Serialize with dispatch so a new worker cannot start while the old
            # jobs are stopping and their current evaluation is being cleared.
            await self._stop_active_jobs(experiment_id)

            current = self.get(experiment_id)
            previous_status = current.status
            restarted = Experiment.model_validate(
                {
                    **current.model_dump(),
                    "status": ExperimentStatus.DRAFT,
                    "metrics": {},
                    "evaluation": None,
                    "updated_at": datetime.now(UTC),
                }
            )
            self._registry.save(restarted)
            self._publish(ExperimentResultsChanged(restarted.to_dict()))
            payload = restarted.to_dict()
            payload["previous_status"] = previous_status.value
            self._publish(ExperimentStatusChanged(payload))
            _LOGGER.info("Restarted experiment %s from %s.", restarted.id, previous_status.value)
            return restarted

    async def cancel(self, experiment_id: str) -> Experiment:
        """Stop active experiment work and finish the experiment as failed."""
        current = self.get(experiment_id)
        await self._stop_active_jobs(experiment_id)
        if current.status is ExperimentStatus.FAIL:
            return current
        if current.report_md_path is None:
            raise ExperimentActionRejectedError("Experiment has no report path.")
        self.artifact_path(current.report_md_path).write_text(f"{_CANCELLATION_REPORT}\n", encoding="utf-8")
        return self.finalize(
            experiment_id,
            status=ExperimentStatus.FAIL,
        )

    async def dispatch(
        self,
        experiment_id: str,
        subagent: ExperimentSubagent,
        *,
        message: str | None = None,
        thread_id: str | None = None,
        action_id: str | None = None,
        message_id: str | None = None,
        message_author: str = "user",
    ) -> SubagentJob:
        """Dispatch the experiment conversation and update the worker's column."""
        if subagent not in _SUBAGENT_STATUSES:
            raise ExperimentActionRejectedError(f"Unknown experiment subagent: {subagent}.")
        if subagent == _EVALUATOR_ROLE and thread_id is not None:
            raise ExperimentActionRejectedError("Evaluator dispatch cannot resume a thread.")
        if message is not None and not message.strip():
            raise ExperimentActionRejectedError("A conversation message must not be blank.")
        lock = self._dispatch_locks.setdefault(experiment_id, asyncio.Lock())
        async with lock:
            stored = self._registry.get(experiment_id)
            if stored is None:
                raise ExperimentNotFoundError(experiment_id)
            experiment = self._normalize_paths(stored)
            if existing := self._existing_action_job(experiment_id, subagent, action_id):
                return existing
            subagents = self._require_subagents()
            if message_id is not None:
                previous = subagents.list_jobs(launch_metadata={
                    EXPERIMENT_ID_METADATA_KEY: experiment_id, "conversation_message_id": message_id,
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
            active_jobs = subagents.list_jobs(
                alive_only=True, launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id},
            )
            if subagent == _EVALUATOR_ROLE:
                if experiment.status is ExperimentStatus.DRAFT:
                    raise InvalidExperimentTransitionError(
                        experiment_id, experiment.status, _SUBAGENT_STATUSES[subagent],
                    )
                if active_jobs:
                    raise ExperimentActionRejectedError("Stop or finish active experiment work before evaluation.")
            elif any(job.experiment_role == _EVALUATOR_ROLE for job in active_jobs):
                raise ExperimentActionRejectedError("Stop or finish the active evaluation before development.")
            if stored.run_dir_path is None or stored.report_md_path is None:
                raise ExperimentActionRejectedError("Experiment must have run and report paths before dispatch.")
            metadata: dict[str, object] = {}
            if action_id is not None:
                metadata[JUDGE_ACTION_ID_METADATA_KEY] = action_id
            messages = self.get_messages(experiment_id)
            if message is not None:
                self.add_message(experiment_id, message, message_id=message_id, author=message_author)
                messages = self.get(experiment_id).messages
            if message_id is not None:
                metadata["conversation_message_id"] = message_id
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

            await self._record_dispatch(experiment_id, job, _SUBAGENT_STATUSES[subagent])
            _LOGGER.info("Dispatched %s job %s for experiment %s.", subagent, job.run_id, experiment_id)
            return job

    async def _record_dispatch(self, experiment_id: str, job: SubagentJob, status: ExperimentStatus) -> None:
        """Save the accepted worker's column and evaluation evidence together."""
        # Dispatch has scheduled the worker without yielding. Persist its board
        # state in one write before the event loop can start execution.
        try:
            experiment = self.get(experiment_id)
            updated = Experiment.model_validate({
                **experiment.model_dump(),
                "status": status,
                "evaluation": (
                    EvaluationRequest.model_validate_json(job.prompt) if status is ExperimentStatus.EVALUATE else None
                ),
                "metrics": {},
                "updated_at": datetime.now(UTC),
            })
            self._registry.save(updated)
        except Exception:
            # Stop accepted work when its experiment update could not be saved.
            if job.thread_id is not None:
                await self._require_subagents().stop_thread(job.subagent, job.thread_id)
            raise
        self._publish(ExperimentResultsChanged(updated.to_dict()))
        if experiment.status is not status:
            payload = updated.to_dict()
            payload["previous_status"] = experiment.status.value
            self._publish(ExperimentStatusChanged(payload))

    def _validate_evaluation(self, experiment: Experiment, metrics: dict[str, MetricValue]) -> None:
        """Require current generic results and successful runner completion."""
        spec = experiment.evaluation
        if experiment.status is not ExperimentStatus.EVALUATE or spec is None:
            raise ExperimentActionRejectedError("Successful experiments require an explicit evaluation step.")
        try:
            receipt = validate_evaluation_result(self._repo_root, spec)
            if any(key not in receipt.metrics or receipt.metrics[key] != value for key, value in metrics.items()):
                raise ValueError("Final metrics must match the persisted evaluation receipt.")
            if self._subagents is None:
                raise ValueError("Evaluation completion requires the owning job service.")
            subagents = self._subagents
            if subagents.list_jobs(alive_only=True, launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment.id}):
                raise ValueError("Finish or stop active experiment jobs before finalization.")
            jobs = subagents.list_jobs(launch_metadata={
                EXPERIMENT_ID_METADATA_KEY: experiment.id,
                "evaluation_request_id": spec.request_id,
            })
            if not any(
                job.subagent == _EVALUATOR_ROLE
                and job.experiment_role == _EVALUATOR_ROLE
                and job.status is SubagentJobStatus.DONE
                for job in jobs
            ):
                raise ValueError("Evaluation runner must finish successfully before finalization.")
        except (OSError, ValueError, TypeError) as exc:
            raise ExperimentActionRejectedError(f"Invalid evaluation evidence: {exc}") from exc

    async def continue_job(
        self,
        experiment_id: str,
        run_id: str,
        message: str,
    ) -> SubagentJob:
        """Continue an interrupted experiment job and retain its role in job history."""
        lock = self._dispatch_locks.setdefault(experiment_id, asyncio.Lock())
        async with lock:
            experiment = self.get(experiment_id)
            subagents = self._require_subagents()
            try:
                original = subagents.get_job(run_id)
            except KeyError as exc:
                raise ValueError(f"Subagent job {run_id} is not linked to experiment {experiment_id}.") from exc
            if original.launch_metadata.get(EXPERIMENT_ID_METADATA_KEY) != experiment_id:
                raise ValueError(f"Subagent job {run_id} is not linked to experiment {experiment_id}.")
            active_jobs = subagents.list_jobs(
                alive_only=True,
                launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id},
            )
            if any(job.run_id != run_id for job in active_jobs):
                raise ExperimentActionRejectedError("Stop or finish active experiment work before continuing a job.")

            role = original.experiment_role
            if role == _EVALUATOR_ROLE:
                raise ExperimentActionRejectedError(
                    "Evaluation processes cannot be continued; dispatch a new evaluation attempt."
                )

            paths = {
                "run_dir": experiment.run_dir_path,
                "src_dir": experiment.src_dir_path,
                "report_path": experiment.report_md_path,
                "plan_path": experiment.plan_md_path,
            }
            self.get_messages(experiment_id)
            self.add_message(experiment_id, message)
            job = await subagents.continue_interrupted_job(
                run_id,
                messages=self.get(experiment_id).messages,
                launch_metadata={
                    EXPERIMENT_ID_METADATA_KEY: experiment_id,
                    **{name: path.as_posix() for name, path in paths.items() if path is not None},
                },
            )
            if role == _DEVELOPER_ROLE:
                await self._record_dispatch(experiment_id, job, ExperimentStatus.DEVELOP)
            return job

    def _publish(
        self,
        event: ExperimentCreated
        | ExperimentDeleted
        | ExperimentUpdated
        | ExperimentStatusChanged
        | ExperimentResultsChanged,
    ) -> None:
        """Publish an experiment event when the service has an event bus."""
        if self._event_bus is not None:
            event.publish(self._event_bus)

    def _require_subagents(self) -> SubagentService:
        """Return the configured subagent service or raise a clear error."""
        if self._subagents is None:
            raise RuntimeError("Experiment subagent integration is not configured.")
        return self._subagents

    async def _stop_active_jobs(self, experiment_id: str) -> None:
        """Stop every active subagent thread linked to an experiment."""
        subagents = self._require_subagents()
        active_jobs = subagents.list_jobs(
            alive_only=True,
            launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id},
        )
        threads = {(job.subagent, job.thread_id) for job in active_jobs if job.thread_id is not None}
        for subagent_name, thread_id in sorted(threads):
            await subagents.stop_thread(subagent_name, thread_id)

    def _existing_action_job(self, experiment_id: str, role: str, action_id: str | None) -> SubagentJob | None:
        """Return a previous judge dispatch without changing newer experiment evidence."""
        if action_id is None:
            return None
        jobs = self._require_subagents().list_jobs(launch_metadata={JUDGE_ACTION_ID_METADATA_KEY: action_id})
        if not jobs:
            return None
        job = jobs[0]
        if job.launch_metadata.get(EXPERIMENT_ID_METADATA_KEY) != experiment_id:
            raise ExperimentActionRejectedError(f"Judge action {action_id} belongs to another experiment.")
        if job.experiment_role != role:
            raise ExperimentActionRejectedError(f"Judge action {action_id} belongs to another subagent role.")
        return job
