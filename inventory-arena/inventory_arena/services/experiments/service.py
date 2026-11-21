# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experiment service for tracking Arena policy experiments."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar
from uuid import uuid4

from typing_extensions import override

from ...config import EXPERIMENT_STORE, REPO_ROOT, EvaluationConfig, ExperimentConfig, MetricCatalog, MetricDefinition
from ...helpers import resolve_project_path
from ..eventbus import ApplicationService, EventBus
from ..registry import Registry
from ..subagents.backends.evaluation.contract import (
    EvaluationRequest,
    evaluation_input_hashes,
    validate_evaluation_result,
    validate_policy_bundle,
)
from ..subagents.models import EXPERIMENT_JOB_ROLE_METADATA_KEY, SubagentJob, SubagentJobStatus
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
_DEVELOPER_REPORT_PROMPT = (
    "Write the full experiment report to {report_path}. "
    "Publish the final model and all files required to load it at {policy_bundle_path}. "
    "This fixed policy-bundle directory is the only handoff to official evaluation; "
    "update it to the final candidate before completing development. "
    "Use a real policy-bundle directory containing regular files and directories only; "
    "do not use symlinks for the handoff, its ancestor directories, or any bundled files."
)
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

    def __init__(
        self,
        *,
        registry: Registry[Experiment],
        repo_root: Path = REPO_ROOT,
        metric_catalog: MetricCatalog | None = None,
        evaluation_config: EvaluationConfig | None = None,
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
        self._evaluation_runner: tuple[str, ...] = tuple((evaluation_config or EvaluationConfig()).runner)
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
        evaluation_config: EvaluationConfig | None = None,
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
            evaluation_config=evaluation_config,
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
        prompt: str | None = None,
        thread_id: str | None = None,
        action_id: str | None = None,
    ) -> SubagentJob:
        """Dispatch the selected worker with arguments appropriate to its role.

        Development receives instructions and may reuse a resumable thread.
        Official evaluation consumes the fixed policy bundle and always starts a new
        managed process. Reject mixed arguments before persisting or launching work.
        """
        if subagent == "developer":
            if prompt is None or not prompt.strip():
                raise ExperimentActionRejectedError("Developer dispatch requires a nonblank prompt.")
            return await self._dispatch_development(
                experiment_id, prompt, thread_id=thread_id, action_id=action_id,
            )
        if subagent == "evaluator":
            if prompt is not None or thread_id is not None:
                raise ExperimentActionRejectedError("Evaluator dispatch does not accept a prompt or thread_id.")
            return await self._dispatch_evaluation(experiment_id, action_id=action_id)
        raise ExperimentActionRejectedError(f"Unknown experiment subagent: {subagent}.")

    async def _dispatch_development(
        self,
        experiment_id: str,
        prompt: str,
        *,
        thread_id: str | None = None,
        action_id: str | None = None,
    ) -> SubagentJob:
        """Dispatch development and link the new job to its experiment."""
        lock = self._dispatch_locks.setdefault(experiment_id, asyncio.Lock())
        async with lock:
            experiment = self.get(experiment_id)
            if existing := self._existing_action_job(experiment_id, _DEVELOPER_ROLE, action_id):
                return existing
            if any(
                job.experiment_role == _EVALUATOR_ROLE
                for job in self._require_subagents().list_jobs(
                    alive_only=True, launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id}
                )
            ):
                raise ExperimentActionRejectedError("Stop or finish the active evaluation before development.")
            job = await self._dispatch(
                _DEVELOPER_ROLE,
                experiment_id,
                self._developer_prompt(experiment, prompt),
                thread_id=thread_id,
                action_id=action_id,
            )
            self.set_status(experiment_id, ExperimentStatus.DEVELOP)
            self._clear_evaluation(experiment_id)
            return job

    async def _dispatch_evaluation(
        self,
        experiment_id: str,
        *,
        action_id: str | None = None,
    ) -> SubagentJob:
        """Dispatch the project evaluator against frozen experiment inputs.

        Every attempt owns a fresh output directory and process job. Input
        hashes and the request identity bind finalization to this exact attempt.
        Completed experiments may be evaluated again without starting new
        development; earlier receipts and jobs remain part of their history.
        """
        lock = self._dispatch_locks.setdefault(experiment_id, asyncio.Lock())
        async with lock:
            stored_experiment = self._registry.get(experiment_id)
            if stored_experiment is None:
                raise ExperimentNotFoundError(experiment_id)
            experiment = self._normalize_paths(stored_experiment)
            if existing := self._existing_action_job(experiment_id, _EVALUATOR_ROLE, action_id):
                return existing
            if experiment.status not in {
                ExperimentStatus.DEVELOP,
                ExperimentStatus.EVALUATE,
                ExperimentStatus.SUCCESS,
                ExperimentStatus.FAIL,
            }:
                raise InvalidExperimentTransitionError(experiment_id, experiment.status, ExperimentStatus.EVALUATE)
            if self._require_subagents().list_jobs(
                alive_only=True, launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id}
            ):
                raise ExperimentActionRejectedError("Stop or finish active experiment work before evaluation.")
            if experiment.run_dir_path is None or experiment.report_md_path is None:
                raise ExperimentActionRejectedError("Experiment must have run and report paths before evaluation.")
            evaluation_path = Path("evaluation")
            if not self.artifact_path(evaluation_path).is_dir():
                raise ValueError("Project evaluation directory is missing; initialize evaluation/ before dispatch.")
            run_dir = experiment.run_dir_path
            bundle_path = run_dir / "policy-bundle"
            if not self.artifact_path(bundle_path).is_dir():
                raise ExperimentActionRejectedError(
                    f"Final policy bundle is missing: {bundle_path}. Complete development before evaluation."
                )
            # Normalizing a saved run path resolves its ancestors. Check the
            # original path too, before that normalization can hide a link.
            stored_run_dir = stored_experiment.run_dir_path or run_dir
            validate_policy_bundle(self._repo_root, stored_run_dir / "policy-bundle")
            declared_inputs = {"policy_bundle": bundle_path}
            request_id = str(uuid4())
            # Persist the receipt destination for this attempt. Later candidate
            # changes must not rewrite the paths in the earlier job's history.
            result_path = self.artifact_path(bundle_path / "eval" / request_id / "evaluation.json")
            result_path = result_path.relative_to(self._repo_root)
            spec = EvaluationRequest(
                request_id=request_id,
                run_dir_path=run_dir,
                evaluation_path=evaluation_path,
                inputs=declared_inputs,
                input_hashes=evaluation_input_hashes(
                    self._repo_root, evaluation_path, declared_inputs, run_dir_path=run_dir,
                ),
                runner=list(self._evaluation_runner),
                result_path=result_path,
                log_path=run_dir / f"evaluation-{request_id}.log",
            )
            task = self._evaluation_task(spec)
            # Persist intent before backend startup can create external work.
            # A failed startup leaves a visible attempt that can be redispatched
            # with a fresh output directory; it can never satisfy finalization.
            experiment.evaluation = spec
            experiment.metrics = {}
            self._registry.save(experiment)
            self.set_status(experiment_id, ExperimentStatus.EVALUATE)
            self._publish(ExperimentResultsChanged(self.get(experiment_id).to_dict()))
            job = await self._dispatch(
                _EVALUATOR_ROLE,
                experiment_id,
                task,
                action_id=action_id,
                evaluation=spec,
            )
            return job

    def _clear_evaluation(self, experiment_id: str) -> None:
        """Invalidate evaluation evidence when development changes the candidate."""
        current = self.get(experiment_id)
        if current.evaluation is not None or current.metrics:
            current.evaluation = None
            current.metrics = {}
            self._registry.save(current)
            self._publish(ExperimentResultsChanged(current.to_dict()))

    def _evaluation_task(self, spec: EvaluationRequest) -> str:
        """Serialize the exact process request without natural-language instructions."""
        return spec.model_dump_json()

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
        prompt: str,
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
            if role == _DEVELOPER_ROLE:
                prompt = self._developer_prompt(experiment, prompt)
            elif role == _EVALUATOR_ROLE:
                raise ExperimentActionRejectedError(
                    "Evaluation processes cannot be continued; dispatch a new evaluation attempt."
                )

            job = await subagents.continue_interrupted_job(run_id, prompt)
            if role == _DEVELOPER_ROLE:
                self.set_status(experiment_id, ExperimentStatus.DEVELOP)
                self._clear_evaluation(experiment_id)
            return job

    def _developer_prompt(self, experiment: Experiment, prompt: str) -> str:
        """Attach the experiment-owned report destination to developer work."""
        if experiment.report_md_path is None or experiment.run_dir_path is None:
            raise ExperimentActionRejectedError(f"Experiment {experiment.id} has no report or run path.")
        report_instruction = _DEVELOPER_REPORT_PROMPT.format(
            report_path=experiment.report_md_path,
            policy_bundle_path=experiment.run_dir_path / "policy-bundle",
        )
        return f"{prompt}\n\n{report_instruction}"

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

    async def _dispatch(
        self,
        role: str,
        experiment_id: str,
        prompt: str,
        *,
        thread_id: str | None = None,
        action_id: str | None = None,
        evaluation: EvaluationRequest | None = None,
    ) -> SubagentJob:
        """Dispatch experiment work with durable routing metadata."""
        metadata: dict[str, object] = {
            EXPERIMENT_ID_METADATA_KEY: experiment_id,
            EXPERIMENT_JOB_ROLE_METADATA_KEY: role,
        }
        if action_id is not None:
            metadata[JUDGE_ACTION_ID_METADATA_KEY] = action_id

        if evaluation is not None:
            metadata["evaluation_request_id"] = evaluation.request_id
            metadata["evaluation_result_path"] = evaluation.result_path.as_posix()
            metadata["evaluation_log_path"] = evaluation.log_path.as_posix()

        job = await self._require_subagents().dispatch(
            _EVALUATOR_ROLE if evaluation is not None else _DEVELOPER_ROLE,
            prompt,
            thread_id=thread_id,
            launch_metadata=metadata,
        )
        _LOGGER.info("Dispatched %s job %s for experiment %s.", role, job.run_id, experiment_id)
        return job
