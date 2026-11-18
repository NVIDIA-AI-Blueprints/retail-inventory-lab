# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transport-neutral operations backed by experiment owning services."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from ...helpers import tool_response_json
from ..errors import OperationError
from ..subagents import (
    SubagentJob,
    SubagentJobStatus,
    SubagentNotConnectedError,
    SubagentService,
    SubagentThreadBusyError,
)
from .models import ExperimentStatus, MetricValue
from .service import (
    EXPERIMENT_ID_METADATA_KEY,
    ExperimentActionRejectedError,
    ExperimentNotFoundError,
    ExperimentParentRequiredError,
    ExperimentService,
    InvalidExperimentTransitionError,
)

if TYPE_CHECKING:
    from ..inbox import JudgeInboxService

_DISPATCH_RECEIPT_TEMPLATE = (
    "{label} is running asynchronously and linked to the experiment. Return control to the user "
    "without waiting or polling. The judge will evaluate the completed job, and owning services "
    "will apply the next action."
)


class ExperimentIdArgs(BaseModel):
    """Arguments identifying an experiment."""

    experiment_id: str = Field(description="Experiment id.")


class ExperimentOperations:
    """Expose experiment behavior without binding it to one tool transport."""

    def __init__(
        self,
        experiments: ExperimentService,
        subagents: SubagentService,
        judge_inbox: JudgeInboxService | None = None,
    ) -> None:
        self._experiments: ExperimentService = experiments
        self._subagents: SubagentService = subagents
        self._judge_inbox: JudgeInboxService | None = judge_inbox

    async def list_experiments(self) -> str:
        """List all tracked experiments."""
        active_experiment_ids = {
            experiment_id
            for job in self._subagents.list_jobs(alive_only=True)
            if isinstance(
                experiment_id := job.launch_metadata.get(EXPERIMENT_ID_METADATA_KEY),
                str,
            )
        }
        payloads = [
            {
                **experiment.model_dump(mode="json"),
                "is_running": experiment.id in active_experiment_ids,
            }
            for experiment in self._experiments.list_all()
        ]
        return tool_response_json(payloads)

    async def list_experiment_metrics(self) -> str:
        """List configured experiment metric definitions."""
        return tool_response_json(
            [definition.model_dump(mode="json") for definition in self._experiments.list_metric_definitions()]
        )

    async def get_experiment(self, experiment_id: str) -> str:
        """Return one tracked experiment by id."""
        try:
            experiment = self._experiments.get(experiment_id)
        except ExperimentNotFoundError as exc:
            raise _not_found_error(exc.experiment_id) from exc
        is_running = bool(
            self._subagents.list_jobs(
                alive_only=True,
                launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id},
            )
        )
        return tool_response_json({**experiment.model_dump(mode="json"), "is_running": is_running})

    async def get_experiment_activity(self, experiment_id: str) -> str:
        """Return an experiment with all linked developer jobs."""
        try:
            experiment = self._experiments.get(experiment_id)
        except ExperimentNotFoundError as exc:
            raise _not_found_error(exc.experiment_id) from exc
        jobs = self._subagents.list_jobs(launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id})
        payload = {
            "experiment": {
                **experiment.model_dump(mode="json"),
                "is_running": any(
                    job.status in {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING, SubagentJobStatus.WAITING}
                    for job in jobs
                ),
            },
            "developer_jobs": [job.model_dump(mode="json") for job in jobs if job.experiment_role == "developer"],
            "evaluator_jobs": [job.model_dump(mode="json") for job in jobs if job.experiment_role == "evaluator"],
            "plan_markdown": self._experiments.read_artifact(experiment.plan_md_path),
            "report_markdown": self._experiments.read_artifact(experiment.report_md_path),
        }
        return tool_response_json(payload)

    async def create_experiment(
        self,
        name: str,
        slug: str,
        parent_id: str | None = None,
    ) -> str:
        """Create a draft experiment record and its standard artifacts."""
        try:
            experiment = self._experiments.create(
                name=name,
                slug=slug,
                parent_id=parent_id,
            )
        except ExperimentNotFoundError as exc:
            raise _not_found_error(exc.experiment_id) from exc
        except ExperimentParentRequiredError as exc:
            raise _parent_required_error(exc, slug=slug) from exc
        except (ValueError, FileExistsError) as exc:
            raise _creation_error(exc, slug=slug, parent_id=parent_id) from exc
        return tool_response_json(experiment.model_dump(mode="json"))

    async def update_experiment(
        self,
        experiment_id: str,
        name: str | None = None,
        parent_id: str | None = None,
    ) -> str:
        """Update an experiment's editable metadata."""
        try:
            self._experiments.update(
                experiment_id,
                name=name,
                parent_id=parent_id,
            )
        except ExperimentNotFoundError as exc:
            raise _not_found_error(exc.experiment_id) from exc
        except ValueError as exc:
            raise _update_error(exc, experiment_id=experiment_id) from exc
        return "success"

    async def pause_experiment(self, experiment_id: str) -> str:
        """Stop active experiment work and return the experiment to draft."""
        try:
            await self._experiments.pause(experiment_id)
        except ExperimentNotFoundError as exc:
            raise _not_found_error(exc.experiment_id) from exc
        except ValueError as exc:
            raise _lifecycle_action_error(
                exc,
                experiment_id=experiment_id,
                action="pause",
            ) from exc
        if self._judge_inbox is not None:
            self._judge_inbox.clear_blocked_for_experiment(experiment_id)
        return "success"

    async def restart_experiment(self, experiment_id: str) -> str:
        """Reset a terminal experiment to draft and clear its metrics."""
        try:
            await self._experiments.restart(experiment_id)
        except ExperimentNotFoundError as exc:
            raise _not_found_error(exc.experiment_id) from exc
        except ValueError as exc:
            raise _lifecycle_action_error(
                exc,
                experiment_id=experiment_id,
                action="restart",
            ) from exc
        if self._judge_inbox is not None:
            self._judge_inbox.clear_blocked_for_experiment(experiment_id)
        return "success"

    async def delete_experiment(self, experiment_id: str) -> str:
        """Remove an experiment record while preserving associated artifacts."""
        try:
            self._experiments.delete(experiment_id)
        except ExperimentNotFoundError as exc:
            raise _not_found_error(exc.experiment_id) from exc
        except ValueError as exc:
            raise _lifecycle_action_error(
                exc,
                experiment_id=experiment_id,
                action="delete",
            ) from exc
        if self._judge_inbox is not None:
            self._judge_inbox.clear_blocked_for_experiment(experiment_id)
        return "success"

    async def cancel_experiment(self, experiment_id: str) -> str:
        """Stop active experiment work and finish the experiment as failed."""
        try:
            await self._experiments.cancel(experiment_id)
        except ExperimentNotFoundError as exc:
            raise _not_found_error(exc.experiment_id) from exc
        except ValueError as exc:
            raise _lifecycle_action_error(
                exc,
                experiment_id=experiment_id,
                action="cancel",
            ) from exc
        if self._judge_inbox is not None:
            self._judge_inbox.clear_blocked_for_experiment(experiment_id)
        return "success"

    async def finish_experiment(
        self,
        experiment_id: str,
        metrics: dict[str, MetricValue],
    ) -> str:
        """Use the persisted report and mark an experiment successful."""
        try:
            self._experiments.finalize(
                experiment_id,
                status=ExperimentStatus.SUCCESS,
                metrics=metrics,
            )
        except ValueError as exc:
            raise _finalization_error(exc, experiment_id=experiment_id) from exc
        except ExperimentNotFoundError as exc:
            raise _not_found_error(exc.experiment_id) from exc
        if self._judge_inbox is not None:
            self._judge_inbox.clear_blocked_for_experiment(experiment_id)
        return "success"

    async def block_experiment(self, experiment_id: str, message: str) -> str:
        """Block the pending judge item for an experiment."""
        if self._judge_inbox is None:
            raise OperationError(
                {
                    "blocked": False,
                    "error": "Judge inbox service is unavailable.",
                    "experiment_id": experiment_id,
                }
            )
        try:
            self._judge_inbox.block_experiment(experiment_id, message)
        except (KeyError, ValueError) as exc:
            raise OperationError(
                {
                    "blocked": False,
                    "error": str(exc),
                    "experiment_id": experiment_id,
                }
            ) from exc
        return "success"

    async def dispatch_experiment_development(
        self,
        experiment_id: str,
        prompt: str,
        thread_id: str | None = None,
        *,
        action_id: str | None = None,
    ) -> str:
        """Dispatch a developer job and link it to an experiment."""
        try:
            job = await self._experiments.dispatch(
                experiment_id,
                prompt,
                thread_id=thread_id,
                action_id=action_id,
            )
        except SubagentThreadBusyError as exc:
            raise _thread_busy_error(exc) from exc
        except InvalidExperimentTransitionError as exc:
            raise _dispatch_transition_error(exc, stage="development") from exc
        except ExperimentActionRejectedError as exc:
            raise _dispatch_rejected_error(
                exc,
                experiment_id=experiment_id,
                stage="development",
            ) from exc
        except SubagentNotConnectedError as exc:
            raise _backend_unavailable_error(exc, stage="development") from exc
        except ExperimentNotFoundError as exc:
            raise _not_found_error(exc.experiment_id) from exc
        if thread_id is not None and self._judge_inbox is not None:
            self._judge_inbox.clear_blocked_for_thread(thread_id)
        return _dispatch_response(
            self._experiments,
            experiment_id,
            job,
            "Development",
        )

    async def dispatch_experiment_evaluation(
        self,
        experiment_id: str,
        policy_bundle: str,
        scenario: str,
        evaluation_protocol: str,
        horizon: int,
        device: str = "cpu",
        num_envs: int = 1,
        policy_seed: int = 0,
        catalog: str | None = None,
        *,
        action_id: str | None = None,
    ) -> str:
        """Dispatch the native evaluator for a frozen policy and explicit protocol."""
        try:
            job = await self._experiments.dispatch_evaluation(
                experiment_id,
                policy_bundle=policy_bundle,
                scenario=scenario,
                evaluation_protocol=evaluation_protocol,
                horizon=horizon,
                device=device,
                num_envs=num_envs,
                policy_seed=policy_seed,
                catalog=catalog,
                action_id=action_id,
            )
        except SubagentThreadBusyError as exc:
            raise _thread_busy_error(exc) from exc
        except SubagentNotConnectedError as exc:
            raise _backend_unavailable_error(exc, stage="evaluation") from exc
        except ExperimentNotFoundError as exc:
            raise _not_found_error(exc.experiment_id) from exc
        except ValueError as exc:
            raise _dispatch_rejected_error(exc, experiment_id=experiment_id, stage="evaluation") from exc
        if self._judge_inbox is not None:
            self._judge_inbox.clear_blocked_for_experiment(experiment_id)
        return _dispatch_response(self._experiments, experiment_id, job, "Evaluation")

    async def continue_experiment_job(
        self,
        experiment_id: str,
        run_id: str,
        prompt: str,
    ) -> str:
        """Continue an interrupted linked job."""
        try:
            job = await self._experiments.continue_job(
                experiment_id,
                run_id,
                prompt,
            )
        except SubagentThreadBusyError as exc:
            raise _thread_busy_error(exc) from exc
        except SubagentNotConnectedError as exc:
            raise _backend_unavailable_error(exc, stage="continuation") from exc
        except ValueError as exc:
            raise _continuation_error(
                exc,
                experiment_id=experiment_id,
                run_id=run_id,
            ) from exc
        except ExperimentNotFoundError as exc:
            raise _not_found_error(exc.experiment_id) from exc
        return _dispatch_response(
            self._experiments,
            experiment_id,
            job,
            "Continuation",
        )


def _dispatch_response(
    service: ExperimentService,
    experiment_id: str,
    job: SubagentJob,
    label: str,
) -> str:
    return tool_response_json(
        {
            "experiment": service.get(experiment_id).model_dump(mode="json"),
            "job": job.model_dump(mode="json"),
            "message": _DISPATCH_RECEIPT_TEMPLATE.format(label=label),
        }
    )


def _thread_busy_error(exc: SubagentThreadBusyError) -> OperationError:
    return OperationError(
        {
            "scheduled": False,
            "error": str(exc),
            "subagent": exc.subagent_name,
            "thread_id": exc.thread_id,
            "active_run_ids": list(exc.active_run_ids),
            "suggested_action": "Use stop_subagent to cancel the current work, then retry.",
        }
    )


def _backend_unavailable_error(exc: SubagentNotConnectedError, *, stage: str) -> OperationError:
    return OperationError(
        {
            "scheduled": False,
            "error": str(exc),
            "stage": stage,
            "suggested_action": (
                "Check `inventory-arena logs`, correct the configured subagent command or environment, "
                "restart Arena, and retry."
            ),
        }
    )


def _continuation_error(
    exc: ValueError,
    *,
    experiment_id: str,
    run_id: str,
) -> OperationError:
    return OperationError(
        {
            "scheduled": False,
            "error": str(exc),
            "experiment_id": experiment_id,
            "run_id": run_id,
        }
    )


def _not_found_error(experiment_id: str) -> OperationError:
    return OperationError(
        {
            "found": False,
            "error": f"Experiment {experiment_id} was not found.",
            "experiment_id": experiment_id,
            "suggested_action": "List experiments and retry with a current experiment ID.",
        }
    )


def _creation_error(
    exc: ValueError | FileExistsError,
    *,
    slug: str,
    parent_id: str | None,
) -> OperationError:
    return OperationError(
        {
            "created": False,
            "error": str(exc),
            "slug": slug,
            "parent_id": parent_id,
            "suggested_action": "Correct the slug or choose unused artifact paths, then retry.",
        }
    )


def _parent_required_error(exc: ExperimentParentRequiredError, *, slug: str) -> OperationError:
    return OperationError(
        {
            "created": False,
            "error": str(exc),
            "slug": slug,
            "parent_id": None,
            "available_parent_ids": list(exc.available_parent_ids),
            "suggested_action": "Choose an existing experiment as parent_id and retry.",
        }
    )


def _update_error(exc: ValueError, *, experiment_id: str) -> OperationError:
    return OperationError(
        {
            "updated": False,
            "error": str(exc),
            "experiment_id": experiment_id,
            "suggested_action": ("Provide a valid name or an existing parent that does not create a lineage cycle."),
        }
    )


def _lifecycle_action_error(
    exc: ValueError,
    *,
    experiment_id: str,
    action: str,
) -> OperationError:
    return OperationError(
        {
            "updated": False,
            "error": str(exc),
            "experiment_id": experiment_id,
            "action": action,
            "suggested_action": f"Inspect the experiment and retry the {action} operation.",
        }
    )


def _dispatch_transition_error(
    exc: InvalidExperimentTransitionError,
    *,
    stage: str,
) -> OperationError:
    return OperationError(
        {
            "scheduled": False,
            "error": str(exc),
            "experiment_id": exc.experiment_id,
            "stage": stage,
            "current_status": exc.current,
            "requested_status": exc.requested,
            "suggested_action": "Start or resume work only from a nonterminal experiment status.",
        }
    )


def _dispatch_rejected_error(
    exc: ValueError,
    *,
    experiment_id: str,
    stage: str,
) -> OperationError:
    return OperationError(
        {
            "scheduled": False,
            "error": str(exc),
            "experiment_id": experiment_id,
            "stage": stage,
            "suggested_action": "Inspect the experiment state and retry the development dispatch.",
        }
    )


def _finalization_error(exc: ValueError, *, experiment_id: str) -> OperationError:
    return OperationError(
        {
            "finalized": False,
            "error": str(exc),
            "experiment_id": experiment_id,
            "suggested_action": ("Correct the final report, status, or evaluation metrics and retry finalization."),
        }
    )
