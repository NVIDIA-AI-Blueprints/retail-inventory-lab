"""Transport-neutral operations backed by experiment owning services."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ...helpers import file_read_no_fail, tool_response_json
from ..subagents import (
    SubagentDisabledError,
    SubagentJob,
    SubagentJobStatus,
    SubagentService,
    SubagentThreadBusyError,
)
from .models import ExperimentKPIs, ExperimentStatus
from .service import (
    EXPERIMENT_ID_METADATA_KEY,
    ExperimentActionRejectedError,
    ExperimentNotFoundError,
    ExperimentParentRequiredError,
    ExperimentService,
    InvalidExperimentTransitionError,
)

_DISPATCH_RECEIPT_TEMPLATE = (
    "{label} is running asynchronously and linked to the experiment. Return control to the user "
    "without waiting or polling. The judge will evaluate the completed job, and owning services "
    "will apply the next action."
)


class CreateExperimentArgs(BaseModel):
    """Arguments for creating an experiment."""

    name: str = Field(description="Human-readable experiment name.")
    slug: str = Field(description="Single path segment used for experiment artifact names.")
    parent_id: str | None = Field(
        default=None,
        description="Parent experiment id; required after the first experiment.",
    )


class UpdateExperimentArgs(BaseModel):
    """Editable experiment metadata."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(description="Experiment id.")
    name: str | None = Field(default=None, description="Replacement human-readable experiment name.")
    parent_id: str | None = Field(default=None, description="Replacement parent experiment id.")


class FinalizeExperimentArgs(BaseModel):
    """Final report and evaluation results for an experiment."""

    experiment_id: str = Field(description="Experiment id.")
    status: ExperimentStatus = Field(description="Terminal status: SUCCESS or FAIL.")
    report_markdown: str = Field(min_length=1, description="Complete final experiment report in Markdown.")
    kpis: ExperimentKPIs = Field(
        default_factory=ExperimentKPIs,
        description="Authoritative evaluation KPIs to promote to the experiment.",
    )


class ExperimentIdArgs(BaseModel):
    """Arguments identifying an experiment."""

    experiment_id: str = Field(description="Experiment id.")


class DispatchExperimentResearchArgs(ExperimentIdArgs):
    """Arguments for dispatching experiment research."""

    prompt: str = Field(description="Research task prompt.")


class DispatchExperimentDevelopmentArgs(DispatchExperimentResearchArgs):
    """Arguments for dispatching experiment development."""

    thread_id: str | None = Field(
        default=None,
        description="Existing developer thread ID for a follow-up turn. Omit to create a new thread.",
    )


class ContinueExperimentJobArgs(ExperimentIdArgs):
    """Arguments for continuing an interrupted experiment job."""

    run_id: str = Field(description="Interrupted linked subagent run ID.")
    prompt: str = Field(description="Follow-up instructions for continuing the work.")


class ExperimentOperations:
    """Expose experiment behavior without binding it to one tool transport."""

    def __init__(self, experiments: ExperimentService, subagents: SubagentService) -> None:
        self._experiments = experiments
        self._subagents = subagents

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

    async def get_experiment(self, experiment_id: str) -> str:
        """Return one tracked experiment by id."""
        try:
            experiment = self._experiments.get(experiment_id)
        except ExperimentNotFoundError as exc:
            return _not_found_response(exc.experiment_id)
        is_running = bool(
            self._subagents.list_jobs(
                alive_only=True,
                launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id},
            )
        )
        return tool_response_json({**experiment.model_dump(mode="json"), "is_running": is_running})

    async def get_experiment_activity(self, experiment_id: str) -> str:
        """Return an experiment with all linked researcher and developer jobs."""
        try:
            experiment = self._experiments.get(experiment_id)
        except ExperimentNotFoundError as exc:
            return _not_found_response(exc.experiment_id)
        jobs = self._subagents.list_jobs(launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id})
        payload = {
            "experiment": {
                **experiment.model_dump(mode="json"),
                "is_running": any(job.status in {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING} for job in jobs),
            },
            "researcher_jobs": [job.model_dump(mode="json") for job in jobs if job.experiment_role == "researcher"],
            "developer_jobs": [job.model_dump(mode="json") for job in jobs if job.experiment_role == "developer"],
            "plan_markdown": file_read_no_fail(experiment.plan_md_path),
            "report_markdown": file_read_no_fail(experiment.report_md_path),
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
            return _not_found_response(exc.experiment_id)
        except ExperimentParentRequiredError as exc:
            return _parent_required_response(exc, slug=slug)
        except (ValueError, FileExistsError) as exc:
            return _creation_error_response(exc, slug=slug, parent_id=parent_id)
        return tool_response_json(experiment.model_dump(mode="json"))

    async def update_experiment(
        self,
        experiment_id: str,
        name: str | None = None,
        parent_id: str | None = None,
    ) -> str:
        """Update an experiment's editable metadata."""
        try:
            experiment = self._experiments.update(
                experiment_id,
                name=name,
                parent_id=parent_id,
            )
        except ExperimentNotFoundError as exc:
            return _not_found_response(exc.experiment_id)
        except ValueError as exc:
            return _update_error_response(exc, experiment_id=experiment_id)
        return tool_response_json(experiment.model_dump(mode="json"))

    async def pause_experiment(self, experiment_id: str) -> str:
        """Stop active experiment work and return the experiment to draft."""
        try:
            experiment = await self._experiments.pause(experiment_id)
        except ExperimentNotFoundError as exc:
            return _not_found_response(exc.experiment_id)
        except ValueError as exc:
            return _lifecycle_action_error_response(
                exc,
                experiment_id=experiment_id,
                action="pause",
            )
        return tool_response_json(experiment.model_dump(mode="json"))

    async def cancel_experiment(self, experiment_id: str) -> str:
        """Stop active experiment work and finish the experiment as failed."""
        try:
            experiment = await self._experiments.cancel(experiment_id)
        except ExperimentNotFoundError as exc:
            return _not_found_response(exc.experiment_id)
        except ValueError as exc:
            return _lifecycle_action_error_response(
                exc,
                experiment_id=experiment_id,
                action="cancel",
            )
        return tool_response_json(experiment.model_dump(mode="json"))

    async def finalize_experiment(
        self,
        experiment_id: str,
        status: ExperimentStatus,
        report_markdown: str,
        kpis: ExperimentKPIs,
    ) -> str:
        """Write final results and finish an experiment."""
        try:
            experiment = self._experiments.finalize(
                experiment_id,
                status=status,
                report_markdown=report_markdown,
                kpis=kpis,
            )
        except ValueError as exc:
            return _finalization_error_response(exc, experiment_id=experiment_id)
        except ExperimentNotFoundError as exc:
            return _not_found_response(exc.experiment_id)
        return tool_response_json(experiment.model_dump(mode="json"))

    async def dispatch_experiment_research(
        self,
        experiment_id: str,
        prompt: str,
        *,
        launch_metadata: dict[str, object] | None = None,
    ) -> str:
        """Request research or return configured disabled-stage guidance."""
        disabled_message = self._experiments.disabled_subagent_message("researcher")
        if disabled_message is not None:
            return _disabled_stage_response("research", disabled_message)
        try:
            job = await self._experiments.dispatch_researcher(
                experiment_id,
                prompt,
                launch_metadata=launch_metadata,
            )
        except InvalidExperimentTransitionError as exc:
            return _dispatch_transition_error_response(exc, stage="research")
        except ExperimentActionRejectedError as exc:
            return _dispatch_rejected_response(
                exc,
                experiment_id=experiment_id,
                stage="research",
            )
        except SubagentDisabledError as exc:
            return _disabled_stage_response("research", exc.message)
        except ExperimentNotFoundError as exc:
            return _not_found_response(exc.experiment_id)
        return _dispatch_response(self._experiments, experiment_id, job, "Research")

    async def dispatch_experiment_development(
        self,
        experiment_id: str,
        prompt: str,
        thread_id: str | None = None,
        *,
        launch_metadata: dict[str, object] | None = None,
    ) -> str:
        """Dispatch a developer job and link it to an experiment."""
        try:
            job = await self._experiments.dispatch_developer(
                experiment_id,
                prompt,
                thread_id=thread_id,
                launch_metadata=launch_metadata,
            )
        except SubagentThreadBusyError as exc:
            return _thread_busy_response(exc)
        except InvalidExperimentTransitionError as exc:
            return _dispatch_transition_error_response(exc, stage="development")
        except ExperimentActionRejectedError as exc:
            return _dispatch_rejected_response(
                exc,
                experiment_id=experiment_id,
                stage="development",
            )
        except SubagentDisabledError as exc:
            return _disabled_stage_response("development", exc.message)
        except ExperimentNotFoundError as exc:
            return _not_found_response(exc.experiment_id)
        return _dispatch_response(
            self._experiments,
            experiment_id,
            job,
            "Development",
        )

    async def continue_experiment_job(
        self,
        experiment_id: str,
        run_id: str,
        prompt: str,
        *,
        launch_metadata: dict[str, object] | None = None,
    ) -> str:
        """Continue an interrupted linked job."""
        try:
            job = await self._experiments.continue_job(
                experiment_id,
                run_id,
                prompt,
                launch_metadata=launch_metadata,
            )
        except SubagentThreadBusyError as exc:
            return _thread_busy_response(exc)
        except SubagentDisabledError as exc:
            return _disabled_stage_response("research", exc.message)
        except ValueError as exc:
            return _continuation_error_response(
                exc,
                experiment_id=experiment_id,
                run_id=run_id,
            )
        except ExperimentNotFoundError as exc:
            return _not_found_response(exc.experiment_id)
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


def _thread_busy_response(exc: SubagentThreadBusyError) -> str:
    return tool_response_json(
        {
            "scheduled": False,
            "error": str(exc),
            "subagent": exc.subagent_name,
            "thread_id": exc.thread_id,
            "active_run_ids": list(exc.active_run_ids),
            "suggested_action": "Use stop_subagent to cancel the current work, then retry.",
        }
    )


def _disabled_stage_response(stage: str, message: str) -> str:
    return tool_response_json({"scheduled": False, "disabled": True, "stage": stage, "message": message})


def _continuation_error_response(
    exc: ValueError,
    *,
    experiment_id: str,
    run_id: str,
) -> str:
    return tool_response_json(
        {
            "scheduled": False,
            "error": str(exc),
            "experiment_id": experiment_id,
            "run_id": run_id,
        }
    )


def _not_found_response(experiment_id: str) -> str:
    return tool_response_json(
        {
            "found": False,
            "error": f"Experiment {experiment_id} was not found.",
            "experiment_id": experiment_id,
            "suggested_action": "List experiments and retry with a current experiment ID.",
        }
    )


def _creation_error_response(
    exc: ValueError | FileExistsError,
    *,
    slug: str,
    parent_id: str | None,
) -> str:
    return tool_response_json(
        {
            "created": False,
            "error": str(exc),
            "slug": slug,
            "parent_id": parent_id,
            "suggested_action": "Correct the slug or choose unused artifact paths, then retry.",
        }
    )


def _parent_required_response(exc: ExperimentParentRequiredError, *, slug: str) -> str:
    return tool_response_json(
        {
            "created": False,
            "error": str(exc),
            "slug": slug,
            "parent_id": None,
            "available_parent_ids": list(exc.available_parent_ids),
            "suggested_action": "Choose an existing experiment as parent_id and retry.",
        }
    )


def _update_error_response(exc: ValueError, *, experiment_id: str) -> str:
    return tool_response_json(
        {
            "updated": False,
            "error": str(exc),
            "experiment_id": experiment_id,
            "suggested_action": ("Provide a valid name or an existing parent that does not create a lineage cycle."),
        }
    )


def _lifecycle_action_error_response(
    exc: ValueError,
    *,
    experiment_id: str,
    action: str,
) -> str:
    return tool_response_json(
        {
            "updated": False,
            "error": str(exc),
            "experiment_id": experiment_id,
            "action": action,
            "suggested_action": f"Inspect the experiment and retry the {action} operation.",
        }
    )


def _dispatch_transition_error_response(
    exc: InvalidExperimentTransitionError,
    *,
    stage: str,
) -> str:
    return tool_response_json(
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


def _dispatch_rejected_response(
    exc: ExperimentActionRejectedError,
    *,
    experiment_id: str,
    stage: str,
) -> str:
    return tool_response_json(
        {
            "scheduled": False,
            "error": str(exc),
            "experiment_id": experiment_id,
            "stage": stage,
            "suggested_action": "Wait for or stop the active opposite-role work before retrying.",
        }
    )


def _finalization_error_response(exc: ValueError, *, experiment_id: str) -> str:
    return tool_response_json(
        {
            "finalized": False,
            "error": str(exc),
            "experiment_id": experiment_id,
            "suggested_action": ("Correct the final report, status, or evaluation KPIs and retry finalization."),
        }
    )
