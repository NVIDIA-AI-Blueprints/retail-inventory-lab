"""Agent tool wiring for experiment tracking."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, cast

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from ...helpers import append_system_text, file_read_no_fail, tool_response_json
from ..subagents import (
    SubagentDisabledError,
    SubagentJob,
    SubagentJobStatus,
    SubagentService,
    SubagentThreadBusyError,
    assistant_launch_metadata,
)
from .models import ExperimentKPIs, ExperimentStatus
from .service import (
    ALLOWED_TRANSITIONS,
    EXPERIMENT_ID_METADATA_KEY,
    ExperimentNotFoundError,
    ExperimentParentRequiredError,
    ExperimentService,
    InvalidExperimentTransitionError,
)

_RUNTIME_NOT_PROVIDED = cast(ToolRuntime, None)


class CreateExperimentArgs(BaseModel):
    """Arguments for creating an experiment."""

    name: str = Field(description="Human-readable experiment name.")
    slug: str = Field(description="Single path segment used for experiment artifact names.")
    parent_id: str | None = Field(
        default=None,
        description="Parent experiment id; required after the first experiment.",
    )


class SetExperimentStatusArgs(BaseModel):
    """Arguments for setting an experiment status."""

    experiment_id: str = Field(description="Experiment id.")
    status: ExperimentStatus = Field(description="New experiment lifecycle status.")


class UpdateExperimentArgs(BaseModel):
    """Editable experiment metadata."""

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


class ExperimentReadToolsMiddleware(AgentMiddleware):
    """Provide read-only experiment tools backed by owning services."""

    def __init__(self, experiments: ExperimentService, subagents: SubagentService) -> None:
        self.tools = _build_experiment_read_tools(experiments, subagents)


class ExperimentToolsMiddleware(ExperimentReadToolsMiddleware):
    """Provide experiment tools and lifecycle context."""

    def __init__(self, service: ExperimentService, subagents: SubagentService) -> None:
        super().__init__(service, subagents)
        self._service = service
        self.tools = [*self.tools, *_build_experiment_mutation_tools(service)]

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """Append experiment lifecycle guidance to each model request."""
        system_message = append_system_text(request.system_message, _build_experiment_context(self._service))
        return await handler(request.override(system_message=system_message))


def _build_experiment_read_tools(
    experiments: ExperimentService,
    subagents: SubagentService,
) -> list[BaseTool]:
    """Build read-only tools from experiment and subagent owners."""

    @tool("list_experiments")
    async def list_experiments() -> str:
        """List all tracked experiments."""
        active_experiment_ids = {
            experiment_id
            for job in subagents.list_jobs(alive_only=True)
            if isinstance(experiment_id := job.launch_metadata.get(EXPERIMENT_ID_METADATA_KEY), str)
        }
        payloads = [
            {**experiment.model_dump(mode="json"), "is_running": experiment.id in active_experiment_ids}
            for experiment in experiments.list_all()
        ]
        return tool_response_json(payloads)

    @tool("get_experiment")
    async def get_experiment(experiment_id: str) -> str:
        """Return one tracked experiment by id."""
        try:
            experiment = experiments.get(experiment_id)
        except ExperimentNotFoundError as exc:
            return _not_found_response(exc.experiment_id)
        is_running = bool(
            subagents.list_jobs(
                alive_only=True,
                launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id},
            )
        )
        return tool_response_json({**experiment.model_dump(mode="json"), "is_running": is_running})

    @tool("get_experiment_activity")
    async def get_experiment_activity(experiment_id: str) -> str:
        """Return an experiment with all linked researcher and developer jobs."""
        try:
            experiment = experiments.get(experiment_id)
        except ExperimentNotFoundError as exc:
            return _not_found_response(exc.experiment_id)
        jobs = subagents.list_jobs(launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id})
        payload = {
            "experiment": {
                **experiment.model_dump(mode="json"),
                "is_running": any(
                    job.status in {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING} for job in jobs
                ),
            },
            "researcher_jobs": [job.model_dump(mode="json") for job in jobs if job.experiment_role == "researcher"],
            "developer_jobs": [job.model_dump(mode="json") for job in jobs if job.experiment_role == "developer"],
            "plan_markdown": file_read_no_fail(experiment.plan_md_path),
            "report_markdown": file_read_no_fail(experiment.report_md_path),
        }
        return tool_response_json(payload)

    return [list_experiments, get_experiment, get_experiment_activity]


def _build_experiment_mutation_tools(
    service: ExperimentService,
) -> list[BaseTool]:
    """Build agent tools backed by the experiment service."""

    @tool("create_experiment", args_schema=CreateExperimentArgs)
    async def create_experiment(
        name: str,
        slug: str,
        parent_id: str | None = None,
    ) -> str:
        """Create a draft experiment record and its standard artifacts."""
        try:
            experiment = service.create(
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

    @tool("update_experiment", args_schema=UpdateExperimentArgs)
    async def update_experiment(
        experiment_id: str,
        name: str | None = None,
        parent_id: str | None = None,
    ) -> str:
        """Update an experiment's editable metadata."""
        try:
            experiment = service.update(experiment_id, name=name, parent_id=parent_id)
        except ExperimentNotFoundError as exc:
            return _not_found_response(exc.experiment_id)
        except ValueError as exc:
            return _update_error_response(exc, experiment_id=experiment_id)
        return tool_response_json(experiment.model_dump(mode="json"))

    @tool("set_experiment_status", args_schema=SetExperimentStatusArgs)
    async def set_experiment_status(experiment_id: str, status: ExperimentStatus) -> str:
        """Set an experiment lifecycle status."""
        try:
            experiment = service.set_status(experiment_id, status)
        except InvalidExperimentTransitionError as exc:
            return _transition_error_response(exc)
        except ExperimentNotFoundError as exc:
            return _not_found_response(exc.experiment_id)
        except ValueError as exc:
            return _status_error_response(exc, experiment_id=experiment_id, status=status)
        return tool_response_json(experiment.model_dump(mode="json"))

    @tool("finalize_experiment", args_schema=FinalizeExperimentArgs)
    async def finalize_experiment(
        experiment_id: str,
        status: ExperimentStatus,
        report_markdown: str,
        kpis: ExperimentKPIs,
    ) -> str:
        """Write the final report, promote evaluation KPIs, and finish an experiment."""
        try:
            experiment = service.finalize(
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

    @tool("dispatch_experiment_research", args_schema=DispatchExperimentResearchArgs)
    async def dispatch_experiment_research(
        experiment_id: str,
        prompt: str,
        runtime: ToolRuntime = _RUNTIME_NOT_PROVIDED,
    ) -> str:
        """Request research or return configured disabled-stage guidance."""
        disabled_message = service.disabled_subagent_message("researcher")
        if disabled_message is not None:
            return _disabled_stage_response("research", disabled_message)
        try:
            job = await service.dispatch_researcher(
                experiment_id,
                prompt,
                launch_metadata=assistant_launch_metadata(runtime),
            )
        except InvalidExperimentTransitionError as exc:
            return _dispatch_transition_error_response(exc, stage="research")
        except SubagentDisabledError as exc:
            return _disabled_stage_response("research", exc.message)
        except ExperimentNotFoundError as exc:
            return _not_found_response(exc.experiment_id)
        return _dispatch_response(service, experiment_id, job, "Research")

    @tool("dispatch_experiment_development", args_schema=DispatchExperimentDevelopmentArgs)
    async def dispatch_experiment_development(
        experiment_id: str,
        prompt: str,
        thread_id: str | None = None,
        runtime: ToolRuntime = _RUNTIME_NOT_PROVIDED,
    ) -> str:
        """Dispatch a developer job and link it to an experiment."""
        try:
            job = await service.dispatch_developer(
                experiment_id,
                prompt,
                thread_id=thread_id,
                launch_metadata=assistant_launch_metadata(runtime),
            )
        except SubagentThreadBusyError as exc:
            return _thread_busy_response(exc)
        except InvalidExperimentTransitionError as exc:
            return _dispatch_transition_error_response(exc, stage="development")
        except SubagentDisabledError as exc:
            return _disabled_stage_response("development", exc.message)
        except ExperimentNotFoundError as exc:
            return _not_found_response(exc.experiment_id)
        return _dispatch_response(service, experiment_id, job, "Development")

    @tool("continue_experiment_job", args_schema=ContinueExperimentJobArgs)
    async def continue_experiment_job(experiment_id: str, run_id: str, prompt: str) -> str:
        """Continue an interrupted linked job and append the new run to experiment history."""
        try:
            job = await service.continue_job(experiment_id, run_id, prompt)
        except SubagentThreadBusyError as exc:
            return _thread_busy_response(exc)
        except SubagentDisabledError as exc:
            return _disabled_stage_response("research", exc.message)
        except ValueError as exc:
            return _continuation_error_response(exc, experiment_id=experiment_id, run_id=run_id)
        except ExperimentNotFoundError as exc:
            return _not_found_response(exc.experiment_id)
        return _dispatch_response(service, experiment_id, job, "Continuation")

    return [
        create_experiment,
        update_experiment,
        set_experiment_status,
        finalize_experiment,
        dispatch_experiment_research,
        dispatch_experiment_development,
        continue_experiment_job,
    ]


def _build_experiment_context(service: ExperimentService) -> str:
    """Build manager guidance from the service-owned lifecycle rules."""
    statuses = "\n".join(f"- {status.value}: {status.description}" for status in ExperimentStatus)
    transitions = "\n".join(_format_transition(source, targets) for source, targets in ALLOWED_TRANSITIONS.items())
    disabled_research = service.disabled_subagent_message("researcher")
    research_guidance = (
        f"Research is disabled: {disabled_research}"
        if disabled_research is not None
        else (
            "Research is optional. When needed, dispatch research, save useful results, "
            "and update the plan before development."
        )
    )
    research_ownership = (
        "The manager continues without a researcher when research is disabled."
        if disabled_research is not None
        else "Researcher subagents perform research."
    )
    return f"""Experiment management:
Use these tools as the only interface for experiment workflow and state:
- `list_experiments`: list tracked experiments.
- `get_experiment`: inspect one experiment.
- `get_experiment_activity`: inspect an experiment and its research and development jobs.
- `create_experiment`: create the first experiment or a child of an existing experiment,
  plus its standard artifact paths. After the first experiment, `parent_id` is required.
- `update_experiment`: update an experiment's name or parent while preserving valid lineage.
- `set_experiment_status`: move directly to any nonterminal workflow status.
- `finalize_experiment`: atomically write the final report, promote evaluation KPIs,
  remove the plan, and apply SUCCESS or FAIL.
- `dispatch_experiment_research`: delegate optional research, or return guidance when research is disabled.
- `dispatch_experiment_development`: delegate development to a developer subagent.
- `continue_experiment_job`: continue an INTERRUPTED experiment job only.

Here are all the experiment statuses and what they mean:
{statuses}

All experiment lifecycle transitions are currently allowed:
{transitions}

Workflow:
1. Inspect existing work before creating an experiment. If any experiment exists,
   choose an existing experiment as the new experiment's parent.
2. After creation, write the returned plan path with the goal, constraints,
   approach, evaluation criteria, expected artifacts, and open questions.
3. {research_guidance}
4. Dispatch development when the plan is ready.
5. Evaluate the evidence after every completed job and apply the appropriate lifecycle status.
6. During evaluation, select the authoritative job results and verify they use
   the policy lineage's evaluation context.
7. Call `finalize_experiment` once with the report, terminal status, and all
   available KPIs. SUCCESS requires all five KPIs; FAIL may preserve partial or
   missing evaluation results.

The user and manager own planning. {research_ownership} Developer subagents
perform development, and the manager owns evaluation and final reporting.

Leave PENDING or RUNNING jobs alone. Inspect DONE results with
`get_experiment_activity`. Continue only INTERRUPTED jobs. For FAIL or CANCELLED,
start a new run with the matching dispatch tool; a failed job does not by itself
make the experiment fail. Write artifacts to the paths returned by
`create_experiment`."""


def _format_transition(source: ExperimentStatus, targets: frozenset[ExperimentStatus]) -> str:
    """Format one stable lifecycle transition rule for the manager."""
    ordered_targets = [status.value for status in ExperimentStatus if status in targets]
    destination = ", ".join(ordered_targets) if ordered_targets else "terminal"
    return f"- {source.value} -> {destination}"


def _dispatch_response(service: ExperimentService, experiment_id: str, job: SubagentJob, label: str) -> str:
    """Return a manager-facing asynchronous experiment dispatch receipt."""
    return tool_response_json(
        {
            "experiment": service.get(experiment_id).model_dump(mode="json"),
            "job": job.model_dump(mode="json"),
            "message": f"{label} is running asynchronously and is linked to the experiment. Do not poll.",
        }
    )


def _thread_busy_response(exc: SubagentThreadBusyError) -> str:
    """Return an experiment-manager response for a busy developer thread."""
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
    """Return a manager-facing result for an intentionally disabled stage."""
    return tool_response_json(
        {
            "scheduled": False,
            "disabled": True,
            "stage": stage,
            "message": message,
        }
    )


def _continuation_error_response(exc: ValueError, *, experiment_id: str, run_id: str) -> str:
    """Return an expected continuation validation error to the manager."""
    return tool_response_json(
        {
            "scheduled": False,
            "error": str(exc),
            "experiment_id": experiment_id,
            "run_id": run_id,
        }
    )


def _not_found_response(experiment_id: str) -> str:
    """Return a manager-facing result for an unknown experiment ID."""
    return tool_response_json(
        {
            "found": False,
            "error": f"Experiment {experiment_id} was not found.",
            "experiment_id": experiment_id,
            "suggested_action": "List experiments and retry with a current experiment ID.",
        }
    )


def _creation_error_response(exc: ValueError | FileExistsError, *, slug: str, parent_id: str | None) -> str:
    """Return an expected experiment creation validation error."""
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
    """Return lineage guidance when a noninitial experiment omits its parent."""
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
    """Return corrective experiment update guidance."""
    return tool_response_json(
        {
            "updated": False,
            "error": str(exc),
            "experiment_id": experiment_id,
            "suggested_action": "Provide a valid name or an existing parent that does not create a lineage cycle.",
        }
    )


def _status_error_response(exc: ValueError, *, experiment_id: str, status: ExperimentStatus) -> str:
    """Return an expected status update validation error."""
    return tool_response_json(
        {
            "updated": False,
            "error": str(exc),
            "experiment_id": experiment_id,
            "requested_status": status,
            "suggested_action": "Use finalize_experiment for SUCCESS or FAIL.",
        }
    )


def _transition_error_response(exc: InvalidExperimentTransitionError) -> str:
    """Return an expected lifecycle validation error to the manager."""
    return tool_response_json(
        {
            "updated": False,
            "error": str(exc),
            "experiment_id": exc.experiment_id,
            "current_status": exc.current,
            "requested_status": exc.requested,
            "allowed_statuses": [status for status in ExperimentStatus if status in ALLOWED_TRANSITIONS[exc.current]],
            "suggested_action": "Choose an allowed next status or complete the required lifecycle stage first.",
        }
    )


def _dispatch_transition_error_response(exc: InvalidExperimentTransitionError, *, stage: str) -> str:
    """Return lifecycle guidance when an experiment stage cannot be dispatched."""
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


def _finalization_error_response(exc: ValueError, *, experiment_id: str) -> str:
    """Return an expected finalization validation error to the manager."""
    return tool_response_json(
        {
            "finalized": False,
            "error": str(exc),
            "experiment_id": experiment_id,
            "suggested_action": "Correct the final report, status, or evaluation KPIs and retry finalization.",
        }
    )
