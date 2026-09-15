"""Agent tool wiring for experiment tracking."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, cast

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..subagents import SubagentDisabledError, SubagentJob, SubagentThreadBusyError, assistant_launch_metadata
from ..utilities.middleware import append_system_text, tool_response_json
from .models import ExperimentStatus, MetricValue
from .service import ALLOWED_TRANSITIONS, ExperimentService

_RUNTIME_NOT_PROVIDED = cast(ToolRuntime, None)


class CreateExperimentArgs(BaseModel):
    """Arguments for creating an experiment."""

    name: str = Field(description="Human-readable experiment name.")
    slug: str = Field(description="Single path segment used for experiment artifact names.")
    parent_id: str | None = Field(default=None, description="Optional parent experiment id.")


class SetExperimentStatusArgs(BaseModel):
    """Arguments for setting an experiment status."""

    experiment_id: str = Field(description="Experiment id.")
    status: ExperimentStatus = Field(description="New experiment lifecycle status.")


class FinalizeExperimentArgs(BaseModel):
    """Final report and evaluation results for an experiment."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(description="Experiment id.")
    status: ExperimentStatus = Field(description="Terminal status: SUCCESS or FAIL.")
    report_markdown: str = Field(min_length=1, description="Complete final experiment report in Markdown.")
    metrics: dict[str, MetricValue] | None = Field(
        default=None,
        description="Configured numeric metrics to merge over recorded values; omission preserves them.",
    )
    claimed_run_id: str | None = Field(
        default=None,
        description="Immutable claimed run with a registered receipt required for successful finalization.",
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


class WriteRunSpecArgs(ExperimentIdArgs):
    """Complete mutable RunSpec draft for validation and atomic persistence."""

    run_spec: dict[str, Any]


class ClaimRunArgs(ExperimentIdArgs):
    """Arguments for freezing a new immutable managed run."""

    run_id: str


class ExperimentMiddleware(AgentMiddleware):
    """Expose experiment tracking tools to the manager agent."""

    def __init__(self, service: ExperimentService) -> None:
        self._service = service
        self.tools = _build_experiment_tools(service)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """Append experiment lifecycle guidance to each model request."""
        system_message = append_system_text(request.system_message, _build_experiment_context(self._service))
        return await handler(request.override(system_message=system_message))


def _build_experiment_tools(service: ExperimentService) -> list[BaseTool]:
    """Build agent tools backed by the experiment service."""

    @tool("list_experiments")
    def list_experiments() -> str:
        """List all tracked experiments."""
        return tool_response_json([experiment.model_dump(mode="json") for experiment in service.list_all()])

    @tool("get_experiment")
    def get_experiment(experiment_id: str) -> str:
        """Return one tracked experiment by id."""
        return tool_response_json(service.get(experiment_id).model_dump(mode="json"))

    @tool("get_experiment_activity", args_schema=ExperimentIdArgs)
    def get_experiment_activity(experiment_id: str) -> str:
        """Return an experiment with all linked researcher and developer jobs."""
        return tool_response_json(service.get_activity(experiment_id).model_dump(mode="json"))

    @tool("create_experiment", args_schema=CreateExperimentArgs)
    def create_experiment(
        name: str,
        slug: str,
        parent_id: str | None = None,
    ) -> str:
        """Create a draft experiment record and its standard artifacts."""
        experiment = service.create(
            name=name,
            slug=slug,
            parent_id=parent_id,
        )
        return tool_response_json(experiment.model_dump(mode="json"))

    @tool("set_experiment_status", args_schema=SetExperimentStatusArgs)
    def set_experiment_status(experiment_id: str, status: ExperimentStatus) -> str:
        """Set an experiment lifecycle status."""
        return tool_response_json(service.set_status(experiment_id, status).model_dump(mode="json"))

    @tool("finalize_experiment", args_schema=FinalizeExperimentArgs)
    def finalize_experiment(
        experiment_id: str,
        status: ExperimentStatus,
        report_markdown: str,
        metrics: dict[str, float] | None = None,
        claimed_run_id: str | None = None,
    ) -> str:
        """Write the final report, promote configured metrics, and finish an experiment."""
        try:
            experiment = service.finalize(
                experiment_id,
                status=status,
                report_markdown=report_markdown,
                metrics=metrics,
                claimed_run_id=claimed_run_id,
            )
        except (ValueError, KeyError) as exc:
            return tool_response_json({"finalized": False, "error": str(exc)})
        return tool_response_json(experiment.model_dump(mode="json"))

    finalize_experiment.handle_validation_error = lambda exc: tool_response_json(
        {"finalized": False, "error": str(exc)}
    )

    @tool("write_experiment_run_spec", args_schema=WriteRunSpecArgs)
    def write_experiment_run_spec(experiment_id: str, run_spec: dict[str, Any]) -> str:
        """Validate bound inputs and atomically write the complete run.yaml draft."""
        try:
            identity = service.write_run_spec(experiment_id, run_spec)
        except (FileNotFoundError, ValueError, ValidationError):
            return tool_response_json({"written": False, "error": "RunSpec validation failed"})
        return tool_response_json({"written": True, **identity})

    @tool("claim_experiment_run", args_schema=ClaimRunArgs)
    def claim_experiment_run(experiment_id: str, run_id: str) -> str:
        """Freeze the verified draft as one exclusive immutable run snapshot."""
        try:
            claim = service.claim_run(experiment_id, run_id)
        except (FileExistsError, FileNotFoundError, ValueError, ValidationError):
            return tool_response_json({"claimed": False, "error": "RunSpec claim failed"})
        return tool_response_json({"claimed": True, **claim.model_dump(mode="json")})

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
        job = await service.dispatch_researcher(
            experiment_id,
            prompt,
            launch_metadata=assistant_launch_metadata(runtime),
        )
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
        return _dispatch_response(service, experiment_id, job, "Continuation")

    return [
        list_experiments,
        get_experiment,
        get_experiment_activity,
        create_experiment,
        set_experiment_status,
        write_experiment_run_spec,
        claim_experiment_run,
        finalize_experiment,
        dispatch_experiment_research,
        dispatch_experiment_development,
        continue_experiment_job,
    ]


def _build_experiment_context(service: ExperimentService) -> str:
    """Build manager guidance from the service-owned lifecycle rules."""
    statuses = "\n".join(f"- {status.value}: {status.description}" for status in ExperimentStatus)
    transitions = "\n".join(
        _format_transition(source, targets) for source, targets in ALLOWED_TRANSITIONS.items()
    )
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
    definitions = (
        "\n".join(metric.model_dump_json() for metric in service.list_metric_definitions()) or "(empty catalog)"
    )
    return f"""Experiment management:
Use these tools as the only interface for experiment workflow and state:
- `list_experiments`: list tracked experiments.
- `get_experiment`: inspect one experiment.
- `get_experiment_activity`: inspect an experiment and its research and development jobs.
- `create_experiment`: create an initial experiment and its standard artifact paths.
- `set_experiment_status`: apply an allowed lifecycle transition.
- `write_experiment_run_spec`: validate bound inputs and atomically replace the mutable `run.yaml` draft.
- `claim_experiment_run`: freeze one exclusive immutable `runs/<run-id>/run-spec.json` snapshot.
- `finalize_experiment`: atomically write the final report, promote configured metrics,
  preserve the repository plan, and apply SUCCESS or FAIL.
- `dispatch_experiment_research`: delegate optional research, or return guidance when research is disabled.
- `dispatch_experiment_development`: delegate development to a developer subagent.
- `continue_experiment_job`: continue an INTERRUPTED experiment job only.

Here are all the experiment statuses and what they mean:
{statuses}

Allowed experiment lifecycle transitions:
{transitions}

Workflow:
1. Inspect existing work before creating an experiment.
2. After creation, write the returned plan path with the goal, constraints,
   approach, evaluation criteria, expected artifacts, and open questions.
3. {research_guidance}
4. Dispatch development when the plan is ready.
5. Evaluate the evidence and apply the next allowed lifecycle transition.
6. During evaluation, select the authoritative job results and verify they use
   the policy lineage's evaluation context.
7. Before trusted execution, write and claim the approved RunSpec draft.
8. Execute the immutable claim through the trusted local worker, which registers
   its minimal receipt after validating outputs.
9. Call `finalize_experiment` once with the report, terminal status, and all
   available metrics. SUCCESS requires all configured metrics, the immutable claimed run
   ID, and its matching registered receipt; FAIL may preserve partial or missing
   evaluation results without a claim. Empty catalogs still require the SUCCESS receipt.

Configured metric definitions (keys, bounds, format, direction, and display/ranking metadata):
{definitions}
Supply finite JSON numbers only, never booleans, strings, or null values.
Bounds are inclusive. Percentages use percentage points (98.7 means 98.7%).
Supplied metrics merge over existing values; omitted or empty mappings preserve them.
Every configured key is required for SUCCESS. Terminal finalization cannot be repeated.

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
