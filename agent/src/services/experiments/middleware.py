"""Agent prompt and tool adapters for experiment operations."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, cast

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, tool

from ...helpers import append_system_text
from ..subagents import SubagentService, assistant_launch_metadata
from ..subagents.middleware import SubagentReadToolsMiddleware, SubagentToolsMiddleware
from .models import ExperimentKPIs, ExperimentStatus
from .operations import (
    ContinueExperimentJobArgs,
    CreateExperimentArgs,
    DispatchExperimentDevelopmentArgs,
    DispatchExperimentResearchArgs,
    ExperimentIdArgs,
    ExperimentOperations,
    FinalizeExperimentArgs,
    UpdateExperimentArgs,
)
from .service import ExperimentService

_RUNTIME_NOT_PROVIDED = cast(ToolRuntime, None)
_EXPERIMENT_SYSTEM_PROMPT_TEMPLATE = """## Experiment Management

Use these tools as the only interface for experiment workflow and state:
- `list_experiments`: list tracked experiments.
- `get_experiment`: inspect one experiment.
- `get_experiment_activity`: inspect an experiment and its research and development jobs.
- `create_experiment`: create the first experiment or a child of an existing experiment,
  plus its standard artifact paths. After the first experiment, `parent_id` is required.
- `update_experiment`: update an experiment's name or parent while preserving valid lineage.
- `pause_experiment`: stop its active subagents and return it to DRAFT.
- `cancel_experiment`: stop its active subagents and finish it as FAIL.
- `dispatch_experiment_research`: delegate optional research, or return guidance when research is disabled.
- `dispatch_experiment_development`: delegate development to a developer subagent.
- `continue_experiment_job`: continue an INTERRUPTED experiment job only.

Here are all the experiment statuses and what they mean:
{statuses}

Workflow:
1. Inspect existing work before creating an experiment. If any experiment exists,
   choose an existing experiment as the new experiment's parent. Review relevant
   existing reports in `reports/` and account for them in the new plan.
2. Collaborate with the user to brainstorm and draft a concise experiment plan
   covering the hypothesis, constraints, approach, required evidence, evaluation
   criteria, expected artifacts, and open questions.
3. Keep the experiment in DRAFT until the user approves advancing it. Approval may
   be explicit or reasonably implied by the user's request to proceed.
4. {research_guidance}
5. When the approved plan is ready, dispatch exactly one initial job: research when
   evidence is still needed, or development when existing evidence is sufficient.
   Never dispatch research while development is active, or development while
   research is active.
6. After dispatch, return control to the user without waiting, polling, or manually
   advancing the experiment. Remain available to explain persisted state and answer
   questions.

Pause or cancel an experiment only when the user asks. Both operations stop all
active subagent work before changing the experiment state.

The user and manager own planning. The judge evaluates completed jobs and selects
subsequent actions from the approved plan; owning services apply those actions and
usher the experiment through the remaining workflow."""


class ExperimentReadToolsMiddleware(AgentMiddleware):
    """Provide read-only experiment tools backed by owning services."""

    def __init__(self, experiments: ExperimentService, subagents: SubagentService) -> None:
        self.tools = _build_experiment_read_tools(experiments, subagents)


class ExperimentToolsMiddleware(ExperimentReadToolsMiddleware):
    """Provide experiment tools and lifecycle context."""

    def __init__(self, service: ExperimentService, subagents: SubagentService) -> None:
        super().__init__(service, subagents)
        self._service = service
        self.tools = [
            *self.tools,
            *_build_experiment_mutation_tools(service, subagents),
        ]

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """Append experiment lifecycle guidance to each model request."""
        system_message = append_system_text(
            request.system_message,
            _build_experiment_context(self._service),
        )
        return await handler(request.override(system_message=system_message))


def create_experiment_middleware(
    experiments: ExperimentService,
    subagents: SubagentService,
    *,
    read_only: bool,
) -> list[AgentMiddleware[Any, Any, Any]]:
    """Create paired experiment and subagent middleware for an agent role."""
    if read_only:
        return [
            ExperimentReadToolsMiddleware(experiments, subagents),
            SubagentReadToolsMiddleware(subagents),
        ]
    return [
        ExperimentToolsMiddleware(experiments, subagents),
        SubagentToolsMiddleware(subagents),
    ]


def _build_experiment_read_tools(
    experiments: ExperimentService,
    subagents: SubagentService,
) -> list[BaseTool]:
    """Build LangChain adapters for read-only experiment operations."""
    operations = ExperimentOperations(experiments, subagents)

    @tool("list_experiments")
    async def list_experiments() -> str:
        """List all tracked experiments."""
        return await operations.list_experiments()

    @tool("get_experiment", args_schema=ExperimentIdArgs)
    async def get_experiment(experiment_id: str) -> str:
        """Return one tracked experiment by id."""
        return await operations.get_experiment(experiment_id)

    @tool("get_experiment_activity", args_schema=ExperimentIdArgs)
    async def get_experiment_activity(experiment_id: str) -> str:
        """Return an experiment with all linked researcher and developer jobs."""
        return await operations.get_experiment_activity(experiment_id)

    return [list_experiments, get_experiment, get_experiment_activity]


def _build_experiment_mutation_tools(
    service: ExperimentService,
    subagents: SubagentService,
) -> list[BaseTool]:
    """Build LangChain adapters for experiment mutation operations."""
    operations = ExperimentOperations(service, subagents)

    @tool("create_experiment", args_schema=CreateExperimentArgs)
    async def create_experiment(
        name: str,
        slug: str,
        parent_id: str | None = None,
    ) -> str:
        """Create a draft experiment record and its standard artifacts."""
        return await operations.create_experiment(name, slug, parent_id)

    @tool("update_experiment", args_schema=UpdateExperimentArgs)
    async def update_experiment(
        experiment_id: str,
        name: str | None = None,
        parent_id: str | None = None,
    ) -> str:
        """Update an experiment's editable metadata."""
        return await operations.update_experiment(experiment_id, name, parent_id)

    @tool("pause_experiment", args_schema=ExperimentIdArgs)
    async def pause_experiment(experiment_id: str) -> str:
        """Stop active experiment work and return the experiment to draft."""
        return await operations.pause_experiment(experiment_id)

    @tool("cancel_experiment", args_schema=ExperimentIdArgs)
    async def cancel_experiment(experiment_id: str) -> str:
        """Stop active experiment work and finish the experiment as failed."""
        return await operations.cancel_experiment(experiment_id)

    @tool("finalize_experiment", args_schema=FinalizeExperimentArgs)
    async def finalize_experiment(
        experiment_id: str,
        status: ExperimentStatus,
        report_markdown: str,
        kpis: ExperimentKPIs,
    ) -> str:
        """Write the final report, promote KPIs, and finish an experiment."""
        return await operations.finalize_experiment(
            experiment_id,
            status,
            report_markdown,
            kpis,
        )

    @tool("dispatch_experiment_research", args_schema=DispatchExperimentResearchArgs)
    async def dispatch_experiment_research(
        experiment_id: str,
        prompt: str,
        runtime: ToolRuntime = _RUNTIME_NOT_PROVIDED,
    ) -> str:
        """Request research or return configured disabled-stage guidance."""
        return await operations.dispatch_experiment_research(
            experiment_id,
            prompt,
            launch_metadata=assistant_launch_metadata(runtime),
        )

    @tool("dispatch_experiment_development", args_schema=DispatchExperimentDevelopmentArgs)
    async def dispatch_experiment_development(
        experiment_id: str,
        prompt: str,
        thread_id: str | None = None,
        runtime: ToolRuntime = _RUNTIME_NOT_PROVIDED,
    ) -> str:
        """Dispatch a developer job and link it to an experiment."""
        return await operations.dispatch_experiment_development(
            experiment_id,
            prompt,
            thread_id,
            launch_metadata=assistant_launch_metadata(runtime),
        )

    @tool("continue_experiment_job", args_schema=ContinueExperimentJobArgs)
    async def continue_experiment_job(
        experiment_id: str,
        run_id: str,
        prompt: str,
        runtime: ToolRuntime = _RUNTIME_NOT_PROVIDED,
    ) -> str:
        """Continue an interrupted linked job and preserve experiment history."""
        return await operations.continue_experiment_job(
            experiment_id,
            run_id,
            prompt,
            launch_metadata=assistant_launch_metadata(runtime),
        )

    return [
        create_experiment,
        update_experiment,
        pause_experiment,
        cancel_experiment,
        finalize_experiment,
        dispatch_experiment_research,
        dispatch_experiment_development,
        continue_experiment_job,
    ]


def _build_experiment_context(service: ExperimentService) -> str:
    """Build manager guidance from the service-owned lifecycle rules."""
    statuses = "\n".join(f"- {status.value}: {status.description}" for status in ExperimentStatus)
    disabled_research = service.disabled_subagent_message("researcher")
    research_guidance = (
        f"Research is disabled: {disabled_research}"
        if disabled_research is not None
        else "Research is optional. Use it when the approved plan still has evidence gaps."
    )
    return _EXPERIMENT_SYSTEM_PROMPT_TEMPLATE.format(
        statuses=statuses,
        research_guidance=research_guidance,
    )
