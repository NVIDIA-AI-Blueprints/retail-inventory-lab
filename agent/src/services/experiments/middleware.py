"""Read-only experiment and subagent tool adapters for the judge."""

from __future__ import annotations

from langchain.agents.middleware import AgentMiddleware
from langchain_core.tools import BaseTool, tool

from ..subagents import SubagentService
from ..subagents.middleware import SubagentReadToolsMiddleware
from .operations import ExperimentIdArgs, ExperimentOperations
from .service import ExperimentService


class ExperimentReadToolsMiddleware(AgentMiddleware):
    """Provide read-only experiment tools backed by owning services."""

    def __init__(
        self,
        experiments: ExperimentService,
        subagents: SubagentService,
    ) -> None:
        self.tools = _build_experiment_read_tools(experiments, subagents)


def create_experiment_read_middleware(
    experiments: ExperimentService,
    subagents: SubagentService,
) -> list[AgentMiddleware]:
    """Create the judge's paired experiment and subagent read adapters."""
    return [
        ExperimentReadToolsMiddleware(experiments, subagents),
        SubagentReadToolsMiddleware(subagents),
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
