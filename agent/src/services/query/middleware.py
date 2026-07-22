"""Agent tool wiring for stateless application queries."""

from langchain.agents.middleware import AgentMiddleware
from langchain_core.tools import BaseTool, tool

from ...helpers import tool_response_json
from ..experiments.service import ExperimentNotFoundError
from .service import ExperimentQueryService


class QueryToolsMiddleware(AgentMiddleware):
    """Expose read-only experiment and subagent query tools."""

    def __init__(self, service: ExperimentQueryService) -> None:
        self.tools = _build_query_tools(service)


def _build_query_tools(service: ExperimentQueryService) -> list[BaseTool]:
    """Build read-only tools backed by the query service."""

    @tool("list_experiments")
    async def list_experiments() -> str:
        """List all tracked experiments."""
        experiments = service.list_experiments()
        return tool_response_json([experiment.model_dump(mode="json") for experiment in experiments])

    @tool("get_experiment")
    async def get_experiment(experiment_id: str) -> str:
        """Return one tracked experiment by id."""
        try:
            experiment = service.get_experiment(experiment_id)
        except ExperimentNotFoundError as exc:
            return _not_found_response(exc.experiment_id)
        return tool_response_json(experiment.model_dump(mode="json"))

    @tool("get_experiment_activity")
    async def get_experiment_activity(experiment_id: str) -> str:
        """Return an experiment with all linked researcher and developer jobs."""
        try:
            activity = service.get_experiment_activity(experiment_id)
        except ExperimentNotFoundError as exc:
            return _not_found_response(exc.experiment_id)
        return tool_response_json(activity.model_dump(mode="json"))

    @tool("list_subagents")
    def list_subagents() -> str:
        """List configured subagents by name and backend type."""
        return tool_response_json(service.list_subagents())

    @tool("get_subagent_status")
    def get_subagent_status(subagent_name: str) -> str:
        """Return runtime status for a configured subagent."""
        status = service.get_subagent_status(subagent_name)
        return tool_response_json(
            {
                "name": status.name,
                "type": status.type,
                "state": status.state,
                "active_turn_reasoning": list(status.active_turn_reasoning),
                "detail": status.detail,
            }
        )

    @tool("get_subagent_job")
    def get_subagent_job(run_id: str) -> str:
        """Return a persisted subagent job by run ID."""
        job = service.get_subagent_job(run_id)
        return tool_response_json(job.model_dump(mode="json"))

    @tool("list_subagent_jobs")
    def list_subagent_jobs(alive_only: bool = False) -> str:
        """Return persisted subagent jobs, optionally limited to alive jobs."""
        return tool_response_json(service.list_subagent_jobs(alive_only=alive_only))

    return [
        list_experiments,
        get_experiment,
        get_experiment_activity,
        list_subagents,
        get_subagent_status,
        get_subagent_job,
        list_subagent_jobs,
    ]


def _not_found_response(experiment_id: str) -> str:
    """Return an agent-facing result for an unknown experiment ID."""
    return tool_response_json(
        {
            "found": False,
            "error": f"Experiment {experiment_id} was not found.",
            "experiment_id": experiment_id,
            "suggested_action": "List experiments and retry with a current experiment ID.",
        }
    )
