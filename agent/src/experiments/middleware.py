"""Agent tool wiring for experiment tracking."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from ..utilities.middleware import append_system_text, tool_response_json
from .models import ExperimentStatus
from .service import ExperimentService

_EXPERIMENT_CONTEXT = """Experiment service:
Use the experiment service tools as the only interface for experiment state.
Follow the explicit lifecycle DRAFT -> RESEARCH -> DEVELOP -> EVALUATE.
EVALUATE may transition to SUCCESS or FAIL, return to DEVELOP with an updated
plan, or return to RESEARCH for more research. SUCCESS and FAIL are terminal.

Use `create_experiment` to register a draft, record dispatched research and
developer jobs with the corresponding job-link tools, and write experiment
artifacts to the paths returned by `create_experiment`. For either terminal
result, write the final report and remove plan.md. Use `list_experiments` or
`get_experiment` when current state is needed."""


class CreateExperimentArgs(BaseModel):
    """Arguments for creating an experiment."""

    name: str = Field(description="Human-readable experiment name.")
    slug: str = Field(description="Single path segment used for experiment artifact names.")
    repo_root: str | None = Field(default=None, description="Repository root. Defaults to the current directory.")
    parent_id: str | None = Field(default=None, description="Optional parent experiment id.")


class SetExperimentStatusArgs(BaseModel):
    """Arguments for setting an experiment status."""

    experiment_id: str = Field(description="Experiment id.")
    status: ExperimentStatus = Field(description="New experiment lifecycle status.")


class ExperimentJobArgs(BaseModel):
    """Arguments for linking a subagent job to an experiment."""

    experiment_id: str = Field(description="Experiment id.")
    run_id: str = Field(description="Subagent job run id.")


class SetDeveloperJobArgs(BaseModel):
    """Arguments for setting an experiment developer job."""

    experiment_id: str = Field(description="Experiment id.")
    run_id: str | None = Field(default=None, description="Developer subagent job run id, or null to clear.")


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
        system_message = append_system_text(request.system_message, _EXPERIMENT_CONTEXT)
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

    @tool("create_experiment", args_schema=CreateExperimentArgs)
    def create_experiment(
        name: str,
        slug: str,
        repo_root: str | None = None,
        parent_id: str | None = None,
    ) -> str:
        """Create a draft experiment record and its standard artifacts."""
        experiment = service.create(
            name=name,
            slug=slug,
            repo_root=Path(repo_root) if repo_root else None,
            parent_id=parent_id,
        )
        return tool_response_json(experiment.model_dump(mode="json"))

    @tool("set_experiment_status", args_schema=SetExperimentStatusArgs)
    def set_experiment_status(experiment_id: str, status: ExperimentStatus) -> str:
        """Set an experiment lifecycle status."""
        return tool_response_json(service.set_status(experiment_id, status).model_dump(mode="json"))

    @tool("add_experiment_researcher_job", args_schema=ExperimentJobArgs)
    def add_experiment_researcher_job(experiment_id: str, run_id: str) -> str:
        """Attach a researcher job to an experiment."""
        return tool_response_json(service.add_researcher_job(experiment_id, run_id).model_dump(mode="json"))

    @tool("set_experiment_developer_job", args_schema=SetDeveloperJobArgs)
    def set_experiment_developer_job(experiment_id: str, run_id: str | None = None) -> str:
        """Attach or clear the active developer job for an experiment."""
        return tool_response_json(service.set_developer_job(experiment_id, run_id).model_dump(mode="json"))

    return [
        list_experiments,
        get_experiment,
        create_experiment,
        set_experiment_status,
        add_experiment_researcher_job,
        set_experiment_developer_job,
    ]
