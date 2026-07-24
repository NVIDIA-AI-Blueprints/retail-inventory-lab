"""Read-only subagent tool adapters for the judge."""

from __future__ import annotations

from langchain.agents.middleware import AgentMiddleware
from langchain_core.tools import BaseTool, tool

from .operations import (
    GetSubagentJobArgs,
    GetSubagentStatusArgs,
    ListSubagentJobsArgs,
    SubagentOperations,
)
from .service import SubagentService


class SubagentReadToolsMiddleware(AgentMiddleware):
    """Provide read-only tools backed by the subagent service."""

    def __init__(self, service: SubagentService) -> None:
        self.tools = _build_subagent_read_tools(service)


def _build_subagent_read_tools(service: SubagentService) -> list[BaseTool]:
    """Build read-only subagent tools."""
    operations = SubagentOperations(service)

    @tool("list_subagents")
    async def list_subagents() -> str:
        """List configured subagents by name and backend type."""
        return await operations.list_subagents()

    @tool("get_subagent_status", args_schema=GetSubagentStatusArgs)
    async def get_subagent_status(subagent_name: str) -> str:
        """Return runtime status for a configured subagent."""
        return await operations.get_subagent_status(subagent_name)

    @tool("get_subagent_job", args_schema=GetSubagentJobArgs)
    async def get_subagent_job(run_id: str) -> str:
        """Return a persisted subagent job by run ID."""
        return await operations.get_subagent_job(run_id)

    @tool("list_subagent_jobs", args_schema=ListSubagentJobsArgs)
    async def list_subagent_jobs(alive_only: bool = False) -> str:
        """Return persisted subagent jobs, optionally limited to alive jobs."""
        return await operations.list_subagent_jobs(alive_only)

    return [
        list_subagents,
        get_subagent_status,
        get_subagent_job,
        list_subagent_jobs,
    ]
