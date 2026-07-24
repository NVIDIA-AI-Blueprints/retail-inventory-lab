"""Agent prompt and tool wiring for managed subagents."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.tools import BaseTool, tool

from ...helpers import append_system_text
from .operations import (
    GetSubagentJobArgs,
    GetSubagentStatusArgs,
    ListSubagentJobsArgs,
    StopSubagentArgs,
    SubagentOperations,
)
from .service import SubagentService

_SUBAGENT_SYSTEM_PROMPT_TEMPLATE = """## Subagent Service

Configured subagents:
{subagent_lines}

Subagent jobs are asynchronous. Once dispatched, return control without waiting or polling
for completion. When an experiment-linked job completes, the judge evaluates its persisted
result and selects the next actions; owning services apply those actions.
Dispatch and continue experiment work through the experiment tools so every run remains
linked to its experiment.

If experiment work requires user attention, the experiment is blocked and surfaced on the
dashboard. Work with the user to resolve the cause, then resume the blocked judge item. Never
call a configured subagent backend directly or bypass this service with a backend client or
skill.

Use `list_subagent_jobs`, optionally with `alive_only=true`, and `get_subagent_job` only for
explicit status, result, or recovery work. Do not repeatedly call status tools while a job is
running. Use `stop_subagent` to cancel active work. Job status is one of PENDING, RUNNING,
CANCELLED, INTERRUPTED, DONE, or FAIL. The `list_subagent_jobs` output indicates whether each
job's backend supports thread resumption."""


class SubagentReadToolsMiddleware(AgentMiddleware):
    """Provide read-only tools backed by the subagent service."""

    def __init__(self, service: SubagentService) -> None:
        self.tools = _build_subagent_read_tools(service)


class SubagentToolsMiddleware(SubagentReadToolsMiddleware):
    """Provide subagent tools and runtime context."""

    def __init__(self, service: SubagentService) -> None:
        super().__init__(service)
        self._service = service
        self.tools = [*self.tools, *_build_subagent_mutation_tools(service)]

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """Append subagent context to each model request."""
        context = _build_subagent_context(self._service)
        if not context:
            return await handler(request)
        system_message = append_system_text(request.system_message, context)
        return await handler(request.override(system_message=system_message))


def _build_subagent_context(service: SubagentService) -> str:
    """Build subagent guidance for the agent system prompt."""
    subagents = service.list_subagents()
    if not subagents:
        return ""

    subagent_lines = "\n".join(
        f"- {item['name']} ({item['type']}, resumable={str(item['resumable']).lower()}): {item['description']}"
        for item in subagents
    )
    return _SUBAGENT_SYSTEM_PROMPT_TEMPLATE.format(subagent_lines=subagent_lines)


def build_subagent_system_prompt(base_prompt: str, service: SubagentService) -> str:
    """Append subagent service guidance to an agent system prompt."""
    context = _build_subagent_context(service)
    if not context:
        return base_prompt
    return f"""{base_prompt.rstrip()}

{context}
"""


def _build_subagent_read_tools(service: SubagentService) -> list[BaseTool]:
    """Build read-only tools backed by the subagent service."""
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

    return [list_subagents, get_subagent_status, get_subagent_job, list_subagent_jobs]


def _build_subagent_mutation_tools(
    service: SubagentService,
) -> list[BaseTool]:
    """Build agent tools backed by the subagent service."""
    operations = SubagentOperations(service)

    @tool("stop_subagent", args_schema=StopSubagentArgs)
    async def stop_subagent(
        subagent_name: str,
        thread_id: str,
    ) -> str:
        """Stop a running subagent thread."""
        return await operations.stop_subagent(subagent_name, thread_id)

    return [stop_subagent]
