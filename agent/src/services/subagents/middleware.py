"""Agent prompt and tool wiring for managed subagents."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, cast

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.agents.middleware.types import ToolCallRequest
from langchain.tools import ToolRuntime
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.types import Command
from pydantic import BaseModel, Field

from ...helpers import append_system_text, nested_get, tool_response_json
from .events import ASSISTANT_THREAD_ID_METADATA_KEY, ASSISTANT_WORKSPACE_ROOT_METADATA_KEY
from .service import SubagentService

_RUNTIME_NOT_PROVIDED = cast(ToolRuntime, None)
_ACTIVE_ASSISTANT_THREAD_ID: ContextVar[str | None] = ContextVar("active_assistant_thread_id", default=None)
_ACTIVE_ASSISTANT_WORKSPACE_ROOT: ContextVar[str | None] = ContextVar("active_assistant_workspace_root", default=None)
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


@contextmanager
def assistant_thread_context(thread_id: str, workspace_root: str | None = None) -> Iterator[None]:
    """Set active assistant metadata for frontend-owned graph execution."""
    thread_token = _ACTIVE_ASSISTANT_THREAD_ID.set(thread_id)
    workspace_token = _ACTIVE_ASSISTANT_WORKSPACE_ROOT.set(workspace_root)
    try:
        yield
    finally:
        _ACTIVE_ASSISTANT_WORKSPACE_ROOT.reset(workspace_token)
        _ACTIVE_ASSISTANT_THREAD_ID.reset(thread_token)


class StopSubagentArgs(BaseModel):
    """Arguments for stopping a subagent thread."""

    subagent_name: str = Field(description="Configured subagent name.")
    thread_id: str = Field(description="Subagent backend thread ID to stop.")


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
        token = _ACTIVE_ASSISTANT_THREAD_ID.set(_assistant_thread_id_from_request(request))
        try:
            context = _build_subagent_context(self._service)
            if not context:
                return await handler(request)
            system_message = append_system_text(request.system_message, context)
            return await handler(request.override(system_message=system_message))
        finally:
            _ACTIVE_ASSISTANT_THREAD_ID.reset(token)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Capture manager thread metadata while subagent tools execute."""
        token = _ACTIVE_ASSISTANT_THREAD_ID.set(_assistant_thread_id_from_runtime(request.runtime))
        try:
            return await handler(request)
        finally:
            _ACTIVE_ASSISTANT_THREAD_ID.reset(token)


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

    @tool("list_subagents")
    def list_subagents() -> str:
        """List configured subagents by name and backend type."""
        return tool_response_json(service.list_subagents())

    @tool("get_subagent_status")
    def get_subagent_status(subagent_name: str) -> str:
        """Return runtime status for a configured subagent."""
        status = service.subagent_status(subagent_name)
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
        return tool_response_json(service.get_job(run_id).model_dump(mode="json"))

    @tool("list_subagent_jobs")
    def list_subagent_jobs(alive_only: bool = False) -> str:
        """Return persisted subagent jobs, optionally limited to alive jobs."""
        resumable = {str(item["name"]): item["resumable"] is True for item in service.list_subagents()}
        jobs: list[dict[str, object]] = []
        for job in service.list_jobs(alive_only=alive_only):
            payload = dict[str, object](job.model_dump(mode="json"))
            payload["resumable"] = resumable.get(job.subagent, False)
            jobs.append(payload)
        return tool_response_json(jobs)

    return [list_subagents, get_subagent_status, get_subagent_job, list_subagent_jobs]


def _build_subagent_mutation_tools(
    service: SubagentService,
) -> list[BaseTool]:
    """Build agent tools backed by the subagent service."""

    @tool("stop_subagent", args_schema=StopSubagentArgs)
    async def stop_subagent(
        subagent_name: str,
        thread_id: str,
        runtime: ToolRuntime = _RUNTIME_NOT_PROVIDED,
    ) -> str:
        """Stop a running subagent thread."""
        await service.stop_thread(subagent_name, thread_id, launch_metadata=assistant_launch_metadata(runtime))
        return tool_response_json({"stopped": True, "subagent": subagent_name, "thread_id": thread_id})

    return [stop_subagent]


def assistant_launch_metadata(runtime: ToolRuntime | None) -> dict[str, object] | None:
    """Build launch metadata for routing subagent events back to the ACP session."""
    assistant_thread_id = _assistant_thread_id_from_runtime(runtime) or _ACTIVE_ASSISTANT_THREAD_ID.get()
    if assistant_thread_id is None:
        return None
    metadata: dict[str, object] = {ASSISTANT_THREAD_ID_METADATA_KEY: assistant_thread_id}
    workspace_root = _ACTIVE_ASSISTANT_WORKSPACE_ROOT.get()
    if workspace_root:
        metadata[ASSISTANT_WORKSPACE_ROOT_METADATA_KEY] = workspace_root
    return metadata


def _assistant_thread_id_from_runtime(runtime: ToolRuntime | None) -> str | None:
    """Return the active manager thread id from tool runtime config."""
    if runtime is None:
        return None
    assistant_thread_id = nested_get(cast(Mapping[str, object], runtime.config), ("configurable", "thread_id"))
    if not isinstance(assistant_thread_id, str) or not assistant_thread_id:
        return None
    return assistant_thread_id


def _assistant_thread_id_from_request(request: ModelRequest[Any]) -> str | None:
    """Return the active manager thread id from model request runtime config."""
    runtime = getattr(request, "runtime", None)
    config = getattr(runtime, "config", None)
    if not isinstance(config, dict):
        return None
    assistant_thread_id = nested_get(config, ("configurable", "thread_id"))
    if not isinstance(assistant_thread_id, str) or not assistant_thread_id:
        return None
    return assistant_thread_id
