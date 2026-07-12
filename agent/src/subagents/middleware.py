"""Agent prompt and tool wiring for managed subagents."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeAlias, cast

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.agents.middleware.types import ToolCallRequest
from langchain.tools import ToolRuntime
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.types import Command
from pydantic import BaseModel, Field

from ..utilities import nested_get
from .events import ASSISTANT_THREAD_ID_METADATA_KEY, ASSISTANT_WORKSPACE_ROOT_METADATA_KEY
from .service import SubagentService, SubagentThreadBusyError

MessageContent: TypeAlias = str | dict[Any, Any]
_RUNTIME_NOT_PROVIDED = cast(ToolRuntime, None)
_ACTIVE_ASSISTANT_THREAD_ID: ContextVar[str | None] = ContextVar("active_assistant_thread_id", default=None)
_ACTIVE_ASSISTANT_WORKSPACE_ROOT: ContextVar[str | None] = ContextVar("active_assistant_workspace_root", default=None)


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


class DispatchSubagentArgs(BaseModel):
    """Arguments for dispatching a subagent job."""

    subagent_name: str = Field(description="Configured subagent name.")
    prompt: str = Field(description="Task prompt to send to the subagent.")
    thread_id: str | None = Field(
        default=None,
        description="Existing subagent thread ID for a follow-up turn. Omit to create a new thread.",
    )


class ContinueSubagentJobArgs(BaseModel):
    """Arguments for continuing an interrupted subagent job."""

    run_id: str = Field(description="Interrupted subagent run ID to continue.")
    prompt: str = Field(description="Follow-up instructions for continuing the interrupted work.")


class StopSubagentArgs(BaseModel):
    """Arguments for stopping a subagent thread."""

    subagent_name: str = Field(description="Configured subagent name.")
    thread_id: str = Field(description="Subagent backend thread ID to stop.")


class SubagentMiddleware(AgentMiddleware):
    """Expose managed subagents to the manager agent."""

    def __init__(self, service: SubagentService) -> None:
        self._service = service
        self.tools = _build_subagent_tools(service)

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
            system_message = _append_system_text(request.system_message, context)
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
    return f"""Subagent service:
Configured subagents:
{subagent_lines}

Subagent jobs are asynchronous. Use `dispatch_subagent` to start work,
provide its `thread_id` to send a follow-up turn on an existing subagent thread,
use `continue_subagent_job` to continue an interrupted run,
`list_subagent_jobs` to review all jobs, and `get_subagent_job` to inspect one
job and read the response. Job status is one of PENDING, RUNNING, CANCELLED,
INTERRUPTED, DONE, or FAIL. Not all jobs are resumable because some backends do
not support thread resumption. The `list_subagent_jobs` output indicates whether
each job can be resumed. If a resume is requested for a non-resumable backend,
a new session is started instead; include any necessary prior context in its
prompt."""


def _append_system_text(system_message: SystemMessage | None, text: str) -> SystemMessage:
    """Append text to a model request system message."""
    if system_message is None:
        return SystemMessage(content=text)
    if isinstance(system_message.content, str):
        base_prompt = system_message.content.rstrip()
        if not base_prompt:
            return SystemMessage(content=text)
        content: list[MessageContent] = [
            {"type": "text", "text": base_prompt},
            {"type": "text", "text": text},
        ]
        return SystemMessage(content=content)
    content = [*system_message.content, {"type": "text", "text": text}]
    return SystemMessage(content=content)


def build_subagent_system_prompt(base_prompt: str, service: SubagentService) -> str:
    """Append subagent service guidance to an agent system prompt."""
    context = _build_subagent_context(service)
    if not context:
        return base_prompt
    return f"""{base_prompt.rstrip()}

{context}
"""


def _build_subagent_tools(service: SubagentService) -> list[BaseTool]:
    """Build agent tools backed by the subagent service."""

    @tool("list_subagents")
    def list_subagents() -> str:
        """List configured subagents by name and backend type."""
        return _to_json(service.list_subagents())

    @tool("get_subagent_status")
    def get_subagent_status(subagent_name: str) -> str:
        """Return runtime status for a configured subagent."""
        status = service.status(subagent_name)
        return _to_json(
            {
                "name": status.name,
                "type": status.type,
                "state": status.state,
                "active_turn_reasoning": list(status.active_turn_reasoning),
                "detail": status.detail,
            }
        )

    @tool("dispatch_subagent", args_schema=DispatchSubagentArgs)
    async def dispatch_subagent(
        subagent_name: str,
        prompt: str,
        thread_id: str | None = None,
        runtime: ToolRuntime = _RUNTIME_NOT_PROVIDED,
    ) -> str:
        """Dispatch an asynchronous job to a configured subagent."""
        try:
            job = await service.dispatch(
                subagent_name,
                prompt,
                thread_id=thread_id,
                launch_metadata=_assistant_thread_metadata(runtime),
            )
        except SubagentThreadBusyError as exc:
            return _thread_busy_response(exc)
        payload = job.model_dump(mode="json")
        payload["message"] = (
            "This subagent will run asynchronously and notify you when complete. Do not poll for subagent completion."
        )
        return _to_json(payload)

    @tool("continue_subagent_job", args_schema=ContinueSubagentJobArgs)
    async def continue_subagent_job(run_id: str, prompt: str) -> str:
        """Continue an interrupted job on its existing subagent thread."""
        try:
            job = await service.continue_interrupted_job(run_id, prompt)
        except SubagentThreadBusyError as exc:
            return _thread_busy_response(exc)
        payload = job.model_dump(mode="json")
        payload["message"] = (
            "This follow-up will run asynchronously and notify you when complete. Do not poll for subagent completion."
        )
        return _to_json(payload)

    @tool("get_subagent_job")
    def get_subagent_job(run_id: str) -> str:
        """Return a persisted subagent job by run ID."""
        job = service.get_job(run_id)
        return _to_json(job.model_dump(mode="json"))

    @tool("list_subagent_jobs")
    def list_subagent_jobs() -> str:
        """Return all persisted subagent jobs across assistant threads."""
        job_payloads = []
        for job in service.list_jobs():
            payload = job.model_dump(mode="json")
            payload["resumable"] = service.is_resumable(job.subagent)
            job_payloads.append(payload)
        return _to_json(job_payloads)

    @tool("stop_subagent", args_schema=StopSubagentArgs)
    async def stop_subagent(
        subagent_name: str,
        thread_id: str,
        runtime: ToolRuntime = _RUNTIME_NOT_PROVIDED,
    ) -> str:
        """Stop a running subagent thread."""
        await service.stop(subagent_name, thread_id, launch_metadata=_assistant_thread_metadata(runtime))
        return _to_json({"stopped": True, "subagent": subagent_name, "thread_id": thread_id})

    @tool("steer_subagent")
    async def steer_subagent(subagent_name: str, thread_id: str, message: str) -> str:
        """Send steering guidance to a running subagent thread when supported."""
        await service.steer(subagent_name, thread_id, message)
        return _to_json({"steered": True, "subagent": subagent_name, "thread_id": thread_id})

    return [
        list_subagents,
        get_subagent_status,
        dispatch_subagent,
        continue_subagent_job,
        get_subagent_job,
        list_subagent_jobs,
        stop_subagent,
        steer_subagent,
    ]


def _to_json(value: object) -> str:
    """Serialize a tool response as stable JSON."""
    return json.dumps(value, indent=2, sort_keys=True)


def _thread_busy_response(exc: SubagentThreadBusyError) -> str:
    """Return a manager-facing response for a busy subagent thread."""
    return _to_json(
        {
            "scheduled": False,
            "error": str(exc),
            "subagent": exc.subagent_name,
            "thread_id": exc.thread_id,
            "active_run_ids": list(exc.active_run_ids),
            "suggested_action": "Use stop_subagent to cancel the current work, then retry.",
        }
    )


def _assistant_thread_metadata(runtime: ToolRuntime | None) -> dict[str, object] | None:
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
