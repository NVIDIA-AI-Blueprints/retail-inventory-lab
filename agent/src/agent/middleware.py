"""Manager-agent middleware for dynamic context and model reliability."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ModelRetryMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool

from ..config import AgentConfig, ModelConfig
from ..helpers import prepend_system_text

_RUNTIME_CONTEXT_SYSTEM_PROMPT_TEMPLATE = """Current date and time: {current}.
Current workspace root: {workspace_root}"""
EMPTY_MODEL_RESULT = "[model returned empty result]"
_JUDGE_PROHIBITED_TOOLS = frozenset({"execute", "task"})


def create_core_middleware(
    workspace_root: Path,
    model_config: ModelConfig,
    agent_config: AgentConfig,
) -> list[AgentMiddleware[Any, Any, Any]]:
    """Create middleware shared by every manager graph."""
    return [
        DateTimeMiddleware(workspace_root),
        EmptyModelResponseRetryMiddleware(max_retries=model_config.empty_response_retries),
        ModelRetryMiddleware(
            max_retries=agent_config.model_retry.max_retries,
            on_failure=agent_config.model_retry.on_failure,
            backoff_factor=agent_config.model_retry.backoff_factor,
            initial_delay=agent_config.model_retry.initial_delay,
            max_delay=agent_config.model_retry.max_delay,
            jitter=agent_config.model_retry.jitter,
        ),
        ToolCallLimitMiddleware(run_limit=agent_config.tool_call_limit),
    ]


class DateTimeMiddleware(AgentMiddleware):
    """Add the current local date, time, and workspace root to every model invocation."""

    def __init__(self, workspace_root: Path, clock: Callable[[], datetime] | None = None) -> None:
        self._workspace_root = workspace_root.expanduser().resolve()
        self._clock = clock or _local_now

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        """Prepend fresh date-time context to a synchronous model request."""
        system_message = prepend_system_text(request.system_message, self._context())
        return handler(request.override(system_message=system_message))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """Prepend fresh date-time context to an asynchronous model request."""
        system_message = prepend_system_text(request.system_message, self._context())
        return await handler(request.override(system_message=system_message))

    def _context(self) -> str:
        current = self._clock()
        if current.utcoffset() is None:
            raise ValueError("clock must return a timezone-aware datetime")
        return _RUNTIME_CONTEXT_SYSTEM_PROMPT_TEMPLATE.format(
            current=current.isoformat(timespec="seconds"),
            workspace_root=self._workspace_root,
        )


class EmptyModelResponseRetryMiddleware(AgentMiddleware):
    """Retry model calls that return neither assistant text nor tool calls."""

    def __init__(self, max_retries: int = 5) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be greater than or equal to zero")
        self.max_retries = max_retries

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        """Retry synchronous empty model responses."""
        for _ in range(self.max_retries + 1):
            response = handler(request)
            if not _is_empty_model_response(response):
                return response
        return _empty_model_response()

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """Retry asynchronous empty model responses."""
        for _ in range(self.max_retries + 1):
            response = await handler(request)
            if not _is_empty_model_response(response):
                return response
        return _empty_model_response()


class JudgeToolBoundaryMiddleware(AgentMiddleware[Any, Any, Any]):
    """Prevent the judge from seeing or invoking prohibited agent tools."""

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        """Enforce the judge tool boundary around a synchronous model call."""
        response = handler(request.override(tools=_judge_visible_tools(request)))
        _enforce_judge_tool_boundary(response)
        return response

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """Enforce the judge tool boundary around an asynchronous model call."""
        response = await handler(request.override(tools=_judge_visible_tools(request)))
        _enforce_judge_tool_boundary(response)
        return response


def _is_empty_model_response(response: ModelResponse[Any]) -> bool:
    """Return whether a response contains no usable assistant result."""
    if response.structured_response is not None:
        return False
    assistant_messages = [message for message in response.result if message.type == "ai"]
    if any(getattr(message, "tool_calls", None) for message in assistant_messages):
        return False
    return not any(message.text.strip() for message in assistant_messages)


def _empty_model_response() -> ModelResponse[Any]:
    """Return the visible fallback used after empty retries are exhausted."""
    return ModelResponse(result=[AIMessage(content=EMPTY_MODEL_RESULT)])


def _judge_visible_tools(request: ModelRequest[Any]) -> list[BaseTool | dict[str, Any]]:
    """Return tools visible to the judge model."""
    return [
        tool
        for tool in request.tools
        if (tool.get("name") if isinstance(tool, dict) else tool.name) not in _JUDGE_PROHIBITED_TOOLS
    ]


def _enforce_judge_tool_boundary(response: ModelResponse[Any]) -> None:
    """Reject prohibited tool calls returned by the judge model."""
    prohibited_calls = {
        tool_call["name"]
        for message in response.result
        if isinstance(message, AIMessage)
        for tool_call in message.tool_calls
        if tool_call["name"] in _JUDGE_PROHIBITED_TOOLS
    }
    if prohibited_calls:
        names = ", ".join(sorted(prohibited_calls))
        raise PermissionError(f"Judge model attempted prohibited tool calls: {names}.")


def _local_now() -> datetime:
    """Return the current local timezone-aware datetime."""
    return datetime.now().astimezone()
