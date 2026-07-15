"""Manager-agent middleware for dynamic context and model reliability."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage

from ..utilities.middleware import append_system_text

EMPTY_MODEL_RESULT = "[model returned empty result]"


class DateTimeMiddleware(AgentMiddleware):
    """Add the current local date and time to every model invocation."""

    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        self._clock = clock or _local_now

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        """Append fresh date-time context to a synchronous model request."""
        system_message = append_system_text(request.system_message, self._context())
        return handler(request.override(system_message=system_message))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """Append fresh date-time context to an asynchronous model request."""
        system_message = append_system_text(request.system_message, self._context())
        return await handler(request.override(system_message=system_message))

    def _context(self) -> str:
        current = self._clock()
        if current.utcoffset() is None:
            raise ValueError("clock must return a timezone-aware datetime")
        return f"Current date and time: {current.isoformat(timespec='seconds')}."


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


def _local_now() -> datetime:
    """Return the current local timezone-aware datetime."""
    return datetime.now().astimezone()
