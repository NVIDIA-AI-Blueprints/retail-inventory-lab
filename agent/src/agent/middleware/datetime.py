# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Add dynamic runtime context to agent model calls."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import TypeAlias

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.agents.middleware.types import AgentState
from langchain_core.messages import SystemMessage
from typing_extensions import override

_RUNTIME_CONTEXT_SYSTEM_PROMPT_TEMPLATE = "Current date and time: {current}."
_MessageContent: TypeAlias = str | dict[str, object]


def _prepend_system_text(system_message: SystemMessage | None, text: str) -> SystemMessage:
    """Prepend text to a model request system message."""
    if system_message is None:
        return SystemMessage(content=text)
    if isinstance(system_message.content, str):
        base_prompt = system_message.content.lstrip()
        if not base_prompt:
            return SystemMessage(content=text)
        content: list[_MessageContent] = [
            {"type": "text", "text": text},
            {"type": "text", "text": base_prompt},
        ]
        return SystemMessage(content=content)
    content = [{"type": "text", "text": text}, *system_message.content]
    return SystemMessage(content=content)


def _local_now() -> datetime:
    """Return the current timezone-aware local timestamp."""
    return datetime.now().astimezone()


class DateTimeMiddleware(AgentMiddleware[AgentState[None], None, None]):
    """Add the current local date, time, and workspace root to every model invocation."""

    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        self._clock: Callable[[], datetime] = clock or _local_now

    @override
    def wrap_model_call(
        self,
        request: ModelRequest[None],
        handler: Callable[[ModelRequest[None]], ModelResponse[None]],
    ) -> ModelResponse[None]:
        """Prepend fresh date-time context to a synchronous model request."""
        system_message = _prepend_system_text(request.system_message, self._context())
        return handler(request.override(system_message=system_message))

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest[None],
        handler: Callable[[ModelRequest[None]], Awaitable[ModelResponse[None]]],
    ) -> ModelResponse[None]:
        """Prepend fresh date-time context to an asynchronous model request."""
        system_message = _prepend_system_text(request.system_message, self._context())
        return await handler(request.override(system_message=system_message))

    def _context(self) -> str:
        current = self._clock()
        if current.utcoffset() is None:
            raise ValueError("clock must return a timezone-aware datetime")
        return _RUNTIME_CONTEXT_SYSTEM_PROMPT_TEMPLATE.format(
            current=current.isoformat(timespec="seconds"),
        )
