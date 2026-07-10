"""Middleware for controlling inventory-lab agent execution behavior."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command


class ToolRateLimitMiddleware(AgentMiddleware):
    """Pause between tool calls to prevent command spam."""

    def __init__(self, min_interval_seconds: float = 1.0) -> None:
        self._min_interval_seconds = min_interval_seconds
        self._last_tool_started_at = 0.0
        self._lock = asyncio.Lock()

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Run a tool call after enforcing the configured minimum interval."""
        await self._wait_for_slot()
        return await handler(request)

    async def _wait_for_slot(self) -> None:
        """Wait until the next tool call is allowed to start."""
        async with self._lock:
            now = time.monotonic()
            wait_seconds = self._min_interval_seconds - (now - self._last_tool_started_at)
            if wait_seconds > 0:
                await asyncio.sleep(wait_seconds)
            self._last_tool_started_at = time.monotonic()
