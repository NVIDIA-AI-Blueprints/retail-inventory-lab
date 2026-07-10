"""Tests for inventory-lab agent middleware."""

from __future__ import annotations

import asyncio
import time
from typing import cast

from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage

from inventory_lab_agent.middleware import ToolRateLimitMiddleware


def test_tool_rate_limit_middleware_pauses_between_tool_calls() -> None:
    """ToolRateLimitMiddleware spaces out consecutive tool calls."""
    middleware = ToolRateLimitMiddleware(min_interval_seconds=0.05)
    started_at: list[float] = []
    request = cast(ToolCallRequest, object())

    async def handler(tool_request: ToolCallRequest) -> ToolMessage:
        started_at.append(time.monotonic())
        return cast(ToolMessage, tool_request)

    async def run_calls() -> None:
        await middleware.awrap_tool_call(request, handler)
        await middleware.awrap_tool_call(request, handler)

    asyncio.run(run_calls())

    assert len(started_at) == 2
    assert started_at[1] - started_at[0] >= 0.045
