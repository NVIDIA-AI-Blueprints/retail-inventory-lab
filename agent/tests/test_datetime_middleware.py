"""Tests for manager date-time context middleware."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, SystemMessage

from inventory_agent.agent.middleware import DateTimeMiddleware

_WORKSPACE_ROOT = Path("/workspace")


def _request(system_message: SystemMessage | None = None) -> ModelRequest[None]:
    """Build a minimal model request for middleware tests."""
    return ModelRequest(
        model=object(),
        messages=[],
        system_message=system_message,
        state={},
        runtime=None,
    )


def test_datetime_middleware_prepends_current_time_synchronously() -> None:
    """DateTimeMiddleware preserves the prompt and prepends an aware ISO timestamp."""
    current = datetime(2026, 7, 15, 9, 30, 45, tzinfo=timezone(timedelta(hours=-4)))
    middleware = DateTimeMiddleware(_WORKSPACE_ROOT, clock=lambda: current)
    captured: dict[str, SystemMessage] = {}

    def handler(request: ModelRequest[None]) -> ModelResponse[None]:
        captured["system_message"] = request.system_message
        return ModelResponse(result=[AIMessage(content="ok")])

    response = middleware.wrap_model_call(_request(SystemMessage(content="Base prompt.")), handler)

    assert response.result[0].text == "ok"
    assert [block["text"] for block in captured["system_message"].content_blocks] == [
        "Current date and time: 2026-07-15T09:30:45-04:00.\nCurrent workspace root: /workspace",
        "Base prompt.",
    ]


def test_datetime_middleware_supports_missing_system_prompt_asynchronously() -> None:
    """DateTimeMiddleware can create context when no system prompt exists."""

    async def run_test() -> None:
        current = datetime(2026, 7, 15, 13, 30, tzinfo=UTC)
        middleware = DateTimeMiddleware(_WORKSPACE_ROOT, clock=lambda: current)
        captured: dict[str, SystemMessage] = {}

        async def handler(request: ModelRequest[None]) -> ModelResponse[None]:
            captured["system_message"] = request.system_message
            return ModelResponse(result=[AIMessage(content="ok")])

        await middleware.awrap_model_call(_request(), handler)

        assert captured["system_message"].text == (
            "Current date and time: 2026-07-15T13:30:00+00:00.\n"
            "Current workspace root: /workspace"
        )

    asyncio.run(run_test())


def test_datetime_middleware_preserves_content_block_system_prompt() -> None:
    """DateTimeMiddleware prepends context before existing content blocks."""
    current = datetime(2026, 7, 15, 13, 30, tzinfo=UTC)
    middleware = DateTimeMiddleware(_WORKSPACE_ROOT, clock=lambda: current)
    captured: dict[str, SystemMessage] = {}

    def handler(request: ModelRequest[None]) -> ModelResponse[None]:
        captured["system_message"] = request.system_message
        return ModelResponse(result=[AIMessage(content="ok")])

    middleware.wrap_model_call(
        _request(SystemMessage(content=[{"type": "text", "text": "Base prompt."}])),
        handler,
    )

    assert [block["text"] for block in captured["system_message"].content_blocks] == [
        "Current date and time: 2026-07-15T13:30:00+00:00.\nCurrent workspace root: /workspace",
        "Base prompt.",
    ]


def test_datetime_middleware_refreshes_context_for_each_invocation() -> None:
    """Each manager invocation reads the clock again."""
    times = iter(
        [
            datetime(2026, 7, 15, 13, 30, tzinfo=UTC),
            datetime(2026, 7, 15, 13, 31, tzinfo=UTC),
        ]
    )
    middleware = DateTimeMiddleware(_WORKSPACE_ROOT, clock=lambda: next(times))
    contexts: list[str] = []

    def handler(request: ModelRequest[None]) -> ModelResponse[None]:
        contexts.append(request.system_message.text)
        return ModelResponse(result=[AIMessage(content="ok")])

    middleware.wrap_model_call(_request(), handler)
    middleware.wrap_model_call(_request(), handler)

    assert contexts == [
        "Current date and time: 2026-07-15T13:30:00+00:00.\nCurrent workspace root: /workspace",
        "Current date and time: 2026-07-15T13:31:00+00:00.\nCurrent workspace root: /workspace",
    ]
