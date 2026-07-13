"""Tests for empty model-response retry middleware."""

from __future__ import annotations

import asyncio

from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage

from inventory_lab_assistant.assistant.middleware import (
    EMPTY_MODEL_RESULT,
    EmptyModelResponseRetryMiddleware,
)


def _request() -> ModelRequest[None]:
    """Return a minimal model request for middleware tests."""
    return ModelRequest(model=object(), messages=[], system_message=None, state={}, runtime=None)


def test_empty_response_middleware_retries_until_text_is_returned() -> None:
    """Whitespace-only model responses are retried."""
    middleware = EmptyModelResponseRetryMiddleware(max_retries=5)
    responses = iter(
        [
            ModelResponse(result=[AIMessage(content="")]),
            ModelResponse(result=[AIMessage(content=" \n")]),
            ModelResponse(result=[AIMessage(content="recovered")]),
        ]
    )
    calls = 0

    async def handler(_request: ModelRequest[None]) -> ModelResponse[None]:
        nonlocal calls
        calls += 1
        return next(responses)

    response = asyncio.run(middleware.awrap_model_call(_request(), handler))

    assert response.result[0].text == "recovered"
    assert calls == 3


def test_empty_response_middleware_does_not_retry_tool_calls() -> None:
    """A tool-only response is a valid model result."""
    middleware = EmptyModelResponseRetryMiddleware(max_retries=5)
    calls = 0

    async def handler(_request: ModelRequest[None]) -> ModelResponse[None]:
        nonlocal calls
        calls += 1
        return ModelResponse(
            result=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "list_experiments", "args": {}, "id": "call-1", "type": "tool_call"}],
                )
            ]
        )

    response = asyncio.run(middleware.awrap_model_call(_request(), handler))

    assert response.result[0].tool_calls
    assert calls == 1


def test_empty_response_middleware_returns_fallback_after_retries() -> None:
    """Exhausted empty retries produce a visible assistant response."""
    middleware = EmptyModelResponseRetryMiddleware(max_retries=5)
    calls = 0

    async def handler(_request: ModelRequest[None]) -> ModelResponse[None]:
        nonlocal calls
        calls += 1
        return ModelResponse(result=[AIMessage(content="")])

    response = asyncio.run(middleware.awrap_model_call(_request(), handler))

    assert response.result[0].text == EMPTY_MODEL_RESULT
    assert calls == 6
