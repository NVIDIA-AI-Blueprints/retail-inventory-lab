"""Tests for API service agent middleware."""

from __future__ import annotations

import asyncio

from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, SystemMessage

from inventory_lab_assistant.api import APIMiddleware
from inventory_lab_assistant.config import APIConfig


def test_api_middleware_appends_configured_endpoints() -> None:
    """APIMiddleware tells the agent where the configured API is available."""

    async def run_test() -> None:
        middleware = APIMiddleware(APIConfig(host="192.0.2.10", port=9123))
        captured: dict[str, SystemMessage] = {}
        request = ModelRequest(
            model=object(),
            messages=[],
            system_message=SystemMessage(content="Base prompt."),
            state={},
            runtime=None,
        )

        async def handler(model_request: ModelRequest[None]) -> ModelResponse[None]:
            captured["system_message"] = model_request.system_message
            return ModelResponse(result=[AIMessage(content="ok")])

        await middleware.awrap_model_call(request, handler)

        text_blocks = [
            block["text"] for block in captured["system_message"].content_blocks if block.get("type") == "text"
        ]
        assert text_blocks == [
            "Base prompt.",
            """There is a web server running to allow the user
to easily monitor experiment status. REST API and dashboard:
- Dashboard: http://192.0.2.10:9123/
- Interactive API docs: http://192.0.2.10:9123/docs
- OpenAPI specification: http://192.0.2.10:9123/openapi.json""",
        ]

    asyncio.run(run_test())
