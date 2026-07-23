"""Tests for API service agent middleware."""

from __future__ import annotations

import asyncio

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, SystemMessage

from inventory_agent.config import APIConfig
from inventory_agent.services.api import APIMiddleware


@pytest.mark.parametrize(
    ("host", "base_url"),
    [
        ("192.0.2.10", "http://192.0.2.10:9123"),
        ("0.0.0.0", "http://127.0.0.1:9123"),
        ("::", "http://127.0.0.1:9123"),
        ("::1", "http://[::1]:9123"),
    ],
)
def test_api_middleware_appends_browser_safe_endpoints(host: str, base_url: str) -> None:
    """APIMiddleware gives the manager browser-reachable API URLs."""

    async def run_test() -> None:
        middleware = APIMiddleware(APIConfig(host=host, port=9123))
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
            f"""## API Service

There is a web server running to allow the user
to easily monitor experiment status. REST API and dashboard:
- Dashboard: {base_url}/
- Interactive API docs: {base_url}/docs""",
        ]

    asyncio.run(run_test())
