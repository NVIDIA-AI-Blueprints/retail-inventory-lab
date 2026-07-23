"""Manager-agent middleware for API service discovery."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse

from ...config import APIConfig
from ...helpers import append_system_text

_API_SYSTEM_PROMPT_TEMPLATE = """## API Service

There is a web server running to allow the user
to easily monitor experiment status. REST API and dashboard:
- Dashboard: {base_url}/
- Interactive API docs: {base_url}/docs"""


class APIMiddleware(AgentMiddleware):
    """Tell the manager agent where the API service is available."""

    def __init__(self, config: APIConfig) -> None:
        browser_host = "127.0.0.1" if config.host in {"0.0.0.0", "::", "[::]"} else config.host
        if ":" in browser_host and not browser_host.startswith("["):
            browser_host = f"[{browser_host}]"
        base_url = f"http://{browser_host}:{config.port}"
        self._context = _API_SYSTEM_PROMPT_TEMPLATE.format(base_url=base_url)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """Append API endpoint information to each model request."""
        system_message = append_system_text(request.system_message, self._context)
        return await handler(request.override(system_message=system_message))
