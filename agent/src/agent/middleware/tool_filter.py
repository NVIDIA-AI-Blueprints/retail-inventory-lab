"""Filter the tools visible to and callable by an agent model."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.agents.middleware.types import AgentState, ContextT, ResponseT
from langchain_core.messages import AIMessage, ContentBlock, SystemMessage
from langchain_core.tools import BaseTool
from typing_extensions import override

_TOOL_FILTER_SYSTEM_PROMPT_TEMPLATE = """## Tool Availability

Earlier system prompt guidance may mention tools that were filtered out.
Available tools: {tool_names}.
This filtered list is authoritative. Use only these tools."""


class ToolFilterMiddleware(AgentMiddleware[AgentState[ResponseT], ContextT, ResponseT]):
    """Expose only explicitly allowed tools and clarify their authority in the prompt."""

    def __init__(self, allowed_tool_names: Collection[str]) -> None:
        self._allowed_tool_names: frozenset[str] = frozenset(allowed_tool_names)

    @override
    def wrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
    ) -> ModelResponse[ResponseT]:
        """Filter tools and validate calls around a synchronous model request."""
        response = handler(self._filtered_request(request))
        self._validate_tool_calls(response)
        return response

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]],
    ) -> ModelResponse[ResponseT]:
        """Filter tools and validate calls around an asynchronous model request."""
        response = await handler(self._filtered_request(request))
        self._validate_tool_calls(response)
        return response

    def _filtered_request(self, request: ModelRequest[ContextT]) -> ModelRequest[ContextT]:
        """Filter request tools and append corrective tool guidance."""
        visible_tools = self._visible_tools(request)
        visible_tool_names = [tool.get("name") if isinstance(tool, dict) else tool.name for tool in visible_tools]
        tool_names = ", ".join(f"`{name}`" for name in visible_tool_names if isinstance(name, str)) or "none"
        tool_guidance = _TOOL_FILTER_SYSTEM_PROMPT_TEMPLATE.format(tool_names=tool_names)
        content_blocks: list[ContentBlock] = (
            list(request.system_message.content_blocks) if request.system_message else []
        )
        prompt = f"\n\n{tool_guidance}" if content_blocks else tool_guidance
        content_blocks.append({"type": "text", "text": prompt})
        return request.override(
            tools=visible_tools,
            system_message=SystemMessage(content_blocks=content_blocks),
        )

    def _visible_tools(self, request: ModelRequest[ContextT]) -> list[BaseTool | dict[str, object]]:
        """Return tools included in this middleware's allowlist."""
        return [
            tool
            for tool in request.tools
            if (tool.get("name") if isinstance(tool, dict) else tool.name) in self._allowed_tool_names
        ]

    def _validate_tool_calls(self, response: ModelResponse[ResponseT]) -> None:
        """Reject model-generated calls outside this middleware's allowlist."""
        prohibited_calls = {
            tool_call["name"]
            for message in response.result
            if isinstance(message, AIMessage)
            for tool_call in message.tool_calls
            if tool_call["name"] not in self._allowed_tool_names
        }
        if prohibited_calls:
            names = ", ".join(sorted(prohibited_calls))
            raise PermissionError(f"Model attempted prohibited tool calls: {names}.")
