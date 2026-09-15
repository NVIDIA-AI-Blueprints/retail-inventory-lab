"""Tests for model tool filtering."""

from __future__ import annotations

import asyncio

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, SystemMessage

from inventory_agent.agent.middleware import ToolFilterMiddleware

_ALLOWED_TOOL_NAMES = {"ls", "read_file", "glob", "grep", "finish_experiment", "block_experiment"}


def _request() -> ModelRequest[None]:
    """Build a model request containing allowed and prohibited tools."""
    return ModelRequest(
        model=object(),
        messages=[],
        system_message=None,
        tools=[
            {"name": "ls"},
            {"name": "read_file"},
            {"name": "glob"},
            {"name": "grep"},
            {"name": "finish_experiment"},
            {"name": "block_experiment"},
            {"name": "execute"},
            {"name": "task"},
        ],
        state={},
        runtime=None,
    )


def test_tool_filter_hides_tools_outside_its_allowlist() -> None:
    """The model only sees tools included in the configured allowlist."""
    middleware = ToolFilterMiddleware(_ALLOWED_TOOL_NAMES)
    visible_tools: list[str] = []

    def handler(request: ModelRequest[None]) -> ModelResponse[None]:
        visible_tools.extend(tool["name"] for tool in request.tools if isinstance(tool, dict))
        return ModelResponse(result=[AIMessage(content="done")])

    middleware.wrap_model_call(_request(), handler)

    assert visible_tools == ["ls", "read_file", "glob", "grep", "finish_experiment", "block_experiment"]


def test_tool_filter_appends_corrective_guidance_to_system_prompt() -> None:
    """The final prompt identifies the filtered request tool list as authoritative."""
    middleware = ToolFilterMiddleware(_ALLOWED_TOOL_NAMES)
    request = _request().override(system_message=SystemMessage(content="Earlier tool guidance."))
    system_prompt = ""

    def handler(filtered_request: ModelRequest[None]) -> ModelResponse[None]:
        nonlocal system_prompt
        assert filtered_request.system_message is not None
        system_prompt = str(filtered_request.system_message.text)
        return ModelResponse(result=[AIMessage(content="done")])

    middleware.wrap_model_call(request, handler)

    assert system_prompt.startswith("Earlier tool guidance.")
    assert (
        "Available tools: `ls`, `read_file`, `glob`, `grep`, `finish_experiment`, `block_experiment`."
        in system_prompt
    )
    assert system_prompt.endswith(
        "This filtered list is authoritative. Use only these tools."
    )
    assert "execute" not in system_prompt


@pytest.mark.parametrize("tool_name", ["execute", "task", "write_file", "list_experiments"])
def test_tool_filter_rejects_calls_outside_its_allowlist(tool_name: str) -> None:
    """A model cannot invoke a prohibited tool by returning a hidden tool call."""
    middleware = ToolFilterMiddleware(_ALLOWED_TOOL_NAMES)

    async def handler(request: ModelRequest[None]) -> ModelResponse[None]:
        del request
        return ModelResponse(
            result=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": tool_name, "args": {}, "id": "call-1", "type": "tool_call"}],
                )
            ]
        )

    with pytest.raises(PermissionError, match=f"prohibited tool calls: {tool_name}"):
        asyncio.run(middleware.awrap_model_call(_request(), handler))


def test_tool_filter_allows_returned_tool_calls_in_its_allowlist() -> None:
    """Allowed tool calls continue to the graph tool node."""
    middleware = ToolFilterMiddleware(_ALLOWED_TOOL_NAMES)
    response = ModelResponse(
        result=[
            AIMessage(
                content="",
                tool_calls=[{"name": "read_file", "args": {"file_path": "README.md"}, "id": "call-1"}],
            )
        ]
    )

    returned = middleware.wrap_model_call(_request(), lambda request: response)

    assert returned is response
