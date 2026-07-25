"""Tests for judge model-call capability enforcement."""

from __future__ import annotations

import asyncio

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage

from inventory_agent.agent.middleware import JudgeToolBoundaryMiddleware


def _request() -> ModelRequest[None]:
    """Build a model request containing allowed and prohibited tools."""
    return ModelRequest(
        model=object(),
        messages=[],
        system_message=None,
        tools=[{"name": "read_file"}, {"name": "execute"}, {"name": "task"}],
        state={},
        runtime=None,
    )


def test_judge_tool_boundary_hides_prohibited_tools_before_model_call() -> None:
    """The judge model only sees tools inside its capability boundary."""
    middleware = JudgeToolBoundaryMiddleware()
    visible_tools: list[str] = []

    def handler(request: ModelRequest[None]) -> ModelResponse[None]:
        visible_tools.extend(tool["name"] for tool in request.tools if isinstance(tool, dict))
        return ModelResponse(result=[AIMessage(content="done")])

    middleware.wrap_model_call(_request(), handler)

    assert visible_tools == ["read_file"]


@pytest.mark.parametrize("tool_name", ["execute", "task", "write_file", "list_experiments"])
def test_judge_tool_boundary_rejects_prohibited_calls_after_model_execution(tool_name: str) -> None:
    """A model cannot invoke a prohibited tool by returning a hidden tool call."""
    middleware = JudgeToolBoundaryMiddleware()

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


def test_judge_tool_boundary_allows_returned_read_tool_calls() -> None:
    """Allowed read-only tool calls continue to the graph tool node."""
    middleware = JudgeToolBoundaryMiddleware()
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
