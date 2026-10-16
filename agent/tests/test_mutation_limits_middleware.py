# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for successful MCP mutation-call limits."""

from __future__ import annotations

import asyncio

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool

from inventory_agent.agent.middleware import MutationLimitError, MutationLimitsMiddleware


def _tool(name: str, *tags: str) -> BaseTool:
    """Build a LangChain tool carrying FastMCP tag metadata."""

    def invoke() -> str:
        """Return a test result."""
        return "done"

    return StructuredTool.from_function(
        func=invoke,
        name=name,
        description="Test tool.",
        metadata={"_meta": {"fastmcp": {"tags": list(tags)}}},
    )


def _message(*tool_names: str, start: int = 0) -> AIMessage:
    """Build a model response containing the requested tool calls."""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": {}, "id": f"call-{index}", "type": "tool_call"}
            for index, name in enumerate(tool_names, start=start)
        ],
    )


def _result(call_id: int, *, success: bool) -> ToolMessage:
    """Build the result of one test tool call."""
    return ToolMessage(
        content="done" if success else "failed",
        tool_call_id=f"call-{call_id}",
        status="success" if success else "error",
    )


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("called_tool", "success", "max_calls", "hidden"),
    [
        ("finish_experiment", True, 1, True),
        ("finish_experiment", False, 1, False),
        ("get_experiment", True, 1, False),
        ("finish_experiment", True, 2, False),
        ("get_experiment", True, 0, True),
    ],
)
def test_mutation_visibility_tracks_successful_allowance(
    async_mode: bool, called_tool: str, success: bool, max_calls: int, hidden: bool
) -> None:
    """Filter both tool formats without consuming retries or changing shared requests."""
    tools = [_tool("get_experiment", "query"), _tool("finish_experiment", "mutation")]
    middleware = MutationLimitsMiddleware(tools, max_calls=max_calls)
    request = ModelRequest(
        model=object(),
        messages=[],
        tools=[*tools, {"name": "finish_experiment"}],
        state={"messages": [_message(called_tool), _result(0, success=success)]},
        runtime=None,
    )

    def handler(filtered: ModelRequest[None]) -> ModelResponse[None]:
        assert filtered.tools == ([tools[0]] if hidden else request.tools)
        return ModelResponse(result=[AIMessage(content="done")])

    async def async_handler(filtered: ModelRequest[None]) -> ModelResponse[None]:
        return handler(filtered)

    if async_mode:
        asyncio.run(middleware.awrap_model_call(request, async_handler))
    else:
        middleware.wrap_model_call(request, handler)
    assert len(request.tools) == 3


def test_mutation_limits_middleware_allows_reads_and_one_mutation() -> None:
    """Read tools remain unlimited and one mutation may be requested."""
    middleware = MutationLimitsMiddleware(
        [
            _tool("get_experiment", "query"),
            _tool("finish_experiment", "mutation"),
        ]
    )

    assert middleware.after_model({"messages": [_message("get_experiment", "get_experiment")]}, None) is None
    assert middleware.after_model({"messages": [_message("finish_experiment")]}, None) is None


def test_mutation_limits_middleware_returns_failed_results_for_parallel_mutations() -> None:
    """Mutations exceeding the maximum are returned to the model as failed tool results."""
    middleware = MutationLimitsMiddleware(
        [
            _tool("finish_experiment", "mutation"),
            _tool("block_experiment", "mutation"),
        ]
    )

    update = middleware.after_model({"messages": [_message("finish_experiment", "block_experiment")]}, None)

    assert update is not None
    assert update["jump_to"] == "model"
    results = update["messages"]
    assert isinstance(results, list)
    assert [result.tool_call_id for result in results if isinstance(result, ToolMessage)] == ["call-0", "call-1"]
    assert all(result.status == "error" for result in results if isinstance(result, ToolMessage))
    assert all("finish_experiment, block_experiment" in result.content for result in results)


def test_mutation_limits_middleware_allows_retry_after_failure() -> None:
    """A failed mutation does not consume the successful-call allowance."""
    middleware = MutationLimitsMiddleware(
        [
            _tool("finish_experiment", "mutation"),
            _tool("block_experiment", "mutation"),
        ]
    )
    state = {
        "messages": [
            _message("finish_experiment"),
            _result(0, success=False),
            _message("block_experiment", start=1),
        ],
    }

    assert middleware.after_model(state, None) is None


def test_mutation_limits_middleware_returns_failed_result_after_success() -> None:
    """A successful mutation causes a later mutation to be returned as failed."""
    middleware = MutationLimitsMiddleware(
        [
            _tool("finish_experiment", "mutation"),
            _tool("block_experiment", "mutation"),
        ]
    )
    state = {
        "messages": [
            _message("finish_experiment"),
            _result(0, success=True),
            _message("block_experiment", start=1),
        ],
    }

    update = middleware.after_model(state, None)

    assert update is not None
    assert update["jump_to"] == "model"
    assert update["messages"] == [
        ToolMessage(
            content=(
                "At most 1 successful mutation calls are allowed per run; "
                "the requested mutation batch was not executed: block_experiment. "
                "The mutation allowance is exhausted (successful calls: 1). "
                "Do not call block_experiment again or request any other mutation tool. "
                "Return your final response now using the tool results already provided. "
                "Corrective retry 1 of 3. Further violations after the final retry will stop the run."
            ),
            tool_call_id="call-1",
            name="block_experiment",
            status="error",
        )
    ]


def test_mutation_limits_middleware_aborts_mixed_batch() -> None:
    """Every call receives a result when a mixed tool batch exceeds the mutation limit."""
    middleware = MutationLimitsMiddleware(
        [
            _tool("get_experiment", "query"),
            _tool("finish_experiment", "mutation"),
            _tool("block_experiment", "mutation"),
        ]
    )

    update = middleware.after_model(
        {"messages": [_message("get_experiment", "finish_experiment", "block_experiment")]},
        None,
    )

    assert update is not None
    results = update["messages"]
    assert isinstance(results, list)
    assert len(results) == 3
    assert all(isinstance(result, ToolMessage) and result.status == "error" for result in results)
    assert "batch exceeded the mutation limit" in results[0].content


def test_mutation_limits_middleware_retries_missing_required_mutation() -> None:
    """The agent gets one corrective retry when it finishes below the minimum."""
    middleware = MutationLimitsMiddleware([_tool("finish_experiment", "mutation")], min_calls=1)

    update = middleware.after_agent({"messages": [AIMessage(content="done")]}, None)

    assert update is not None
    assert update["jump_to"] == "model"
    assert update["mutation_minimum_retry_count"] == 1


def test_mutation_limits_middleware_rejects_missing_mutation_after_retry() -> None:
    """The agent fails after its corrective retry also omits a required mutation."""
    middleware = MutationLimitsMiddleware([_tool("finish_experiment", "mutation")], min_calls=1)
    state = {
        "messages": [AIMessage(content="done")],
        "mutation_minimum_retry_count": 1,
    }

    with pytest.raises(MutationLimitError, match="at least 1 required"):
        middleware.after_agent(state, None)


def test_mutation_limits_middleware_accepts_required_success() -> None:
    """A successful mutation satisfies the configured minimum."""
    middleware = MutationLimitsMiddleware([_tool("finish_experiment", "mutation")], min_calls=1)
    state = {"messages": [_message("finish_experiment"), _result(0, success=True)]}

    assert middleware.after_agent(state, None) is None


@pytest.mark.parametrize(("min_calls", "max_calls"), [(-1, 1), (2, 1)])
def test_mutation_limits_middleware_validates_limits(min_calls: int, max_calls: int) -> None:
    """Mutation-call limits must define a valid non-negative range."""
    with pytest.raises(ValueError):
        MutationLimitsMiddleware([], min_calls=min_calls, max_calls=max_calls)


@pytest.mark.parametrize("as_blocks", [False, True], ids=["text", "mcp-text-blocks"])
def test_domain_error_does_not_consume_mutation_allowance(as_blocks: bool) -> None:
    """A domain rejection must allow correction and must not satisfy the minimum."""
    tools = [_tool("finish_experiment", "mutation")]
    middleware = MutationLimitsMiddleware(tools, min_calls=1)
    error = '{"finalized": false, "error": "Missing required metrics", "suggested_action": "Correct and retry."}'
    result = ToolMessage(
        content=[{"type": "text", "text": error}] if as_blocks else error,
        tool_call_id="call-0",
        status="success",
    )
    state = {"messages": [_message("finish_experiment"), result]}
    request = ModelRequest(model=object(), messages=[], tools=tools, state=state, runtime=None)

    def handler(filtered: ModelRequest[None]) -> ModelResponse[None]:
        assert filtered.tools == tools
        return ModelResponse(result=[AIMessage(content="done")])

    middleware.wrap_model_call(request, handler)
    assert middleware.after_agent(state, None)["mutation_minimum_retry_count"] == 1
    state["messages"].append(_message("finish_experiment", start=1))
    assert middleware.after_model(state, None) is None
    state["messages"].append(_result(1, success=True))
    assert middleware.after_agent(state, None) is None
