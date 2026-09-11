"""Tests for successful MCP mutation-call limits."""

from __future__ import annotations

import pytest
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


def test_mutation_limits_middleware_rejects_parallel_mutations() -> None:
    """Mutations exceeding the maximum are rejected before execution."""
    middleware = MutationLimitsMiddleware(
        [
            _tool("finish_experiment", "mutation"),
            _tool("block_experiment", "mutation"),
        ]
    )

    with pytest.raises(MutationLimitError, match="finish_experiment, block_experiment"):
        middleware.after_model({"messages": [_message("finish_experiment", "block_experiment")]}, None)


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


def test_mutation_limits_middleware_rejects_mutation_after_success() -> None:
    """A successful mutation consumes one call from the maximum."""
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

    with pytest.raises(MutationLimitError, match="block_experiment"):
        middleware.after_model(state, None)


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
