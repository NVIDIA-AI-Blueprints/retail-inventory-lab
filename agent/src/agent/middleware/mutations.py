# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Enforce successful MCP mutation-call limits within one agent run."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, NotRequired, cast

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse, hook_config
from langchain.agents.middleware.types import AgentState, ContextT, PrivateStateAttr, ResponseT
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.channels.untracked_value import UntrackedValue  # pyright: ignore[reportMissingTypeStubs]
from typing_extensions import override

if TYPE_CHECKING:
    from langgraph.runtime import Runtime

_MUTATION_TOOL_TAG = "mutation"
_MINIMUM_RETRY_LIMIT = 1
_MAXIMUM_RETRY_LIMIT = 3


class MutationLimitError(RuntimeError):
    """Raised when an agent violates its mutation-call limits."""


class MutationLimitsState(AgentState[ResponseT]):
    """Track corrective retries for mutation-call limits."""

    mutation_maximum_retry_count: NotRequired[Annotated[int, UntrackedValue, PrivateStateAttr]]
    mutation_minimum_retry_count: NotRequired[Annotated[int, UntrackedValue, PrivateStateAttr]]


class MutationLimitsMiddleware(AgentMiddleware[MutationLimitsState[ResponseT], ContextT, ResponseT]):
    """Require successful MCP mutation calls within configurable limits."""

    state_schema = MutationLimitsState  # type: ignore[assignment]  # pyright: ignore[reportUnannotatedClassAttribute, reportInvalidTypeForm]

    def __init__(
        self,
        tools: Sequence[BaseTool],
        min_calls: int = 0,
        max_calls: int = 1,
        mutation_tag: str = _MUTATION_TOOL_TAG,
    ) -> None:
        if min_calls < 0:
            raise ValueError("min_calls must be non-negative.")
        if max_calls < min_calls:
            raise ValueError("max_calls must be greater than or equal to min_calls.")
        self._min_calls: int = min_calls
        self._max_calls: int = max_calls
        self._mutation_tool_names: frozenset[str] = frozenset(
            tool.name for tool in tools if _tool_has_tag(tool, mutation_tag)
        )

    @override
    def wrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
    ) -> ModelResponse[ResponseT]:
        """Hide mutation tools once the run has used its successful-call allowance."""
        return handler(self._filtered_request(request))

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]],
    ) -> ModelResponse[ResponseT]:
        """Apply the same visibility limit to asynchronous model requests."""
        return await handler(self._filtered_request(request))

    def _filtered_request(self, request: ModelRequest[ContextT]) -> ModelRequest[ContextT]:
        """Derive tool visibility from this run without mutating shared tool state."""
        if self._successful_call_count(request.state.get("messages", [])) < self._max_calls:
            return request
        return request.override(
            tools=[
                tool
                for tool in request.tools
                if (tool.get("name") if isinstance(tool, dict) else tool.name) not in self._mutation_tool_names
            ]
        )

    @override
    @hook_config(can_jump_to=["model"])
    def after_model(
        self,
        state: MutationLimitsState[ResponseT],
        runtime: Runtime[ContextT],
    ) -> dict[str, object] | None:
        """Return failed tool results for requests exceeding the mutation maximum."""
        del runtime
        messages = state.get("messages", [])
        last_ai_message = next((message for message in reversed(messages) if isinstance(message, AIMessage)), None)
        if last_ai_message is None:
            return None

        mutation_calls = [
            tool_call for tool_call in last_ai_message.tool_calls if tool_call["name"] in self._mutation_tool_names
        ]
        if not mutation_calls:
            return None

        successful_calls = self._successful_call_count(messages)
        if successful_calls + len(mutation_calls) > self._max_calls:
            # Bound corrective calls independently of the normal tool-call limit.
            names = ", ".join(tool_call["name"] for tool_call in mutation_calls)
            retry_count = state.get("mutation_maximum_retry_count", 0)
            if retry_count >= _MAXIMUM_RETRY_LIMIT:
                raise MutationLimitError(
                    f"Agent exceeded the mutation maximum of {self._max_calls} again after "
                    f"{_MAXIMUM_RETRY_LIMIT} corrective retries; stopping the run. "
                    f"Rejected mutation tools: {names}."
                )
            mutation_error = (
                f"At most {self._max_calls} successful mutation calls are allowed per run; "
                f"the requested mutation batch was not executed: {names}. "
            )
            if successful_calls >= self._max_calls:
                mutation_error += (
                    f"The mutation allowance is exhausted (successful calls: {successful_calls}). "
                    f"Do not call {names} again or request any other mutation tool. "
                    "Return your final response now using the tool results already provided. "
                )
            else:
                mutation_error += (
                    f"Request at most {self._max_calls - successful_calls} mutation calls in your next batch. "
                )
            mutation_error += (
                f"Corrective retry {retry_count + 1} of {_MAXIMUM_RETRY_LIMIT}. "
                "Further violations after the final retry will stop the run."
            )
            return {
                "messages": [
                    ToolMessage(
                        content=(
                            mutation_error
                            if tool_call["name"] in self._mutation_tool_names
                            else "This tool call was not executed because its batch exceeded the mutation limit."
                        ),
                        tool_call_id=tool_call["id"],
                        name=tool_call["name"],
                        status="error",
                    )
                    for tool_call in last_ai_message.tool_calls
                ],
                "mutation_maximum_retry_count": retry_count + 1,
                "jump_to": "model",
            }
        return None

    @override
    async def aafter_model(
        self,
        state: MutationLimitsState[ResponseT],
        runtime: Runtime[ContextT],
    ) -> dict[str, object] | None:
        """Apply the synchronous mutation limit to an asynchronous model step."""
        return self.after_model(state, runtime)

    @override
    @hook_config(can_jump_to=["model"])
    def after_agent(
        self,
        state: MutationLimitsState[ResponseT],
        runtime: Runtime[ContextT],
    ) -> dict[str, object] | None:
        """Retry once when the agent finishes below its successful mutation minimum."""
        del runtime
        successful_calls = self._successful_call_count(state.get("messages", []))
        if successful_calls >= self._min_calls:
            return None

        retry_count = state.get("mutation_minimum_retry_count", 0)
        if retry_count >= _MINIMUM_RETRY_LIMIT:
            raise MutationLimitError(
                f"Agent finished with {successful_calls} successful mutation calls; "
                f"at least {self._min_calls} required."
            )
        return {
            "messages": [
                HumanMessage(
                    content=f"You must successfully call at least {self._min_calls} mutation tool before finishing."
                )
            ],
            "mutation_minimum_retry_count": retry_count + 1,
            "jump_to": "model",
        }

    @override
    async def aafter_agent(
        self,
        state: MutationLimitsState[ResponseT],
        runtime: Runtime[ContextT],
    ) -> dict[str, object] | None:
        """Apply the synchronous mutation minimum to an asynchronous agent run."""
        return self.after_agent(state, runtime)

    def _successful_call_count(self, messages: Sequence[object]) -> int:
        """Count distinct mutation calls with successful tool results."""
        mutation_call_ids = {
            tool_call["id"]
            for message in messages
            if isinstance(message, AIMessage)
            for tool_call in message.tool_calls
            if tool_call["name"] in self._mutation_tool_names
        }
        return len(
            {
                message.tool_call_id
                for message in messages
                if isinstance(message, ToolMessage)
                and message.tool_call_id in mutation_call_ids
                and _mutation_succeeded(message)
            }
        )


def _mutation_succeeded(message: ToolMessage) -> bool:
    """Distinguish successful MCP transport from a rejected domain operation."""
    if message.status != "success":
        return False

    # Arena returns corrective domain errors as JSON text, including MCP text blocks.
    blocks = [message.content] if isinstance(message.content, str) else message.content
    for block in blocks:
        text = block if isinstance(block, str) else block.get("text")
        if not isinstance(text, str):
            continue
        try:
            payload = json.loads(text)
        except ValueError:
            continue
        if isinstance(payload, dict) and payload.get("error") is not None:
            return False
    return True


def _tool_has_tag(tool: BaseTool, tag: str) -> bool:
    """Return whether a LangChain MCP tool contains a FastMCP tag."""
    if tool.metadata is None:
        return False
    mcp_meta_value = tool.metadata.get("_meta")
    if not isinstance(mcp_meta_value, Mapping):
        return False
    mcp_meta = cast(Mapping[str, object], mcp_meta_value)
    fastmcp_meta_value = mcp_meta.get("fastmcp")
    if not isinstance(fastmcp_meta_value, Mapping):
        return False
    fastmcp_meta = cast(Mapping[str, object], fastmcp_meta_value)
    tags = fastmcp_meta.get("tags")
    return isinstance(tags, list) and tag in tags
