"""Unified manager-facing experiment workflow middleware."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from ..subagents import SubagentService
from ..subagents.middleware import _SubagentToolsMiddleware
from .middleware import _ExperimentToolsMiddleware
from .query import ExperimentQueryService
from .service import ExperimentService


class ExperimentWorkflowMiddleware(AgentMiddleware):
    """Expose one experiment-centric visibility and action surface."""

    def __init__(
        self,
        *,
        queries: ExperimentQueryService,
        experiments: ExperimentService,
        subagents: SubagentService,
    ) -> None:
        self._experiments = _ExperimentToolsMiddleware(experiments, queries)
        self._subagents = _SubagentToolsMiddleware(subagents, queries)
        self.tools = [*self._experiments.tools, *self._subagents.tools]

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """Append workflow guidance and bind assistant-thread context."""

        async def append_experiment_context(inner_request: ModelRequest[Any]) -> ModelResponse[Any]:
            return await self._experiments.awrap_model_call(inner_request, handler)

        return await self._subagents.awrap_model_call(request, append_experiment_context)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Preserve assistant-thread metadata across workflow actions."""
        return await self._subagents.awrap_tool_call(request, handler)
