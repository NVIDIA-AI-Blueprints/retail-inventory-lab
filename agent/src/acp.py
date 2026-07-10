"""ACP server integration for the inventory-lab policy discovery agent."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeAlias, cast

from acp.schema import (
    ClientCapabilities,
    HttpMcpServer,
    Implementation,
    InitializeResponse,
    McpServerStdio,
    NewSessionResponse,
    SseMcpServer,
)
from deepagents_acp.server import AgentServerACP  # type: ignore[import-untyped]

from acp import run_agent

from .agent import AgentGraph, build_agent_graph
from .checkpointer import build_checkpointer

if TYPE_CHECKING:
    from deepagents_acp.server import AgentSessionContext

AgentFactory: TypeAlias = Callable[["AgentSessionContext"], AgentGraph]


class ThreadAgentServerACP(AgentServerACP):  # type: ignore[misc]
    """ACP server that can bind new ACP sessions to an existing thread ID."""

    def __init__(self, agent: AgentGraph | AgentFactory, thread_id: str | None) -> None:
        self._thread_id = thread_id
        super().__init__(agent)

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: ClientCapabilities | None = None,
        client_info: Implementation | None = None,
        **kwargs: Any,
    ) -> InitializeResponse:
        """Initialize the ACP server with stable agent metadata."""
        response = cast(
            InitializeResponse,
            await super().initialize(
                protocol_version=protocol_version,
                client_capabilities=client_capabilities,
                client_info=client_info,
                **kwargs,
            ),
        )
        return response.model_copy(
            update={
                "agent_info": Implementation(
                    name="inventory-lab-agent",
                    title="Inventory Lab Agent",
                    version="0.1.0",
                )
            }
        )

    async def new_session(
        self,
        cwd: str,
        mcp_servers: list[HttpMcpServer | SseMcpServer | McpServerStdio] | None = None,
        **kwargs: Any,
    ) -> NewSessionResponse:
        """Create an ACP session, using the configured thread ID when provided."""
        response = cast(NewSessionResponse, await super().new_session(cwd=cwd, mcp_servers=mcp_servers, **kwargs))
        if self._thread_id is None or response.session_id == self._thread_id:
            return response

        self._session_cwds[self._thread_id] = self._session_cwds.pop(response.session_id, cwd)
        if response.session_id in self._session_modes:
            self._session_modes[self._thread_id] = self._session_modes.pop(response.session_id)
        if response.session_id in self._session_mode_states:
            self._session_mode_states[self._thread_id] = self._session_mode_states.pop(response.session_id)
        if response.session_id in self._session_models:
            self._session_models[self._thread_id] = self._session_models.pop(response.session_id)

        return response.model_copy(update={"session_id": self._thread_id})


async def serve_acp(thread_id: str | None) -> None:
    """Run the policy discovery agent as an ACP server."""
    checkpointer = await build_checkpointer()

    def agent_factory(context: AgentSessionContext) -> AgentGraph:
        return build_agent_graph(checkpointer, cwd=context.cwd)

    # pyright false positive: AgentServerACP is concrete at runtime.
    acp_server = ThreadAgentServerACP(agent_factory, thread_id=thread_id)  # pyright: ignore[reportAbstractUsage]
    await run_agent(acp_server)
