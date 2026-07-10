"""ACP server integration for the inventory-lab policy discovery agent."""

from __future__ import annotations

from typing import Any, cast

from acp.schema import HttpMcpServer, McpServerStdio, NewSessionResponse, SseMcpServer
from deepagents_acp.server import AgentServerACP  # type: ignore[import-untyped]

from acp import run_agent

from .agent import AgentGraph


class ThreadAgentServerACP(AgentServerACP):  # type: ignore[misc]
    """ACP server that can bind new ACP sessions to an existing thread ID."""

    def __init__(self, agent: AgentGraph, thread_id: str | None) -> None:
        self._thread_id = thread_id
        super().__init__(agent)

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


async def serve_acp(agent: AgentGraph, thread_id: str | None) -> None:
    """Run the policy discovery agent as an ACP server."""
    # pyright false positive: AgentServerACP is concrete at runtime.
    acp_server = ThreadAgentServerACP(agent, thread_id=thread_id)  # pyright: ignore[reportAbstractUsage]
    await run_agent(acp_server)
