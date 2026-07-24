"""ACP server integration for Inventory Agent."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias, cast

from acp import run_agent
from acp.schema import (
    AcpMcpServer,
    AgentCapabilities,
    AgentMessageChunk,
    AudioContentBlock,
    ClientCapabilities,
    EmbeddedResourceContentBlock,
    HttpMcpServer,
    ImageContentBlock,
    Implementation,
    InitializeResponse,
    ListSessionsResponse,
    LoadSessionResponse,
    McpServerStdio,
    NewSessionResponse,
    PromptResponse,
    ResourceContentBlock,
    SessionCapabilities,
    SessionInfo,
    SessionListCapabilities,
    SseMcpServer,
    TextContentBlock,
    UserMessageChunk,
)
from deepagents_acp.server import AgentServerACP  # type: ignore[import-untyped]

from .. import package_version
from ..agent import AgentGraph, CheckpointMessage, CheckpointSession

if TYPE_CHECKING:
    from acp import Client
    from deepagents_acp.server import AgentSessionContext

AgentFactory: TypeAlias = Callable[["AgentSessionContext"], AgentGraph]
SessionHistory: TypeAlias = Callable[[str], Awaitable[list[CheckpointMessage]]]
SessionLister: TypeAlias = Callable[[], Awaitable[list[CheckpointSession]]]
PromptContentBlock: TypeAlias = (
    TextContentBlock | ImageContentBlock | AudioContentBlock | ResourceContentBlock | EmbeddedResourceContentBlock
)

_LOGGER = logging.getLogger(__name__)


class ThreadAgentServerACP(AgentServerACP):  # type: ignore[misc]
    """ACP server that presents core-owned manager threads to ACP clients."""

    def __init__(
        self,
        agent: AgentGraph | AgentFactory,
        session_history: SessionHistory | None = None,
        session_lister: SessionLister | None = None,
        session_cwd: str | None = None,
    ) -> None:
        self._session_history = session_history
        self._session_lister = session_lister
        self._session_cwd = str(Path(session_cwd).resolve()) if session_cwd is not None else None
        self._conn: Client | None = None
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
        capabilities = (response.agent_capabilities or AgentCapabilities()).model_copy(update={"load_session": True})
        if self._session_lister is not None and self._session_cwd is not None:
            session_capabilities = (capabilities.session_capabilities or SessionCapabilities()).model_copy(
                update={"list": SessionListCapabilities()},
            )
            capabilities = capabilities.model_copy(update={"session_capabilities": session_capabilities})
        return response.model_copy(
            update={
                "agent_capabilities": capabilities,
                "agent_info": Implementation(
                    name="inventory-agent",
                    title="Inventory Agent",
                    version=package_version(),
                ),
            }
        )

    async def list_sessions(
        self,
        cwd: str | None = None,
        cursor: str | None = None,
        **kwargs: Any,
    ) -> ListSessionsResponse:
        """List persisted LangGraph threads for the current project."""
        del cursor, kwargs
        if self._session_lister is None or self._session_cwd is None:
            return ListSessionsResponse(sessions=[])
        if cwd is not None and str(Path(cwd).resolve()) != self._session_cwd:
            return ListSessionsResponse(sessions=[])

        sessions = await self._session_lister()
        return ListSessionsResponse(
            sessions=[
                SessionInfo(
                    session_id=session.thread_id,
                    cwd=self._session_cwd,
                    title=session.first_request or None,
                    field_meta={"checkpointCount": session.checkpoint_count},
                )
                for session in sessions
            ]
        )

    async def new_session(
        self,
        cwd: str,
        mcp_servers: list[HttpMcpServer | SseMcpServer | McpServerStdio] | None = None,
        **kwargs: Any,
    ) -> NewSessionResponse:
        """Create an ACP session with a generated session id."""
        return cast(NewSessionResponse, await super().new_session(cwd=cwd, mcp_servers=mcp_servers, **kwargs))

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: list[HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio] | None = None,
        additional_directories: list[str] | None = None,
        **kwargs: Any,
    ) -> LoadSessionResponse | None:
        """Load an existing LangGraph thread as an ACP session."""
        new_session = await self.new_session(
            cwd=cwd,
            mcp_servers=cast(list[HttpMcpServer | SseMcpServer | McpServerStdio] | None, mcp_servers),
            additional_directories=additional_directories,
            **kwargs,
        )
        generated_session_id = new_session.session_id
        if generated_session_id != session_id:
            self._session_cwds[session_id] = self._session_cwds.pop(generated_session_id, cwd)
            if generated_session_id in self._session_modes:
                self._session_modes[session_id] = self._session_modes.pop(generated_session_id)
            if generated_session_id in self._session_mode_states:
                self._session_mode_states[session_id] = self._session_mode_states.pop(generated_session_id)
            if generated_session_id in self._session_models:
                self._session_models[session_id] = self._session_models.pop(generated_session_id)

        await self._replay_session_history(session_id)
        return LoadSessionResponse(
            modes=new_session.modes,
            config_options=new_session.config_options,
        )

    async def _replay_session_history(self, session_id: str) -> None:
        """Replay persisted conversation messages while loading an ACP session."""
        if self._conn is None or self._session_history is None:
            return
        for message in await self._session_history(session_id):
            content = TextContentBlock(type="text", text=message.content)
            update = (
                UserMessageChunk(
                    session_update="user_message_chunk",
                    content=content,
                    message_id=message.message_id,
                )
                if message.role == "user"
                else AgentMessageChunk(
                    session_update="agent_message_chunk",
                    content=content,
                    message_id=message.message_id,
                )
            )
            await self._conn.session_update(session_id=session_id, update=update)

    async def prompt(
        self,
        prompt: list[PromptContentBlock],
        session_id: str,
        message_id: str | None = None,
        **kwargs: Any,
    ) -> PromptResponse:
        """Process an ACP prompt and log failures with session context."""
        try:
            return cast(
                PromptResponse,
                await super().prompt(
                    prompt=prompt,
                    session_id=session_id,
                    message_id=message_id,
                    **kwargs,
                ),
            )
        except Exception:
            _LOGGER.exception("ACP prompt failed for session %s.", session_id)
            raise


async def serve_acp(
    agent: AgentGraph | AgentFactory,
    startup: Callable[[], Awaitable[None]] | None = None,
    session_history: SessionHistory | None = None,
    session_lister: SessionLister | None = None,
    session_cwd: str | None = None,
) -> None:
    """Run the Inventory Agent as an ACP server."""
    # pyright false positive: AgentServerACP is concrete at runtime.
    acp_server = ThreadAgentServerACP(  # pyright: ignore[reportAbstractUsage]
        agent,
        session_history=session_history,
        session_lister=session_lister,
        session_cwd=session_cwd,
    )
    if startup is not None:
        await startup()
    _LOGGER.info("Starting ACP server.")
    await run_agent(acp_server)
