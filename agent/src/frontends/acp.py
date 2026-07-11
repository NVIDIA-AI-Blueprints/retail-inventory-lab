"""ACP server integration for Inventory Lab Assistant."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeAlias, cast

from acp import run_agent
from acp.schema import (
    AcpMcpServer,
    AgentMessageChunk,
    AgentThoughtChunk,
    ClientCapabilities,
    HttpMcpServer,
    Implementation,
    InitializeResponse,
    LoadSessionResponse,
    McpServerStdio,
    NewSessionResponse,
    SseMcpServer,
    TextContentBlock,
)
from deepagents_acp.server import AgentServerACP  # type: ignore[import-untyped]

from ..agent import AgentGraph
from ..subagents.middleware import ASSISTANT_THREAD_ID_METADATA_KEY
from ..utilities import AssistantEvent, EventBus, RemoveListener

if TYPE_CHECKING:
    from deepagents_acp.server import AgentSessionContext

AgentFactory: TypeAlias = Callable[["AgentSessionContext"], AgentGraph]


class ThreadAgentServerACP(AgentServerACP):  # type: ignore[misc]
    """ACP server that routes subagent lifecycle events to ACP sessions."""

    def __init__(self, agent: AgentGraph | AgentFactory, event_bus: EventBus) -> None:
        self._event_bus = event_bus
        self._remove_subagent_listener: RemoveListener | None = event_bus.listen(
            "subagents.*",
            self._handle_subagent_event,
        )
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
                    name="inventory-lab-assistant",
                    title="Inventory Lab Assistant",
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

        return LoadSessionResponse(
            modes=new_session.modes,
            config_options=new_session.config_options,
        )

    async def _handle_subagent_event(self, event: AssistantEvent) -> None:
        """Route subagent lifecycle events to the ACP session that launched them."""
        assistant_thread_id = _assistant_thread_id(event)
        if assistant_thread_id is None or assistant_thread_id not in self._session_cwds:
            return

        conn = getattr(self, "_conn", None)
        if conn is None:
            return

        text = _subagent_event_text(event)
        if text is None:
            return

        update: AgentMessageChunk | AgentThoughtChunk
        if event.topic == "subagents.job-end":
            update = AgentMessageChunk(
                session_update="agent_message_chunk",
                content=TextContentBlock(type="text", text=text),
            )
        else:
            update = AgentThoughtChunk(
                session_update="agent_thought_chunk",
                content=TextContentBlock(type="text", text=text),
            )
        await conn.session_update(session_id=assistant_thread_id, update=update)


def _assistant_thread_id(event: AssistantEvent) -> str | None:
    """Return the manager ACP thread id from a subagent lifecycle event."""
    launch_metadata = event.payload.get("launch_metadata")
    if not isinstance(launch_metadata, dict):
        return None
    assistant_thread_id = launch_metadata.get(ASSISTANT_THREAD_ID_METADATA_KEY)
    if not isinstance(assistant_thread_id, str) or not assistant_thread_id:
        return None
    return assistant_thread_id


def _subagent_event_text(event: AssistantEvent) -> str | None:
    """Build a short model-thinking status update for a subagent lifecycle event."""
    subagent = _event_text_value(event, "subagent", "subagent")
    run_id = _event_text_value(event, "run_id", None)
    thread_id = _event_text_value(event, "thread_id", None)
    status = _event_text_value(event, "status", None)

    if event.topic == "subagents.job-queue":
        return f"{subagent} subagent job queued{_job_fragment(run_id)}."
    if event.topic == "subagents.job-start":
        return f"{subagent} subagent job started{_job_fragment(run_id)}."
    if event.topic == "subagents.job-end":
        status_fragment = f" with status {status}" if status else ""
        return f"{subagent} subagent job finished{_job_fragment(run_id)}{status_fragment}."
    if event.topic == "subagents.job-stop":
        thread_fragment = f" for thread {thread_id}" if thread_id else ""
        return f"{subagent} subagent job stopped{thread_fragment}."
    return None


def _event_text_value(event: AssistantEvent, key: str, default: str | None) -> str | None:
    """Return a scalar event payload value as text."""
    value = event.payload.get(key)
    if isinstance(value, str) and value:
        return value
    return default


def _job_fragment(run_id: str | None) -> str:
    """Return a parenthetical job id fragment."""
    return f" ({run_id})" if run_id else ""


async def serve_acp(
    agent: AgentGraph | AgentFactory,
    event_bus: EventBus,
) -> None:
    """Run the Inventory Lab Assistant as an ACP server."""
    # pyright false positive: AgentServerACP is concrete at runtime.
    acp_server = ThreadAgentServerACP(  # pyright: ignore[reportAbstractUsage]
        agent,
        event_bus=event_bus,
    )
    await run_agent(acp_server)
