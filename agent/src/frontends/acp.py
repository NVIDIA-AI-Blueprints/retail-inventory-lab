"""ACP server integration for Inventory Agent."""

from __future__ import annotations

import asyncio
import json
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
from langsmith import tracing_context

from .. import package_version
from ..agent import AgentGraph, CheckpointMessage, CheckpointSession
from ..agent.prompts import INTERRUPTED_JOBS_PROMPT_TEMPLATE, subagent_finished_prompt
from ..subagents.events import JobEnd
from ..subagents.middleware import assistant_thread_context
from ..subagents.models import SubagentJob
from ..utilities.eventbus import AssistantEvent, EventBus, RemoveListener

if TYPE_CHECKING:
    from acp import Client
    from deepagents_acp.server import AgentSessionContext

AgentFactory: TypeAlias = Callable[["AgentSessionContext"], AgentGraph]
InterruptedJobs: TypeAlias = Callable[[str], list[SubagentJob]]
SessionHistory: TypeAlias = Callable[[str], Awaitable[list[CheckpointMessage]]]
SessionLister: TypeAlias = Callable[[], Awaitable[list[CheckpointSession]]]
PromptContentBlock: TypeAlias = (
    TextContentBlock | ImageContentBlock | AudioContentBlock | ResourceContentBlock | EmbeddedResourceContentBlock
)

_LOGGER = logging.getLogger(__name__)


class ThreadAgentServerACP(AgentServerACP):  # type: ignore[misc]
    """ACP server that routes subagent lifecycle events to ACP sessions."""

    def __init__(
        self,
        agent: AgentGraph | AgentFactory,
        event_bus: EventBus,
        interrupted_jobs: InterruptedJobs | None = None,
        session_history: SessionHistory | None = None,
        session_lister: SessionLister | None = None,
        session_cwd: str | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._interrupted_jobs = interrupted_jobs
        self._session_history = session_history
        self._session_lister = session_lister
        self._session_cwd = str(Path(session_cwd).resolve()) if session_cwd is not None else None
        self._conn = cast("Client", None)
        self._pending_subagent_updates: dict[str, list[AgentMessageChunk]] = {}
        self._pending_subagent_follow_ups: dict[str, list[str]] = {}
        self._ephemeral_sessions: set[str] = set()
        self._follow_up_locks: dict[str, asyncio.Lock] = {}
        self._follow_up_tasks: set[asyncio.Task[None]] = set()
        self._remove_subagent_listener: RemoveListener | None = event_bus.listen(
            JobEnd.topic,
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
        self._ephemeral_sessions.discard(session_id)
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
        await self._flush_pending_subagent_updates(session_id)
        await self._flush_pending_subagent_follow_ups(session_id)
        await self._schedule_interrupted_jobs_notice(session_id)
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
        """Process an ACP prompt with the session id available to assistant tools."""
        with assistant_thread_context(session_id, workspace_root=self._session_cwds.get(session_id)):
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

    async def _handle_subagent_event(self, event: AssistantEvent) -> None:
        """Route subagent lifecycle events to the ACP session that launched them."""
        if not isinstance(event, JobEnd):
            return
        assistant_thread_id = event.assistant_thread_id
        if assistant_thread_id is None:
            return
        if not event.description:
            return

        follow_up_prompt = subagent_finished_prompt(event)
        update = AgentMessageChunk(
            session_update="agent_message_chunk",
            content=TextContentBlock(type="text", text=event.description),
        )

        if self._conn is None or assistant_thread_id not in self._session_cwds:
            # Cache the display update until the ACP client loads the thread.
            self._pending_subagent_updates.setdefault(assistant_thread_id, []).append(update)
            workspace_root = event.assistant_workspace_root
            if self._conn is not None and workspace_root is not None:
                self._schedule_subagent_follow_up(
                    assistant_thread_id,
                    follow_up_prompt,
                    workspace_root=workspace_root,
                )
            else:
                self._pending_subagent_follow_ups.setdefault(assistant_thread_id, []).append(follow_up_prompt)
            return

        # Resume the manager independently of the best-effort ACP notification.
        # Some clients reject unsolicited updates after the originating turn.
        self._schedule_subagent_follow_up(assistant_thread_id, follow_up_prompt)
        try:
            await self._conn.session_update(session_id=assistant_thread_id, update=update)
        except Exception:
            _LOGGER.exception(
                "Failed to send subagent completion update to ACP session %s.",
                assistant_thread_id,
            )

    async def _flush_pending_subagent_updates(self, session_id: str) -> None:
        """Send queued subagent updates for a session once the ACP client loads it."""
        if self._conn is None:
            return
        updates = self._pending_subagent_updates.pop(session_id, [])
        for update in updates:
            await self._conn.session_update(session_id=session_id, update=update)

    async def _flush_pending_subagent_follow_ups(self, session_id: str) -> None:
        """Run queued manager follow-ups for a session once the ACP client loads it."""
        if self._conn is None:
            return
        prompts = self._pending_subagent_follow_ups.pop(session_id, [])
        for prompt in prompts:
            self._schedule_subagent_follow_up(session_id, prompt)

    async def _schedule_interrupted_jobs_notice(self, session_id: str) -> None:
        """Ask the manager to notify the user about unresolved interrupted jobs."""
        if self._conn is None or self._interrupted_jobs is None:
            return
        jobs = self._interrupted_jobs(session_id)
        if not jobs:
            return
        job_context = [
            {
                "run_id": job.run_id,
                "subagent": job.subagent,
                "thread_id": job.thread_id,
                "task": job.prompt,
            }
            for job in jobs
        ]
        prompt = INTERRUPTED_JOBS_PROMPT_TEMPLATE.format(
            job_context=json.dumps(job_context, sort_keys=True),
        )
        self._schedule_subagent_follow_up(session_id, prompt)

    def _schedule_subagent_follow_up(
        self,
        session_id: str,
        prompt: str,
        workspace_root: str | None = None,
    ) -> None:
        """Schedule an independent manager follow-up after subagent completion."""
        follow_up = (
            self._run_subagent_follow_up(session_id, prompt)
            if workspace_root is None
            else self._run_subagent_follow_up(session_id, prompt, workspace_root=workspace_root)
        )
        task = asyncio.create_task(follow_up)
        self._follow_up_tasks.add(task)
        task.add_done_callback(self._handle_follow_up_done)

    def _handle_follow_up_done(self, task: asyncio.Task[None]) -> None:
        """Remove a completed follow-up task and report failures."""
        self._follow_up_tasks.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            _LOGGER.error(
                "Subagent completion follow-up failed.",
                exc_info=(type(error), error, error.__traceback__),
            )

    async def _run_subagent_follow_up(
        self,
        session_id: str,
        prompt: str,
        workspace_root: str | None = None,
    ) -> None:
        """Resume the manager agent after a subagent finishes."""
        lock = self._follow_up_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            ephemeral = workspace_root is not None and session_id not in self._session_cwds
            if ephemeral:
                self._session_cwds[session_id] = workspace_root
                self._ephemeral_sessions.add(session_id)
            # The lifecycle task inherits the dispatch run's context even though
            # that run has already ended. Start a new root so LangSmith records
            # the asynchronous manager wake-up as its own trace.
            try:
                with tracing_context(
                    parent=False,
                    tags=["subagent-completion"],
                    metadata={"assistant_thread_id": session_id},
                ):
                    await self.prompt(
                        prompt=[TextContentBlock(type="text", text=prompt)],
                        session_id=session_id,
                    )
                    if self._conn is not None:
                        await self._log_text(session_id=session_id, text="\n")
            finally:
                if ephemeral and session_id in self._ephemeral_sessions:
                    self._ephemeral_sessions.discard(session_id)
                    self._session_cwds.pop(session_id, None)
                    self._session_modes.pop(session_id, None)
                    self._session_mode_states.pop(session_id, None)
                    self._session_models.pop(session_id, None)
                    self._follow_up_locks.pop(session_id, None)


async def serve_acp(
    agent: AgentGraph | AgentFactory,
    event_bus: EventBus,
    startup: Callable[[], Awaitable[None]] | None = None,
    interrupted_jobs: InterruptedJobs | None = None,
    session_history: SessionHistory | None = None,
    session_lister: SessionLister | None = None,
    session_cwd: str | None = None,
) -> None:
    """Run the Inventory Agent as an ACP server."""
    # pyright false positive: AgentServerACP is concrete at runtime.
    acp_server = ThreadAgentServerACP(  # pyright: ignore[reportAbstractUsage]
        agent,
        event_bus=event_bus,
        interrupted_jobs=interrupted_jobs,
        session_history=session_history,
        session_lister=session_lister,
        session_cwd=session_cwd,
    )
    if startup is not None:
        await startup()
    _LOGGER.info("Starting ACP server.")
    await run_agent(acp_server)
