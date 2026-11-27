# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ACP-backed subagent runtime abstractions."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Awaitable, Iterable
from contextlib import AbstractAsyncContextManager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias, TypeVar

from acp import PROTOCOL_VERSION
from acp.exceptions import RequestError
from acp.schema import (
    AcpMcpServer,
    AgentCapabilities,
    ClientCapabilities,
    HttpHeader,
    HttpMcpServer,
    Implementation,
    InitializeResponse,
    McpServerStdio,
    SessionCapabilities,
    SseMcpServer,
    TextContentBlock,
)

from ..... import config as inventory_config
from .....config import ACPBackendConfig
from ...errors import SubagentNotConnectedError
from ...models import SubagentJob
from ...prompts import build_subagent_prompt
from ..protocol import (
    SteeringResult,
    SteeringStatus,
    SubagentActivitySink,
    SubagentReconciliation,
    SubagentReconciliationAction,
    SubagentRunState,
    SubagentSessionContext,
    SubagentStatus,
    SubagentTurnResult,
    SubagentTurnState,
)
from .client import _ACPBackendClient
from .process import spawn_isolated_agent_process

if TYPE_CHECKING:
    from asyncio.subprocess import Process

    from acp.client import ClientSideConnection

_ESSENTIAL_ENV_VARS = ("PATH", "HOME", "SHELL", "USER", "TMPDIR", inventory_config.AGENT_ROOT_ENV_VAR)
_MAX_STDERR_CHARS = 16_000
# Codex ACP opens new sessions in this mode, before Arena selects the mode explicitly.
_INITIAL_AGENT_MODE_ENV_VAR = "INITIAL_AGENT_MODE"
# Standard title request without an SDK wrapper; it is sent through the raw connection.
_SET_TITLE_METHOD = "session/set_title"
# Generous enough for a first `npx -y` run, which downloads the adapter before it answers.
_START_TIMEOUT_SECONDS = 300
# Pre-standard extension; the SDK adds the leading underscore to the wire method.
_STEERING_METHOD = "session/steering"
# The caller of a steering request is an API request, so an agent that does not answer must not hold it for long.
_STEERING_TIMEOUT_SECONDS = 10
_METHOD_NOT_FOUND = -32601
_SESSION_SETUP_TIMEOUT_SECONDS = 60
_SESSION_REQUEST_TIMEOUT_SECONDS = 10
# A process that left the agent's process group can keep stderr open; stop reading after this.
_STDERR_DRAIN_TIMEOUT_SECONDS = 2
_DECLINE_CORRECTION_LIMIT = 2
_DECLINE_CORRECTION_PROMPT = (
    "Commands that need approval and file edits are not available; "
    "continue using read-only access and finish the task."
)
_DECLINE_CORRECTION_NOTICE = (
    "Arena declined an action that needs approval; asking the agent to continue with read-only access."
)
_DECLINE_FAILURE = (
    "The agent ended its turn after Arena declined an action that needs approval, "
    f"including after {_DECLINE_CORRECTION_LIMIT} requests to continue with read-only access. "
    "Commands that need approval and file edits are not available to this agent."
)
_LOGGER = logging.getLogger(__name__)

_McpServerDescriptor: TypeAlias = HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio
_Result = TypeVar("_Result")


@dataclass(slots=True)
class ACPSubagentBackend:
    """Backend for a command-launched ACP subagent.

    One agent process serves every session of this backend and is started
    again when it has exited. Isolated sessions get their own working
    directory and MCP servers from the session context and are released when
    their run ends.
    """

    name: str
    config: ACPBackendConfig
    description: str
    _client: _ACPBackendClient = field(init=False)
    _process_context: AbstractAsyncContextManager[tuple[ClientSideConnection, Process]] | None = None
    _process: Process | None = None
    _conn: ClientSideConnection | None = None
    _init_response: InitializeResponse | None = None
    _connect_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _stderr_task: asyncio.Task[None] | None = None
    _stderr_chunks: list[str] = field(default_factory=list)
    _active_threads: set[str] = field(default_factory=set)
    _known_threads: set[str] = field(default_factory=set)
    _stop_requested: set[str] = field(default_factory=set)
    _steering_blocked: bool = False
    _workspace_root: Path = field(default_factory=Path.cwd)

    def __post_init__(self) -> None:
        """Build client callbacks from the validated backend policy."""
        self._client = _ACPBackendClient(self.config.permission_policy)

    @property
    def type(self) -> Literal["acp"]:
        """Return the configured backend type."""
        return "acp"

    @property
    def resumable(self) -> bool:
        """Return whether existing ACP threads may be resumed."""
        return self.config.resumable

    def prepare_prompt(self, launch_metadata: dict[str, object]) -> str:
        """Save no prompt; each invocation builds the instructions from the saved job."""
        del launch_metadata
        return ""

    async def new(self, context: SubagentSessionContext | None = None) -> str:
        """Start a new ACP session and return its thread ID.

        A context can give the session its own working directory, add HTTP MCP
        servers to it, and name it. A session whose configuration fails is
        released so that it does not linger in the agent.
        """
        context = context or SubagentSessionContext()
        conn = await self._ensure_connected()
        cwd = str(context.cwd if context.cwd is not None else self._workspace_root)
        servers = self._mcp_server_descriptors(context)
        session = await self._call(
            conn, "session creation", conn.new_session(cwd=cwd, mcp_servers=servers), _SESSION_SETUP_TIMEOUT_SECONDS,
        )
        session_id = session.session_id
        self._known_threads.add(session_id)
        if context.mcp_servers:
            self._client.set_injected_mcp_servers(session_id, (server.name for server in context.mcp_servers))
        try:
            if context.on_created is not None:
                # The agent can report activity, such as MCP startup failures, while Arena configures the session.
                context.on_created(session_id)
            await self._configure_session(conn, session_id, read_only=context.read_only)
            if context.title:
                await self._set_session_title(conn, session_id, context.title)
        except BaseException:
            with suppress(Exception):
                await self.release(session_id)
            raise
        return session_id

    async def resume(self, thread_id: str, *, read_only: bool = False) -> str:
        """Resume an ACP session and return its thread ID.

        When the agent cannot load sessions, or rejects loading this one, a
        new session takes its place and its ID is returned instead. The
        connection is checked first: a new agent process has not loaded the
        sessions of the one it replaced.
        """
        conn = await self._ensure_connected()
        if thread_id in self._known_threads:
            return thread_id
        capabilities = self._agent_capabilities()
        if capabilities is None or not capabilities.load_session:
            _LOGGER.warning("ACP backend %s cannot load sessions; starting a new one for %s.", self.name, thread_id)
            return await self.new(SubagentSessionContext(read_only=read_only))
        load = conn.load_session(cwd=str(self._workspace_root), session_id=thread_id)
        try:
            await self._call(conn, "session load", load, _SESSION_SETUP_TIMEOUT_SECONDS)
        except RuntimeError as exc:
            if not isinstance(exc.__cause__, RequestError):
                raise
            _LOGGER.warning("ACP backend %s starts a new session instead of %s: %s", self.name, thread_id, exc)
            return await self.new(SubagentSessionContext(read_only=read_only))
        await self._configure_session(conn, thread_id, read_only=read_only)
        self._known_threads.add(thread_id)
        return thread_id

    async def release(self, thread_id: str) -> None:
        """Drop a session after its run ended.

        The session is deleted when the agent advertises deletion, otherwise
        closed when it advertises closing. A session from an earlier agent
        process is only forgotten; releasing never starts an agent process.
        """
        known = thread_id in self._known_threads
        self._known_threads.discard(thread_id)
        self._active_threads.discard(thread_id)
        self._stop_requested.discard(thread_id)
        self._client.forget_session(thread_id)
        conn = self._conn
        capabilities = self._session_capabilities()
        if conn is None or not known or capabilities is None:
            return
        try:
            if capabilities.delete is not None:
                await asyncio.wait_for(conn.delete_session(session_id=thread_id), _SESSION_REQUEST_TIMEOUT_SECONDS)
            elif capabilities.close is not None:
                await asyncio.wait_for(conn.close_session(session_id=thread_id), _SESSION_REQUEST_TIMEOUT_SECONDS)
        except Exception as exc:
            _LOGGER.warning("Unable to release ACP session %s of subagent %s: %s", thread_id, self.name, exc)

    async def invoke(self, job: SubagentJob) -> SubagentTurnResult:
        """Render the saved job through the shared prompt builder and invoke ACP."""
        if job.thread_id is None:
            raise ValueError(f"Subagent job {job.run_id} has no thread ID.")
        return await self.prompt(job.thread_id, build_subagent_prompt(job))

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Send an ACP prompt and return when its turn ends.

        Only ``end_turn`` completes the turn and ``cancelled`` cancels it; a
        refused or truncated turn fails. An agent may end a turn as cancelled
        after the deny policy declines one of its requests. Arena then asks
        it, on the same session, to continue without that access, at most
        twice, and reports a turn that still ends that way as failed. Turns
        ended through ``stop`` remain cancelled.
        """
        conn = await self._ensure_connected()
        self._active_threads.add(thread_id)
        self._stop_requested.discard(thread_id)
        self._client.clear_output(thread_id)
        text = message
        corrections = 0
        try:
            while True:
                self._client.begin_turn(thread_id)
                turn = conn.prompt(session_id=thread_id, prompt=[TextContentBlock(text=text)])
                response = await self._call(conn, "prompt", turn)
                if not self._ended_by_own_decline(thread_id, response.stop_reason):
                    break
                if corrections >= _DECLINE_CORRECTION_LIMIT:
                    return SubagentTurnResult(thread_id=thread_id, state="failed", output=_DECLINE_FAILURE)
                corrections += 1
                _LOGGER.info(
                    "ACP backend %s re-prompts session %s after declining an approval (%d of %d).",
                    self.name, thread_id, corrections, _DECLINE_CORRECTION_LIMIT,
                )
                self._client.emit_progress(thread_id, _DECLINE_CORRECTION_NOTICE)
                self._client.clear_output(thread_id)
                text = _DECLINE_CORRECTION_PROMPT
        finally:
            self._active_threads.discard(thread_id)
        reason = response.stop_reason
        output = self._client.output_text(thread_id)
        if reason not in ("end_turn", "cancelled"):
            failure = f"The agent ended its turn with stop reason {reason}."
            return SubagentTurnResult(
                thread_id=thread_id, state="failed", output=f"{failure}\n\n{output}" if output else failure,
            )
        state: SubagentTurnState = "completed" if reason == "end_turn" else "cancelled"
        return SubagentTurnResult(
            thread_id=thread_id, state=state, output=output or f"ACP subagent finished with stop reason {reason}.",
        )

    def _ended_by_own_decline(self, thread_id: str, stop_reason: object) -> bool:
        """Return whether a turn was cancelled by the agent after Arena declined a request."""
        return (
            stop_reason == "cancelled"
            and thread_id not in self._stop_requested
            and self._client.declined_during_turn(thread_id)
        )

    async def reconcile(self, job: SubagentJob) -> SubagentReconciliation:
        """Interrupt a run that a restart ended; an ACP turn never outlives its agent process."""
        del job
        return SubagentReconciliation(SubagentReconciliationAction.INTERRUPT, "Arena restarted during this run.")

    def supports_steering(self) -> bool:
        """Return whether this connection advertised ``_meta.steering.supported`` and has kept the steering contract.

        Capabilities belong to one process generation: a closed or restarted
        connection starts without them, and no adapter name implies support.
        An adapter that answered ``startedNewTurn`` ignored the request not to
        start a turn, so it takes no more steering until it reconnects.
        """
        meta = self._init_response.field_meta if self._init_response is not None else None
        steering = meta.get("steering") if isinstance(meta, dict) else None
        return (
            self._conn is not None
            and not self._steering_blocked
            and isinstance(steering, dict)
            and steering.get("supported") is True
        )

    async def steer(self, thread_id: str, text: str) -> SteeringResult:
        """Send text into the turn running on a thread through ``session/steering``.

        Nothing is sent unless this connection advertised steering and the
        thread has an active prompt that is not being stopped. The request asks
        the adapter not to start a turn when it is idle. Nothing is retried: a
        failure after sending is reported as unconfirmed, so one message is
        never delivered twice. An accepted message was taken by the adapter,
        which does not mean the agent has read it. Each outcome is logged
        without the text.
        """
        result = await self._steer(thread_id, text)
        _LOGGER.info("ACP backend %s steering of session %s: %s.", self.name, thread_id, result.status.value)
        return result

    async def _steer(self, thread_id: str, text: str) -> SteeringResult:
        """Send one steering request and describe its outcome; details are fixed sentences, never adapter text."""
        conn = self._conn
        if conn is None or not self.supports_steering():
            return SteeringResult(SteeringStatus.UNSUPPORTED, f"ACP agent {self.name} cannot be steered.")
        if thread_id in self._stop_requested:
            return SteeringResult(SteeringStatus.NOT_DELIVERED, "The run is being stopped.")
        if thread_id not in self._active_threads:
            return SteeringResult(SteeringStatus.NOT_DELIVERED, "Its turn is not running.")
        params: dict[str, object] = {
            "sessionId": thread_id,
            "prompt": [{"type": "text", "text": text}],
            "_meta": {"steering": {"idleBehavior": "promptRequired"}},
        }
        try:
            response = await asyncio.wait_for(conn.ext_method(_STEERING_METHOD, params), _STEERING_TIMEOUT_SECONDS)
        except RequestError as exc:
            if exc.code == _METHOD_NOT_FOUND:
                _LOGGER.warning(
                    "ACP agent %s advertised steering but does not have the method.", self._agent_label(),
                )
                return SteeringResult(SteeringStatus.UNSUPPORTED, f"ACP agent {self.name} rejected steering.")
            _LOGGER.warning("ACP backend %s: the agent rejected a steering request: %s", self.name, exc)
            return SteeringResult(SteeringStatus.NOT_DELIVERED, "The agent rejected the message.")
        except TimeoutError:
            return SteeringResult(SteeringStatus.UNCONFIRMED, "The agent did not answer in time.")
        except ConnectionError:
            return SteeringResult(SteeringStatus.UNCONFIRMED, "The connection to the agent was lost.")
        outcome = response.get("outcome") if isinstance(response, dict) else None
        if outcome == "injected":
            return SteeringResult(SteeringStatus.INJECTED)
        if outcome == "promptRequired":
            return SteeringResult(
                SteeringStatus.NOT_DELIVERED,
                "The agent had no running turn that could take it; its turn may have ended or be waiting for approval.",
            )
        if outcome == "startedNewTurn":
            # The adapter ignored idleBehavior, so it cannot be trusted with further steering on this connection.
            if conn is self._conn:
                self._steering_blocked = True
            _LOGGER.warning(
                "ACP agent %s started a turn for a steering request instead of refusing it; "
                "Arena sends it no more steering until it reconnects.", self._agent_label(),
            )
            return SteeringResult(
                SteeringStatus.PROTOCOL_MISMATCH,
                "The agent started a turn of its own instead of steering the running one.",
            )
        if outcome == "failed":
            return SteeringResult(SteeringStatus.NOT_DELIVERED, "The agent could not apply the message.")
        _LOGGER.warning("ACP backend %s: unrecognized steering response: %.200r", self.name, response)
        return SteeringResult(SteeringStatus.UNCONFIRMED, "The agent answered in a way that Arena does not recognize.")

    def _agent_label(self) -> str:
        """Name the connected agent build for diagnostics."""
        info = self._init_response.agent_info if self._init_response is not None else None
        return f"{self.name} ({info.name} {info.version})" if info is not None else self.name

    async def stop(self, thread_id: str) -> None:
        """Interrupt a running ACP turn; without a connected agent there is nothing to cancel."""
        self._client.cancel_permissions(thread_id)
        self._stop_requested.add(thread_id)
        conn = self._conn
        if conn is not None:
            try:
                await conn.cancel(session_id=thread_id)
            except ConnectionError:
                _LOGGER.debug("ACP backend %s lost its connection while cancelling %s.", self.name, thread_id)
        self._active_threads.discard(thread_id)

    async def close(self) -> None:
        """Close the ACP subprocess when one is running.

        Connection and session state is cleared before awaiting the process,
        so a concurrent close, or a connection started meanwhile, neither
        reuses the old process nor loses the sessions of the new one.
        """
        self._client.cancel_permissions()
        process_context = self._process_context
        stderr_task = self._stderr_task
        self._process_context = None
        self._process = None
        self._stderr_task = None
        self._conn = None
        self._init_response = None
        self._steering_blocked = False
        self._stop_requested.clear()
        self._active_threads.clear()
        self._known_threads.clear()
        if process_context is None:
            return
        try:
            await process_context.__aexit__(None, None, None)
        finally:
            if stderr_task is not None:
                with suppress(TimeoutError):
                    await asyncio.wait_for(stderr_task, _STDERR_DRAIN_TIMEOUT_SECONDS)
        _LOGGER.info("Closed ACP backend %s.", self.name)

    def status(self) -> SubagentStatus:
        """Return the current ACP backend status."""
        state: SubagentRunState = "idle"
        detail: str | None = None if self._conn is not None else "ACP process is not connected"
        if self._process is not None and self._process.returncode is not None:
            state, detail = "unavailable", f"ACP process exited with code {self._process.returncode}"
        elif self._active_threads:
            state, detail = "running", f"{len(self._active_threads)} ACP thread(s) running"
        return SubagentStatus(
            name=self.name,
            type=self.type,
            state=state,
            active_thread_id=min(self._active_threads, default=None),
            detail=detail,
        )

    def set_workspace_root(self, workspace_root: Path) -> None:
        """Set the root directory used for ACP process and session operations."""
        self._workspace_root = workspace_root

    def set_activity_sink(self, sink: SubagentActivitySink | None) -> None:
        """Set the callback for live ACP activity."""
        self._client.set_activity_sink(sink)

    async def resolve_permission(self, thread_id: str, permission_id: str, option_id: str) -> None:
        """Forward a user choice to the pending ACP client request."""
        self._client.resolve_permission(thread_id, permission_id, option_id)

    async def _ensure_connected(self) -> ClientSideConnection:
        """Start the ACP subprocess once, even for concurrent callers, and again after it exited."""
        async with self._connect_lock:
            if self._process is not None and self._process.returncode is not None:
                code = self._process.returncode
                await self.close()
                _LOGGER.warning("%s", self._error_message("agent process", f"exited with code {code}; restarting it"))
            if self._conn is not None:
                return self._conn
            return await self._connect()

    async def _connect(self) -> ClientSideConnection:
        """Spawn the agent, initialize it, and keep what the connection advertises."""
        self._stderr_chunks.clear()
        process_context = spawn_isolated_agent_process(
            self._client,
            self.config.command,
            *self.config.args,
            env=self._process_env(),
            cwd=self._workspace_root,
        )
        conn, process = await process_context.__aenter__()
        self._process_context = process_context
        self._process = process
        if process.stderr is not None:
            self._stderr_task = asyncio.create_task(self._capture_stderr(process.stderr))
        try:
            initialized = await asyncio.wait_for(
                conn.initialize(
                    protocol_version=PROTOCOL_VERSION,
                    client_capabilities=ClientCapabilities(),
                    client_info=Implementation(name=f"inventory-lab-{self.name}-subagent", version="0.1.0"),
                ),
                _START_TIMEOUT_SECONDS,
            )
        except BaseException as exc:
            try:
                await self.close()
            except Exception as cleanup_exc:
                _LOGGER.exception("Failed to clean up ACP backend %s after initialization failure.", self.name)
                exc.add_note(f"ACP subprocess cleanup also failed: {cleanup_exc}")
            if isinstance(exc, asyncio.CancelledError):
                raise
            reason = f"no response within {_START_TIMEOUT_SECONDS} seconds" if isinstance(exc, TimeoutError) else exc
            error = SubagentNotConnectedError(self._error_message("initialization", reason))
            _LOGGER.exception("Failed to initialize ACP backend %s: %s", self.name, error)
            raise error from exc
        self._conn = conn
        self._init_response = initialized if isinstance(initialized, InitializeResponse) else None
        _LOGGER.info("Connected ACP backend %s.", self.name)
        return conn

    async def _call(
        self,
        conn: ClientSideConnection,
        operation: str,
        request: Awaitable[_Result],
        timeout: float | None = None,
    ) -> _Result:
        """Await one ACP request, raising ``RuntimeError`` with the agent's diagnostics when it fails.

        A lost connection also closes the backend, so the next request starts
        a new agent process.
        """
        try:
            return await asyncio.wait_for(request, timeout)
        except RequestError as exc:
            raise RuntimeError(self._error_message(operation, exc)) from exc
        except TimeoutError as exc:
            raise RuntimeError(self._error_message(operation, f"no response within {timeout} seconds")) from exc
        except ConnectionError as exc:
            if conn is self._conn:
                await self.close()
            raise RuntimeError(self._error_message(operation, exc)) from exc

    def _process_env(self) -> dict[str, str]:
        """Return the agent environment, starting sessions in the configured mode where supported."""
        env = _subprocess_env(self.config.env)
        if self.config.session_mode is not None:
            env[_INITIAL_AGENT_MODE_ENV_VAR] = self.config.session_mode
        return env

    def _agent_capabilities(self) -> AgentCapabilities | None:
        """Return what the connected agent advertises, or ``None`` before an agent connected."""
        return self._init_response.agent_capabilities if self._init_response is not None else None

    def _session_capabilities(self) -> SessionCapabilities | None:
        """Return the session lifecycle capabilities of the current connection."""
        capabilities = self._agent_capabilities()
        return capabilities.session_capabilities if capabilities is not None else None

    def _mcp_server_descriptors(self, context: SubagentSessionContext) -> list[_McpServerDescriptor]:
        """Build HTTP MCP descriptors, failing before session creation when HTTP MCP is unavailable."""
        if not context.mcp_servers:
            return []
        capabilities = self._agent_capabilities()
        mcp_capabilities = capabilities.mcp_capabilities if capabilities is not None else None
        if mcp_capabilities is None or not mcp_capabilities.http:
            names = ", ".join(server.name for server in context.mcp_servers)
            raise RuntimeError(
                f"ACP subagent {self.name} does not advertise HTTP MCP servers, "
                f"which its session requires for: {names}."
            )
        return [
            HttpMcpServer(
                type="http",
                name=server.name,
                url=server.url,
                headers=[HttpHeader(name=name, value=value) for name, value in server.headers],
            )
            for server in context.mcp_servers
        ]

    async def _capture_stderr(self, stream: asyncio.StreamReader) -> None:
        """Capture bounded ACP subprocess diagnostics without blocking its pipes."""
        while chunk := await stream.read(4096):
            self._stderr_chunks.append(chunk.decode(errors="replace"))
            joined = "".join(self._stderr_chunks)
            if len(joined) > _MAX_STDERR_CHARS:
                self._stderr_chunks = [joined[-_MAX_STDERR_CHARS:]]

    def _error_message(self, operation: str, reason: object) -> str:
        """Describe a failed ACP operation with the agent's protocol data and captured stderr."""
        if isinstance(reason, RequestError):
            data = "" if reason.data is None else f"\nACP error data: {reason.data!r}"
            reason = f"{reason} (code {reason.code}){data}"
        details = [f"ACP {operation} failed for subagent {self.name}: {str(reason).strip() or type(reason).__name__}"]
        if stderr := "".join(self._stderr_chunks).strip():
            details.append(f"ACP subprocess stderr:\n{stderr}")
        return "\n".join(details)

    async def _configure_session(self, conn: ClientSideConnection, session_id: str, *, read_only: bool) -> None:
        """Apply the configured mode, or the read-only mode when asked, and the model to a new or loaded session.

        An agent without a read-only mode runs a read-only session in its configured mode.
        """
        mode = self.config.session_mode
        if read_only and self.config.read_only_mode is not None:
            mode = self.config.read_only_mode
        elif read_only:
            _LOGGER.warning("ACP backend %s has no read-only session mode; session %s runs in its configured mode.",
                            self.name, session_id)
        if mode is not None:
            await self._call(
                conn,
                "session mode configuration",
                conn.set_session_mode(session_id=session_id, mode_id=mode),
                _SESSION_SETUP_TIMEOUT_SECONDS,
            )
        if self.config.model is not None:
            await self._call(
                conn,
                "model configuration",
                conn.set_config_option(
                    config_id=self.config.model_config_id, session_id=session_id, value=self.config.model,
                ),
                _SESSION_SETUP_TIMEOUT_SECONDS,
            )

    async def _set_session_title(self, conn: ClientSideConnection, session_id: str, title: str) -> None:
        """Name a new session so the agent does not spend a model turn generating a title.

        This is best effort: agents without the request reject it harmlessly.
        """
        connection: object = getattr(conn, "_conn", None)
        send_request: object = getattr(connection, "send_request", None)
        if not callable(send_request):
            return
        try:
            await asyncio.wait_for(
                send_request(_SET_TITLE_METHOD, {"sessionId": session_id, "title": title}),
                _SESSION_REQUEST_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            _LOGGER.debug("ACP backend %s could not title session %s: %s", self.name, session_id, exc)


def _subprocess_env(pass_through_names: Iterable[str]) -> dict[str, str]:
    """Return the environment for a command-launched ACP subagent."""
    names = {*_ESSENTIAL_ENV_VARS, *pass_through_names}
    return {name: value for name in names if (value := os.environ.get(name)) is not None}
