# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ACP-backed subagent runtime abstractions."""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import AbstractAsyncContextManager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

from acp import PROTOCOL_VERSION
from acp.exceptions import RequestError
from acp.schema import (
    AcpMcpServer,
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
from ...models import SubagentJob, SubagentJobStatus
from ...prompts import build_subagent_prompt
from ..protocol import (
    SubagentActivitySink,
    SubagentReconciliation,
    SubagentReconciliationAction,
    SubagentSessionContext,
    SubagentStatus,
    SubagentSteeringCapability,
    SubagentSteeringResult,
    SubagentTurnResult,
)
from .client import _ACPBackendClient
from .process import spawn_isolated_agent_process

if TYPE_CHECKING:
    from acp.client import ClientSideConnection

_ESSENTIAL_ENV_VARS = ("PATH", "HOME", "SHELL", "USER", "TMPDIR", inventory_config.AGENT_ROOT_ENV_VAR)
_MAX_STDERR_CHARS = 16_000
# Codex ACP opens new sessions in this mode, before Arena selects the mode explicitly.
_INITIAL_AGENT_MODE_ENV_VAR = "INITIAL_AGENT_MODE"
# The pre-standard `_session/steering` extension. The SDK's ext_method adds the
# leading underscore, so this is the only place that names the method.
_STEERING_METHOD = "session/steering"
# Standard title request without an SDK wrapper; it is sent through the raw connection.
_SET_TITLE_METHOD = "session/set_title"
_METHOD_NOT_FOUND_CODE = -32601
_STEERING_RESPONSE_TIMEOUT_SECONDS = 30.0
_SESSION_REQUEST_TIMEOUT_SECONDS = 10.0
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


@dataclass(slots=True)
class ACPSubagentBackend:
    """Backend for a command-launched ACP subagent.

    One agent process serves every session of this backend. Each successful
    initialization starts a new connection generation; sessions and steering
    support belong to the generation that created or loaded them.
    """

    name: str
    config: ACPBackendConfig
    description: str
    steering_timeout: float = _STEERING_RESPONSE_TIMEOUT_SECONDS
    _client: _ACPBackendClient = field(init=False)
    _process_context: AbstractAsyncContextManager[tuple[ClientSideConnection, object]] | None = None
    _conn: ClientSideConnection | None = None
    _process: object | None = None
    _connect_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _init_response: InitializeResponse | None = None
    _connection_generation: int = 0
    _steering_supported: bool = False
    _session_generations: dict[str, int] = field(default_factory=dict)
    _stop_requested: set[str] = field(default_factory=set)
    _stderr_task: asyncio.Task[None] | None = None
    _stderr_chunks: list[str] = field(default_factory=list)
    _active_threads: set[str] = field(default_factory=set)
    _known_threads: set[str] = field(default_factory=set)
    _results: dict[str, SubagentTurnResult] = field(default_factory=dict)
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

    @property
    def response_cache(self) -> Path | None:
        """Return the configured response cache directory."""
        return self.config.response_cache

    @property
    def command(self) -> str:
        """Return the ACP launch command."""
        return self.config.command

    @property
    def args(self) -> tuple[str, ...]:
        """Return ACP launch arguments."""
        return tuple(self.config.args)

    @property
    def env(self) -> tuple[str, ...]:
        """Return environment variable names to pass through."""
        return tuple(self.config.env)

    @property
    def model(self) -> str | None:
        """Return the configured ACP model value."""
        return self.config.model

    @property
    def model_config_id(self) -> str:
        """Return the ACP configuration option ID used for model selection."""
        return self.config.model_config_id

    @property
    def session_mode(self) -> str | None:
        """Return the configured agent-specific ACP session mode."""
        return self.config.session_mode

    async def new(self, context: SubagentSessionContext | None = None) -> str:
        """Start a new ACP session and return its thread ID.

        A context can give the session its own working directory, add HTTP MCP
        servers to it, and name it. A session whose configuration fails is
        released so that it does not linger in the agent.
        """
        context = context or SubagentSessionContext()
        conn = await self._ensure_connected()
        mcp_servers = self._mcp_server_descriptors(context)
        cwd = str(context.cwd if context.cwd is not None else self._workspace_root)
        try:
            if mcp_servers:
                session = await conn.new_session(cwd=cwd, mcp_servers=mcp_servers)
            else:
                session = await conn.new_session(cwd=cwd)
        except RequestError as exc:
            raise RuntimeError(self._request_error_message("session creation", exc)) from exc
        session_id = session.session_id
        self._known_threads.add(session_id)
        self._session_generations[session_id] = self._connection_generation
        if context.mcp_servers:
            self._client.set_injected_mcp_servers(session_id, (server.name for server in context.mcp_servers))
        try:
            if context.on_created is not None:
                # The agent can report activity, such as MCP startup failures, while Arena configures the session.
                context.on_created(session_id)
            await self._configure_session_mode(conn, session_id)
            await self._configure_model(conn, session_id)
            if context.title:
                await self._set_session_title(conn, session_id, context.title)
        except BaseException:
            with suppress(Exception):
                await self.release(session_id)
            raise
        return session_id

    async def resume(self, thread_id: str) -> str:
        """Resume an ACP session and return its thread ID."""
        if thread_id not in self._known_threads:
            conn = await self._ensure_connected()
            try:
                await conn.load_session(cwd=str(self._workspace_root), session_id=thread_id)
            except RequestError as exc:
                raise RuntimeError(self._request_error_message("session load", exc)) from exc
            self._session_generations[thread_id] = self._connection_generation
            await self._configure_session_mode(conn, thread_id)
            await self._configure_model(conn, thread_id)
            self._known_threads.add(thread_id)

        # A loaded ACP session preserves conversation context, not the prior
        # turn's terminal result. The next prompt owns a fresh result lifecycle.
        self._results.pop(thread_id, None)
        return thread_id

    async def release(self, thread_id: str) -> None:
        """Drop a session after its run ended.

        The session is deleted when the agent advertises deletion, otherwise
        closed when it advertises closing. A disconnected backend only forgets
        the session; releasing never starts an agent process.
        """
        generation = self._session_generations.pop(thread_id, None)
        self._known_threads.discard(thread_id)
        self._active_threads.discard(thread_id)
        self._results.pop(thread_id, None)
        self._stop_requested.discard(thread_id)
        self._client.forget_session(thread_id)
        conn = self._conn
        if conn is None or generation != self._connection_generation or not self._connection_open():
            return
        capabilities = self._session_capabilities()
        try:
            if capabilities is not None and capabilities.delete is not None:
                await asyncio.wait_for(conn.delete_session(session_id=thread_id), _SESSION_REQUEST_TIMEOUT_SECONDS)
            elif capabilities is not None and capabilities.close is not None:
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

        An agent may end a turn as cancelled after the deny policy declines one
        of its requests. Arena then asks it, on the same session, to continue
        without that access, at most twice, and reports a turn that still ends
        that way as failed. Turns ended through ``stop`` remain cancelled.
        """
        conn = await self._ensure_connected()
        self._known_threads.add(thread_id)
        self._session_generations.setdefault(thread_id, self._connection_generation)
        self._active_threads.add(thread_id)
        self._stop_requested.discard(thread_id)
        self._client.clear_output(thread_id)
        text = message
        corrections = 0
        try:
            while True:
                self._client.begin_turn(thread_id)
                try:
                    response = await conn.prompt(session_id=thread_id, prompt=[TextContentBlock(text=text)])
                except RequestError as exc:
                    raise RuntimeError(self._request_error_message("prompt", exc)) from exc
                if not self._ended_by_own_decline(thread_id, response.stop_reason):
                    break
                if corrections >= _DECLINE_CORRECTION_LIMIT:
                    failed = SubagentTurnResult(thread_id=thread_id, state="failed", output=_DECLINE_FAILURE)
                    self._results[thread_id] = failed
                    return failed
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
        state: Literal["completed", "cancelled", "failed"] = (
            "cancelled" if response.stop_reason == "cancelled" else "completed"
        )
        output = self._client.output_text(thread_id)
        if not output:
            output = f"ACP subagent finished with stop reason {response.stop_reason}."
        result = SubagentTurnResult(thread_id=thread_id, state=state, output=output)
        self._results[thread_id] = result
        return result

    def _ended_by_own_decline(self, thread_id: str, stop_reason: object) -> bool:
        """Return whether a turn was cancelled by the agent after Arena declined a request."""
        return (
            stop_reason == "cancelled"
            and thread_id not in self._stop_requested
            and self._client.declined_during_turn(thread_id)
        )

    def steering_capability(self, thread_id: str) -> SubagentSteeringCapability:
        """Return whether the thread's session can be steered on the current connection.

        Support comes only from this connection's initialization response; a
        session opened by an earlier agent process is never steered.
        """
        if not self._connection_open():
            return SubagentSteeringCapability(supported=False, reason="The agent process is not connected.")
        generation = self._connection_generation
        if self._session_generations.get(thread_id) != generation:
            return SubagentSteeringCapability(
                supported=False,
                connection_generation=generation,
                reason="The session is not open on the current agent connection.",
            )
        if not self._steering_supported:
            return SubagentSteeringCapability(
                supported=False,
                connection_generation=generation,
                reason="The agent connection does not advertise steering.",
            )
        return SubagentSteeringCapability(supported=True, connection_generation=generation)

    async def steer(self, thread_id: str, text: str) -> SubagentSteeringResult:
        """Send text to the thread's running turn through the steering extension.

        The request asks the agent not to start a turn of its own when none is
        running. The wait for its answer is bounded but never cancels the
        request; an unanswered request is reported as unconfirmed with its
        eventual outcome attached, and it is never resent.
        """
        capability = self.steering_capability(thread_id)
        generation = capability.connection_generation
        conn = self._conn
        if not capability.supported or conn is None:
            return SubagentSteeringResult("failed", f"Not sent: {capability.reason}", generation)
        if thread_id not in self._active_threads:
            return SubagentSteeringResult("promptRequired", "Not sent: the session has no running turn.", generation)
        request = asyncio.ensure_future(conn.ext_method(_STEERING_METHOD, _steering_params(thread_id, text)))
        request.add_done_callback(_retrieve_exception)
        done, _pending = await asyncio.wait({request}, timeout=self.steering_timeout)
        if request in done:
            return self._steering_result(request, generation)
        late_result = asyncio.ensure_future(self._late_steering_result(request, generation))
        return SubagentSteeringResult(
            "unconfirmed",
            f"The agent did not answer within {self.steering_timeout:g} seconds; "
            "delivery is unconfirmed and the message will not be resent.",
            generation,
            late_result=late_result,
        )

    async def _late_steering_result(
        self, request: asyncio.Future[dict[str, Any]], generation: int | None,
    ) -> SubagentSteeringResult:
        """Return the outcome of a steering request after its bounded wait expired."""
        await asyncio.wait({request})
        return self._steering_result(request, generation)

    def _steering_result(
        self, request: asyncio.Future[dict[str, Any]], generation: int | None,
    ) -> SubagentSteeringResult:
        """Map a finished steering request to its delivery outcome."""
        if request.cancelled():
            return SubagentSteeringResult(
                "unconfirmed", "The steering request was cancelled after it was sent; delivery is unconfirmed.",
                generation,
            )
        error = request.exception()
        if isinstance(error, RequestError):
            if error.code == _METHOD_NOT_FOUND_CODE:
                if generation == self._connection_generation:
                    self._steering_supported = False
                return SubagentSteeringResult(
                    "failed", f"The agent does not support steering: {error} (code {error.code}).", generation,
                )
            return SubagentSteeringResult(
                "failed", f"The agent rejected the message: {error} (code {error.code}).", generation,
            )
        if isinstance(error, ConnectionError):
            return SubagentSteeringResult(
                "unconfirmed",
                "The agent connection closed after the message was sent; delivery is unconfirmed.",
                generation,
            )
        if error is not None:
            return SubagentSteeringResult(
                "unconfirmed", f"The steering request failed after it was sent: {error}", generation,
            )
        return _steering_outcome(request.result(), generation)

    async def reconcile(self, job: SubagentJob) -> SubagentReconciliation:
        """Reconcile a persisted ACP job without treating local turns as durable."""
        if job.status is SubagentJobStatus.PENDING and not job.submission_started:
            return SubagentReconciliation(
                action=SubagentReconciliationAction.REDISPATCH,
                reason="ACP prompt submission had not started; the saved prompt can be dispatched safely.",
                thread_id=job.thread_id,
            )
        if self.resumable and job.thread_id:
            return SubagentReconciliation(
                action=SubagentReconciliationAction.INTERRUPT,
                reason="ACP process stopped during the turn; its saved thread can be continued explicitly.",
                thread_id=job.thread_id,
            )
        if not self.resumable:
            reason = "ACP process stopped during the turn and this backend does not support loading saved sessions."
        elif not job.thread_id:
            reason = "ACP process stopped during the turn and no saved thread is available for continuation."
        else:
            reason = "ACP process stopped during the turn and its saved session cannot be resumed."
        return SubagentReconciliation(
            action=SubagentReconciliationAction.CANCEL,
            reason=reason,
            thread_id=job.thread_id,
        )

    async def job_status(self, thread_id: str) -> SubagentJobStatus:
        """Return the current ACP job status for a thread."""
        if thread_id in self._active_threads:
            return SubagentJobStatus.RUNNING
        if thread_id in self._results:
            result = self._results[thread_id]
            return SubagentJobStatus.CANCELLED if result.state == "cancelled" else SubagentJobStatus.DONE
        return SubagentJobStatus.PENDING if thread_id in self._known_threads else SubagentJobStatus.FAIL

    def active_remote_job_id(self, thread_id: str) -> str | None:
        """Return the active ACP remote job ID for a thread when connected."""
        if thread_id in self._active_threads or thread_id in self._known_threads:
            return thread_id
        return None

    def restore_active_job(self, thread_id: str, remote_job_id: str) -> None:
        """Reject restoration because local ACP turns cannot survive restart."""
        raise RuntimeError(f"ACP job {remote_job_id} for thread {thread_id} cannot be restored")

    async def remote_job_status(self, remote_job_id: str) -> SubagentJobStatus:
        """Return the status of a durable ACP job."""
        return await self.job_status(remote_job_id)

    async def remote_job_result(self, thread_id: str, remote_job_id: str) -> SubagentTurnResult:
        """Return the final result for a durable ACP job."""
        result = self._results.get(remote_job_id) or self._results.get(thread_id)
        if result is not None:
            return result
        return SubagentTurnResult(
            thread_id=thread_id,
            state="failed",
            output=f"ACP job result is not available for thread {remote_job_id}.",
        )

    async def cancel_remote_job(self, remote_job_id: str) -> None:
        """Cancel a durable ACP job."""
        await self.stop(remote_job_id)

    async def stop(self, thread_id: str) -> None:
        """Interrupt a running ACP turn; without a connected agent there is nothing to cancel."""
        self._client.cancel_permissions(thread_id)
        self._stop_requested.add(thread_id)
        conn = self._conn
        if conn is not None and self._connection_open():
            try:
                await conn.cancel(session_id=thread_id)
            except ConnectionError:
                _LOGGER.debug("ACP backend %s lost its connection while cancelling %s.", self.name, thread_id)
        self._active_threads.discard(thread_id)
        self._results[thread_id] = SubagentTurnResult(
            thread_id=thread_id,
            state="cancelled",
            output=f"ACP thread {thread_id} was cancelled.",
        )

    async def close(self) -> None:
        """Close the ACP subprocess when one is running.

        Connection state is cleared before awaiting the process so that a
        concurrent close, or a later reconnection, never reuses it.
        """
        self._client.cancel_permissions()
        process_context = self._process_context
        stderr_task = self._stderr_task
        self._process_context = None
        self._stderr_task = None
        self._conn = None
        self._process = None
        self._init_response = None
        self._steering_supported = False
        self._session_generations.clear()
        self._stop_requested.clear()
        if process_context is None:
            return
        try:
            await process_context.__aexit__(None, None, None)
            if stderr_task is not None:
                await stderr_task
        finally:
            self._active_threads.clear()
            self._known_threads.clear()
        _LOGGER.info("Closed ACP backend %s.", self.name)

    def status(self) -> SubagentStatus:
        """Return the current ACP backend status."""
        if self._active_threads:
            active_thread_id = sorted(self._active_threads)[0]
            state: Literal["idle", "running", "closed", "unavailable"] = "running"
            detail: str | None = f"{len(self._active_threads)} ACP thread(s) running"
        else:
            active_thread_id = None
            state = "idle"
            detail = None if self._conn is not None else "ACP process is not connected"
        return SubagentStatus(
            name=self.name,
            type=self.type,
            state=state,
            active_thread_id=active_thread_id,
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
        """Start the ACP subprocess and initialize its connection when needed.

        A connection whose agent process has exited is replaced, which starts a
        new connection generation.
        """
        async with self._connect_lock:
            if self._conn is not None:
                if self._connection_open():
                    return self._conn
                _LOGGER.warning("ACP backend %s lost its agent connection; starting a new one.", self.name)
                await self.close()
            return await self._connect()

    async def _connect(self) -> ClientSideConnection:
        """Spawn the agent, initialize it, and record what this connection advertises."""
        self._stderr_chunks.clear()
        process_context = spawn_isolated_agent_process(
            self._client,
            self.command,
            *self.args,
            env=self._process_env(),
            cwd=self._workspace_root,
        )
        conn, process = await process_context.__aenter__()
        self._process_context = process_context
        self._process = process
        if process.stderr is not None:
            self._stderr_task = asyncio.create_task(self._capture_stderr(process.stderr))
        try:
            initialized = await conn.initialize(
                protocol_version=PROTOCOL_VERSION,
                client_capabilities=ClientCapabilities(),
                client_info=Implementation(name=f"inventory-lab-{self.name}-subagent", version="0.1.0"),
            )
        except BaseException as exc:
            try:
                await self.close()
            except Exception as cleanup_exc:
                _LOGGER.exception("Failed to clean up ACP backend %s after initialization failure.", self.name)
                exc.add_note(f"ACP subprocess cleanup also failed: {cleanup_exc}")
            if isinstance(exc, asyncio.CancelledError):
                raise
            error = SubagentNotConnectedError(self._connection_error_message("initialization", exc))
            _LOGGER.exception("Failed to initialize ACP backend %s: %s", self.name, error)
            raise error from exc
        self._conn = conn
        self._init_response = initialized if isinstance(initialized, InitializeResponse) else None
        self._connection_generation += 1
        self._steering_supported = _advertises_steering(self._init_response)
        _LOGGER.info(
            "Connected ACP backend %s (connection %d, steering %s).",
            self.name,
            self._connection_generation,
            "advertised" if self._steering_supported else "not advertised",
        )
        return conn

    def _connection_open(self) -> bool:
        """Return whether the current agent connection can still carry requests."""
        if self._conn is None:
            return False
        if getattr(self._process, "returncode", None) is not None:
            return False
        # The SDK raises the same ConnectionError before sending on a closed
        # connection as for a request lost in flight; check its state first.
        connection: object = getattr(self._conn, "_conn", None)
        closed = getattr(connection, "_closed", False) is True
        return not closed and getattr(connection, "_disconnected", False) is not True

    def _process_env(self) -> dict[str, str]:
        """Return the agent environment, starting sessions in the configured mode where supported."""
        env = _subprocess_env(self.env)
        if self.session_mode is not None:
            env[_INITIAL_AGENT_MODE_ENV_VAR] = self.session_mode
        return env

    def _session_capabilities(self) -> SessionCapabilities | None:
        """Return the session lifecycle capabilities of the current connection."""
        capabilities = self._init_response.agent_capabilities if self._init_response is not None else None
        return capabilities.session_capabilities if capabilities is not None else None

    def _mcp_server_descriptors(self, context: SubagentSessionContext) -> list[_McpServerDescriptor]:
        """Build HTTP MCP descriptors, failing before session creation when HTTP MCP is unavailable."""
        if not context.mcp_servers:
            return []
        capabilities = self._init_response.agent_capabilities if self._init_response is not None else None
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

    def _request_error_message(self, operation: str, exc: RequestError) -> str:
        """Return an ACP request error with protocol data and subprocess diagnostics."""
        details = [f"ACP {operation} failed: {exc} (code {exc.code})"]
        if exc.data is not None:
            data: object = exc.data  # pyright: ignore[reportAny]
            details.append(f"ACP error data: {data!r}")
        stderr = "".join(self._stderr_chunks).strip()
        if stderr:
            details.append(f"ACP subprocess stderr:\n{stderr}")
        return "\n".join(details)

    def _connection_error_message(self, operation: str, exc: BaseException) -> str:
        """Return a connection failure with captured subprocess diagnostics."""
        reason = str(exc).strip() or type(exc).__name__
        details = [f"ACP {operation} failed for subagent {self.name}: {reason}"]
        stderr = "".join(self._stderr_chunks).strip()
        if stderr:
            details.append(f"ACP subprocess stderr:\n{stderr}")
        return "\n".join(details)

    async def _configure_session_mode(self, conn: ClientSideConnection, session_id: str) -> None:
        """Apply the configured agent-specific mode to an ACP session."""
        if self.session_mode is None:
            return
        try:
            await conn.set_session_mode(session_id=session_id, mode_id=self.session_mode)
        except RequestError as exc:
            raise RuntimeError(self._request_error_message("session mode configuration", exc)) from exc

    async def _configure_model(self, conn: ClientSideConnection, session_id: str) -> None:
        """Apply the configured model to an ACP session."""
        if self.model is None:
            return
        try:
            await conn.set_config_option(
                config_id=self.model_config_id,
                session_id=session_id,
                value=self.model,
            )
        except RequestError as exc:
            raise RuntimeError(self._request_error_message("model configuration", exc)) from exc

    async def _set_session_title(self, conn: ClientSideConnection, session_id: str, title: str) -> None:
        """Name a new session so the agent does not spend a model turn generating a title.

        This is best effort: agents without the request reject it harmlessly.
        """
        connection: object = getattr(conn, "_conn", None)
        send_request: Any = getattr(connection, "send_request", None)
        if not callable(send_request):
            return
        try:
            await asyncio.wait_for(
                send_request(_SET_TITLE_METHOD, {"sessionId": session_id, "title": title}),
                _SESSION_REQUEST_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            _LOGGER.debug("ACP backend %s could not title session %s: %s", self.name, session_id, exc)


def _subprocess_env(pass_through_names: tuple[str, ...]) -> dict[str, str]:
    """Return the environment for a command-launched ACP subagent."""
    names = {*_ESSENTIAL_ENV_VARS, *pass_through_names}
    return {name: value for name in names if (value := os.environ.get(name)) is not None}


def _advertises_steering(initialized: InitializeResponse | None) -> bool:
    """Return whether an initialization response's top-level `_meta` advertises steering."""
    meta = initialized.field_meta if initialized is not None else None
    steering: object = meta.get("steering") if isinstance(meta, dict) else None
    return isinstance(steering, dict) and steering.get("supported") is True


def _steering_params(thread_id: str, text: str) -> dict[str, Any]:
    """Return steering parameters that never let a late message start a turn of its own."""
    return {
        "sessionId": thread_id,
        "prompt": [{"type": "text", "text": text}],
        "_meta": {"steering": {"idleBehavior": "promptRequired"}},
    }


def _steering_outcome(response: object, generation: int | None) -> SubagentSteeringResult:
    """Map an agent's steering response to a delivery outcome."""
    outcome: object = response.get("outcome") if isinstance(response, dict) else None
    detail: object = response.get("reason") if isinstance(response, dict) else None
    agent_reason = detail.strip() if isinstance(detail, str) and detail.strip() else None
    if outcome == "injected":
        return SubagentSteeringResult("injected", None, generation)
    if outcome == "promptRequired":
        reason = "The agent had no running turn to join; the message was not delivered to this run."
        return SubagentSteeringResult(
            "promptRequired", f"{reason} ({agent_reason})" if agent_reason else reason, generation,
        )
    if outcome == "startedNewTurn":
        return SubagentSteeringResult(
            "startedNewTurn",
            "The agent started a new turn for the message instead of joining the running one (protocol mismatch).",
            generation,
        )
    if outcome == "failed":
        return SubagentSteeringResult("failed", agent_reason or "The agent could not deliver the message.", generation)
    return SubagentSteeringResult(
        "unconfirmed", "The agent returned an unrecognized steering response; delivery is unconfirmed.", generation,
    )


def _retrieve_exception(future: asyncio.Future[Any]) -> None:
    """Mark a background request's error as observed; its outcome is read elsewhere."""
    if not future.cancelled():
        future.exception()
