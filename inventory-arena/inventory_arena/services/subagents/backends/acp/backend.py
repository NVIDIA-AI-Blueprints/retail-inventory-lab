# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ACP-backed subagent runtime abstractions."""

from __future__ import annotations

import asyncio
import logging
import os
import re
from collections.abc import Awaitable, Iterable, Mapping
from contextlib import AbstractAsyncContextManager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias, TypeVar, cast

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
    SseMcpServer,
    TextContentBlock,
)

from ..... import config as inventory_config
from .....config import ACPBackendConfig
from ...errors import SubagentNotConnectedError, SubagentSetupError
from ...models import (
    SessionSetupFailure,
    SteeringResult,
    SteeringStatus,
    SubagentActivitySink,
    SubagentJob,
    SubagentReconciliation,
    SubagentReconciliationAction,
    SubagentSessionContext,
    SubagentStatus,
    SubagentTurnResult,
    SubagentTurnState,
)
from ...prompts import build_subagent_prompt
from .client import _ACPBackendClient
from .process import ProcessExecutor, _stop_process, spawn_isolated_agent_process

if TYPE_CHECKING:
    from asyncio.subprocess import Process

    from acp.client import ClientSideConnection

_ESSENTIAL_ENV_VARS = ("PATH", "HOME", "SHELL", "USER", "TMPDIR", inventory_config.AGENT_ROOT_ENV_VAR)
_MAX_STDERR_CHARS = 16_000
# Codex ACP opens new sessions in this mode, before Arena selects the mode explicitly.
_INITIAL_AGENT_MODE_ENV_VAR = "INITIAL_AGENT_MODE"
# Standard title request without an SDK wrapper; it is sent through the raw connection.
_SET_TITLE_METHOD = "session/set_title"
# Allow time for the adapter and its bundled agent to initialize.
_START_TIMEOUT_SECONDS = 300
_SETUP_TIMEOUT_SECONDS = 600
# Pre-standard extension; the SDK adds the leading underscore to the wire method.
_STEERING_METHOD = "session/steering"
# The caller of a steering request is an API request, so an agent that does not answer must not hold it for long.
_STEERING_TIMEOUT_SECONDS = 10
_METHOD_NOT_FOUND = -32601
_RESOURCE_NOT_FOUND = -32002
_INTERNAL_ERROR = -32603
_TRANSIENT_HTTP_STATUSES = frozenset({502, 503, 504})
_CORRELATION_ID = re.compile(r"(?:req_[0-9a-f]{32}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})", re.IGNORECASE)
_WORKSPACE_REQUIREMENTS_FAILURE = "failed to load workspace requirements: cloud config: request failed"
_REQUEST_FAILURE_SUMMARIES = {
    -32700: ("invalid_request", "The agent could not parse the setup request. Check the agent's ACP compatibility."),
    -32600: ("invalid_request", "The agent rejected the setup request. Check the agent's ACP compatibility."),
    _METHOD_NOT_FOUND: (
        "unsupported_method", "The agent does not support the requested ACP operation. Check its ACP capabilities.",
    ),
    -32602: (
        "invalid_configuration", "The agent rejected the requested setup parameters. Check its Arena configuration.",
    ),
    -32000: ("authentication_required", "Sign in to the agent before retrying the stage."),
    _RESOURCE_NOT_FOUND: (
        "resource_not_found", "The agent could not find a resource required for setup. Check its configuration.",
    ),
    -32800: ("request_cancelled", "The agent cancelled the setup request. Check its state and retry the stage."),
}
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
_SetupOperation: TypeAlias = Literal[
    "initialization", "session creation", "session load", "session mode configuration", "model configuration"
]
_Result = TypeVar("_Result")


@dataclass(slots=True)
class _Adapter:
    """One agent process and its ACP connection, serving one session."""

    process_context: AbstractAsyncContextManager[tuple[ClientSideConnection, Process]]
    conn: ClientSideConnection
    process: Process | None = None
    stderr_chunks: list[str] = field(default_factory=list)
    stderr_task: asyncio.Task[None] | None = None
    init_response: InitializeResponse | None = None
    # Set when the agent ignored a steering request's idle behavior; this process takes no more steering.
    steering_blocked: bool = False
    closed: bool = False

    @property
    def capabilities(self) -> AgentCapabilities | None:
        """Return what the agent advertised when it initialized."""
        return self.init_response.agent_capabilities if self.init_response is not None else None

    async def close(self) -> None:
        """Stop the agent's process group once, then stop reading its stderr."""
        if self.closed:
            return
        self.closed = True
        try:
            await self.process_context.__aexit__(None, None, None)
        finally:
            if self.stderr_task is not None:
                with suppress(TimeoutError):
                    await asyncio.wait_for(self.stderr_task, _STDERR_DRAIN_TIMEOUT_SECONDS)


@dataclass(slots=True)
class ACPSubagentBackend:
    """Backend for a command-launched ACP subagent, with one agent process for each session.

    Each session gets its own adapter process, so no process outlives its run
    and the input sent to one stays bounded (one ``openshell sandbox exec``
    carries at most 4 MiB). A resumable session's process stops after its
    turn, and the next run loads the thread in a new one; an isolated
    session's process stops when the runner releases it. ``executor``, when
    given, starts the processes instead of ``asyncio.create_subprocess_exec``,
    for example in an OpenShell sandbox.
    """

    name: str
    config: ACPBackendConfig
    description: str
    executor: ProcessExecutor | None = None
    _setup_complete: bool = field(default=False, init=False)
    _client: _ACPBackendClient = field(init=False)
    _adapters: dict[str, _Adapter] = field(default_factory=dict)
    # Adapters stopping in the background after their turn, so a turn's result never waits on them.
    _stopping: set[asyncio.Task[bool]] = field(default_factory=set)
    _active_threads: set[str] = field(default_factory=set)
    _stop_requested: set[str] = field(default_factory=set)
    _workspace_root: Path = field(default_factory=Path.cwd)

    def __post_init__(self) -> None:
        """Build client callbacks from the validated backend policy; every adapter shares them."""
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
        """Start an adapter for a new ACP session and return its thread ID.

        A context can give the session its own working directory, add HTTP MCP
        servers to it, and name it. A session whose configuration fails is
        released, which also stops its adapter.
        """
        adapter = await self._start()
        try:
            return await self._open(adapter, context or SubagentSessionContext())
        except BaseException as exc:
            await self._close_after_setup_failure(adapter, exc)
            raise

    async def resume(self, thread_id: str, context: SubagentSessionContext | None = None) -> str:
        """Load an ACP session in a new adapter and return its thread ID.

        When the agent cannot load sessions or reports that this one is
        missing, a new session takes its place in that adapter.
        """
        if thread_id in self._adapters:
            return thread_id
        adapter = await self._start()
        try:
            context = context or SubagentSessionContext()
            capabilities = adapter.capabilities
            if capabilities is None or not capabilities.load_session:
                _LOGGER.warning("ACP backend %s cannot load sessions; starting a new one for %s.", self.name, thread_id)
                return await self._open(adapter, context)
            load = adapter.conn.load_session(
                cwd=str(self._workspace_root), session_id=thread_id,
                mcp_servers=self._mcp_server_descriptors(adapter, context),
            )
            try:
                await self._call(adapter, "session load", load, _SESSION_SETUP_TIMEOUT_SECONDS)
            except SubagentSetupError as exc:
                if exc.failure.acp_code not in {_RESOURCE_NOT_FOUND, _METHOD_NOT_FOUND}:
                    raise
                _LOGGER.warning("ACP backend %s starts a new session instead of %s: %s", self.name, thread_id, exc)
                return await self._open(adapter, context)
            self._adapters[thread_id] = adapter
            if context.mcp_servers:
                self._client.set_injected_mcp_servers(thread_id, (server.name for server in context.mcp_servers))
            await self._configure_session(adapter, thread_id, read_only=context.read_only)
            return thread_id
        except BaseException as exc:
            if self._adapters.get(thread_id) is adapter:
                del self._adapters[thread_id]
            await self._close_after_setup_failure(adapter, exc)
            raise

    async def release(self, thread_id: str) -> None:
        """Drop a session after its run ended, and stop its adapter.

        The session is deleted when the agent advertises deletion, otherwise
        closed when it advertises closing. A session without an adapter is only
        forgotten; releasing never starts an agent process.
        """
        adapter = self._adapters.pop(thread_id, None)
        self._active_threads.discard(thread_id)
        self._stop_requested.discard(thread_id)
        self._client.forget_session(thread_id)
        if adapter is None:
            return
        capabilities = adapter.capabilities.session_capabilities if adapter.capabilities is not None else None
        try:
            if capabilities is not None and capabilities.delete is not None:
                await asyncio.wait_for(
                    adapter.conn.delete_session(session_id=thread_id), _SESSION_REQUEST_TIMEOUT_SECONDS,
                )
            elif capabilities is not None and capabilities.close is not None:
                await asyncio.wait_for(
                    adapter.conn.close_session(session_id=thread_id), _SESSION_REQUEST_TIMEOUT_SECONDS,
                )
        except Exception as exc:
            _LOGGER.warning("Unable to release an ACP session of subagent %s (%s).", self.name, type(exc).__name__)
        finally:
            await self._close_quietly(adapter)

    async def invoke(self, job: SubagentJob) -> SubagentTurnResult:
        """Run the saved job's turn; a resumable session's adapter then stops, and the next run loads the thread."""
        if job.thread_id is None:
            raise ValueError(f"Subagent job {job.run_id} has no thread ID.")
        try:
            return await self.prompt(job.thread_id, build_subagent_prompt(job))
        finally:
            adapter = None if job.session.isolated else self._adapters.pop(job.thread_id, None)
            if adapter is not None:
                self._stop_later(adapter)

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Send an ACP prompt and return when its turn ends.

        Only ``end_turn`` completes the turn and ``cancelled`` cancels it; a
        refused or truncated turn fails. An agent may end a turn as cancelled
        after the deny policy declines one of its requests. Arena then asks
        it, on the same session, to continue without that access, at most
        twice, and reports a turn that still ends that way as failed. Turns
        ended through ``stop`` remain cancelled.
        """
        adapter = self._adapters.get(thread_id)
        if adapter is None:
            raise SubagentNotConnectedError(f"ACP subagent {self.name} has no adapter for session {thread_id}.")
        self._active_threads.add(thread_id)
        self._stop_requested.discard(thread_id)
        self._client.clear_output(thread_id)
        text = message
        corrections = 0
        try:
            while True:
                self._client.begin_turn(thread_id)
                turn = adapter.conn.prompt(session_id=thread_id, prompt=[TextContentBlock(text=text)])
                response = await self._call(adapter, "prompt", turn)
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

    def supports_steering(self, thread_id: str) -> bool:
        """Return whether the thread's agent process advertised ``_meta.steering.supported`` and kept the contract.

        Capabilities belong to one process, and each session has its own, so a
        run's new process starts without them and no adapter name implies
        support. A process that answered ``startedNewTurn`` ignored the request
        not to start a turn, so it takes no more steering.
        """
        adapter = self._adapters.get(thread_id)
        if adapter is None or adapter.steering_blocked or adapter.init_response is None:
            return False
        meta = adapter.init_response.field_meta
        steering = meta.get("steering") if isinstance(meta, dict) else None
        return isinstance(steering, dict) and steering.get("supported") is True

    async def steer(self, thread_id: str, text: str) -> SteeringResult:
        """Send text into the turn running on a thread through ``session/steering``.

        Nothing is sent unless the thread's process advertised steering and the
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
        adapter = self._adapters.get(thread_id)
        if adapter is None or not self.supports_steering(thread_id):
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
            response = await asyncio.wait_for(
                adapter.conn.ext_method(_STEERING_METHOD, params), _STEERING_TIMEOUT_SECONDS,
            )
        except RequestError as exc:
            if exc.code == _METHOD_NOT_FOUND:
                _LOGGER.warning(
                    "ACP agent %s advertised steering but does not have the method.", self._agent_label(adapter),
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
            # The adapter ignored idleBehavior, so this process cannot be trusted with further steering.
            adapter.steering_blocked = True
            _LOGGER.warning(
                "ACP agent %s started a turn for a steering request instead of refusing it; "
                "Arena sends this process no more steering.", self._agent_label(adapter),
            )
            return SteeringResult(
                SteeringStatus.PROTOCOL_MISMATCH,
                "The agent started a turn of its own instead of steering the running one.",
            )
        if outcome == "failed":
            return SteeringResult(SteeringStatus.NOT_DELIVERED, "The agent could not apply the message.")
        _LOGGER.warning("ACP backend %s: unrecognized steering response: %.200r", self.name, response)
        return SteeringResult(SteeringStatus.UNCONFIRMED, "The agent answered in a way that Arena does not recognize.")

    def _agent_label(self, adapter: _Adapter) -> str:
        """Name an agent process's build for diagnostics."""
        info = adapter.init_response.agent_info if adapter.init_response is not None else None
        return f"{self.name} ({info.name} {info.version})" if info is not None else self.name

    async def stop(self, thread_id: str) -> None:
        """Interrupt a running ACP turn; a session without an adapter has nothing to cancel."""
        self._client.cancel_permissions(thread_id)
        self._stop_requested.add(thread_id)
        adapter = self._adapters.get(thread_id)
        if adapter is not None:
            try:
                await adapter.conn.cancel(session_id=thread_id)
            except ConnectionError:
                _LOGGER.debug("ACP backend %s lost its connection while cancelling %s.", self.name, thread_id)
        self._active_threads.discard(thread_id)

    async def close(self) -> None:
        """Stop every adapter, including those still stopping after their turn."""
        self._client.cancel_permissions()
        adapters = list(self._adapters.values())
        self._adapters.clear()
        self._stop_requested.clear()
        self._active_threads.clear()
        await asyncio.gather(*(self._close_quietly(adapter) for adapter in adapters), *self._stopping)

    def status(self) -> SubagentStatus:
        """Return whether any session's adapter is running a turn."""
        active = sorted(self._active_threads)
        return SubagentStatus(
            name=self.name,
            type=self.type,
            state="running" if active else "idle",
            active_thread_id=active[0] if active else None,
            detail=f"{len(active)} ACP thread(s) running" if active else None,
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

    async def prepare(self) -> None:
        """Run optional setup once, on the host or through the sandbox executor."""
        if self._setup_complete or self.config.setup_command is None:
            return
        _LOGGER.info("Running setup for ACP backend %s.", self.name)
        process = await (self.executor or asyncio.create_subprocess_exec)(
            "sh", "-eu", "-c", self.config.setup_command,
            cwd=str(self._workspace_root), stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            await asyncio.wait_for(process.communicate(), _SETUP_TIMEOUT_SECONDS)
            if process.returncode != 0:
                raise RuntimeError(f"ACP backend {self.name} setup_command failed (exit {process.returncode}).")
            self._setup_complete = True
            _LOGGER.info("Setup complete for ACP backend %s.", self.name)
        finally:
            await _stop_process(process)

    async def _start(self) -> _Adapter:
        """Spawn an agent process, initialize it, and keep what it advertises."""
        process_context = spawn_isolated_agent_process(
            self._client,
            self.config.command,
            *self.config.args,
            env=self._process_env(),
            cwd=self._workspace_root,
            executor=self.executor,
        )
        try:
            conn, process = await process_context.__aenter__()
        except OSError as exc:
            if isinstance(exc, FileNotFoundError):
                detail = "The agent executable or working directory could not be found."
            elif isinstance(exc, PermissionError):
                detail = "The operating system denied permission to launch the agent."
            else:
                detail = "The operating system could not launch the agent."
            raise SubagentSetupError(SessionSetupFailure(
                operation="process launch",
                category="adapter_launch",
                summary=f"{detail} Check the agent command and working directory, then retry the stage.",
            )) from None
        adapter = _Adapter(process_context=process_context, conn=conn, process=process)
        if process.stderr is not None:
            adapter.stderr_task = asyncio.create_task(_capture_stderr(process.stderr, adapter.stderr_chunks))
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
            closed = await self._close_quietly(adapter)
            if not isinstance(exc, Exception):
                raise
            raise self._setup_error(adapter, "initialization", exc, _START_TIMEOUT_SECONDS, closed=closed) from None
        adapter.init_response = initialized if isinstance(initialized, InitializeResponse) else None
        _LOGGER.info("Started an agent process for ACP backend %s.", self.name)
        return adapter

    async def _open(self, adapter: _Adapter, context: SubagentSessionContext) -> str:
        """Create and configure a new session in the adapter, which then serves it."""
        cwd = str(context.cwd if context.cwd is not None else self._workspace_root)
        servers = self._mcp_server_descriptors(adapter, context)
        create = adapter.conn.new_session(cwd=cwd, mcp_servers=servers)
        session_id = (await self._call(adapter, "session creation", create, _SESSION_SETUP_TIMEOUT_SECONDS)).session_id
        if session_id in self._adapters:
            # Each process names its own sessions; one that repeats an open session's ID cannot be told apart from it.
            raise SubagentSetupError(SessionSetupFailure(
                operation="session creation",
                category="duplicate_session",
                summary=f"ACP subagent {self.name} reused an active session ID. Check the agent and retry the stage.",
            ))
        self._adapters[session_id] = adapter
        if context.mcp_servers:
            self._client.set_injected_mcp_servers(session_id, (server.name for server in context.mcp_servers))
        try:
            if context.on_created is not None:
                # The agent can report activity, such as MCP startup failures, while Arena configures the session.
                context.on_created(session_id)
            await self._configure_session(adapter, session_id, read_only=context.read_only)
            if context.title:
                await self._set_session_title(adapter.conn, session_id, context.title)
        except BaseException:
            with suppress(Exception):
                await self.release(session_id)
            raise
        return session_id

    async def _call(
        self,
        adapter: _Adapter,
        operation: _SetupOperation | Literal["prompt"],
        request: Awaitable[_Result],
        timeout: float | None = None,
    ) -> _Result:
        """Await one ACP request, exposing only classified diagnostics if session setup fails.

        A lost connection also stops the adapter, so the next run starts a new agent process.
        """
        try:
            return await asyncio.wait_for(request, timeout)
        except Exception as exc:
            if operation != "prompt":
                raise self._setup_error(adapter, operation, exc, timeout) from None
            if not isinstance(exc, (RequestError, TimeoutError, ConnectionError)):
                raise
            if isinstance(exc, ConnectionError):
                for thread_id in [key for key, value in self._adapters.items() if value is adapter]:
                    del self._adapters[thread_id]
                await self._close_quietly(adapter)
            reason = f"no response within {timeout} seconds" if isinstance(exc, TimeoutError) else exc
            raise RuntimeError(self._error_message(adapter, operation, reason)) from exc

    async def _close_after_setup_failure(self, adapter: _Adapter, failure: BaseException) -> None:
        """Stop the failed adapter before its setup can be retried."""
        closed = await self._close_quietly(adapter)
        if not closed and isinstance(failure, SubagentSetupError) and failure.failure.retryable:
            raise SubagentSetupError(failure.failure.model_copy(update={"retryable": False})) from None

    async def _close_quietly(self, adapter: _Adapter) -> bool:
        """Stop one adapter and report whether it closed."""
        try:
            await adapter.close()
        except Exception as exc:
            _LOGGER.warning("Unable to stop an agent process of ACP backend %s (%s).", self.name, type(exc).__name__)
            return False
        return True

    def _stop_later(self, adapter: _Adapter) -> None:
        """Stop an adapter in the background; ``close`` waits for it."""
        task = asyncio.create_task(self._close_quietly(adapter))
        self._stopping.add(task)
        task.add_done_callback(self._stopping.discard)

    def _process_env(self) -> dict[str, str]:
        """Return the agent environment, starting sessions in the configured mode where supported."""
        env = _subprocess_env(self.config.env)
        if (mode := self._sandbox_mode or self.config.session_mode) is not None:
            env[_INITIAL_AGENT_MODE_ENV_VAR] = mode
        return env

    @property
    def _sandbox_mode(self) -> str | None:
        """Return the mode for every session when an executor contains the agent, such as in an OpenShell sandbox.

        The sandbox then confines the agent, including a read-only stage's sessions, and the agent's own command
        sandbox, which may not start there, is not used.
        """
        return self.config.sandbox_mode if self.executor is not None else None

    def _mcp_server_descriptors(self, adapter: _Adapter, context: SubagentSessionContext) -> list[_McpServerDescriptor]:
        """Build HTTP MCP descriptors, failing before session creation when HTTP MCP is unavailable."""
        if not context.mcp_servers:
            return []
        capabilities = adapter.capabilities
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

    def _error_message(self, adapter: _Adapter, operation: str, reason: object) -> str:
        """Describe a failed ACP operation with the agent's protocol data and the adapter's captured stderr."""
        if isinstance(reason, RequestError):
            data = "" if reason.data is None else f"\nACP error data: {reason.data!r}"
            reason = f"{reason} (code {reason.code}){data}"
        details = [f"ACP {operation} failed for subagent {self.name}: {str(reason).strip() or type(reason).__name__}"]
        if stderr := "".join(adapter.stderr_chunks).strip():
            details.append(f"ACP subprocess stderr:\n{stderr}")
        return "\n".join(details)

    def _setup_error(
        self,
        adapter: _Adapter,
        operation: _SetupOperation,
        reason: Exception,
        timeout: float | None,
        *,
        closed: bool = True,
    ) -> SubagentSetupError:
        """Derive a setup diagnostic from typed causes and fixed, recognized messages."""
        prefix = f"ACP {operation} failed for subagent {self.name}"
        if isinstance(reason, RequestError):
            return _setup_request_error(operation, prefix, reason, closed=closed)
        if operation == "initialization" and "npm error package not found" in "".join(adapter.stderr_chunks).lower():
            return SubagentSetupError(SessionSetupFailure(
                operation=operation,
                category="adapter_package_unavailable",
                summary=f"{prefix}: npm could not find the agent package. Check the agent command and retry the stage.",
            ))
        if isinstance(reason, TimeoutError):
            return SubagentSetupError(SessionSetupFailure(
                operation=operation,
                category="timeout",
                summary=f"{prefix}: no response within {timeout} seconds. Check the agent and retry the stage.",
                transport_cause="timeout",
                retryable=operation == "initialization" and closed,
            ))
        if isinstance(reason, ConnectionError):
            return SubagentSetupError(SessionSetupFailure(
                operation=operation,
                category="connection_closed",
                summary=f"{prefix}: Connection closed. Check that the agent can start and retry the stage.",
                transport_cause="connection_closed",
            ))
        return SubagentSetupError(SessionSetupFailure(
            operation=operation,
            category="unknown",
            summary=f"{prefix}. Check the agent's configuration and retry the stage.",
        ))

    async def _configure_session(self, adapter: _Adapter, session_id: str, *, read_only: bool) -> None:
        """Apply the configured mode, or the read-only mode when asked, and the model to a new or loaded session.

        An agent without a read-only mode runs a read-only session in its configured mode, and a sandboxed agent
        runs every session in its sandbox mode.
        """
        mode = self.config.session_mode
        if self._sandbox_mode is not None:
            mode = self._sandbox_mode
        elif read_only and self.config.read_only_mode is not None:
            mode = self.config.read_only_mode
        elif read_only:
            _LOGGER.warning("ACP backend %s has no read-only session mode; session %s runs in its configured mode.",
                            self.name, session_id)
        conn = adapter.conn
        if mode is not None:
            await self._call(
                adapter,
                "session mode configuration",
                conn.set_session_mode(session_id=session_id, mode_id=mode),
                _SESSION_SETUP_TIMEOUT_SECONDS,
            )
        if self.config.model is not None:
            await self._call(
                adapter,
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
            _LOGGER.debug("ACP backend %s could not title its session (%s).", self.name, type(exc).__name__)


def _setup_request_error(
    operation: _SetupOperation, prefix: str, reason: RequestError, *, closed: bool,
) -> SubagentSetupError:
    """Retain recognized setup metadata without copying adapter messages or arbitrary data."""
    data = cast(Mapping[str, object], reason.data) if isinstance(reason.data, Mapping) else {}
    raw_code: object = reason.code
    acp_code = raw_code if type(raw_code) is int else None
    status = data.get("http_status", data.get("httpStatus"))
    http_status = status if type(status) is int and 400 <= status <= 599 else None
    request_id = data.get("correlation_id", data.get("correlationId"))
    correlation_id = request_id if isinstance(request_id, str) and _CORRELATION_ID.fullmatch(request_id) else None
    retryable = (
        closed and acp_code == _INTERNAL_ERROR and http_status in _TRANSIENT_HTTP_STATUSES
        and operation in {"initialization", "session creation", "session load"}
    )
    raw_details = data.get("details")
    details = " ".join(raw_details[:256].lower().split()) if isinstance(raw_details, str) else ""
    if acp_code == _INTERNAL_ERROR and details.startswith(_WORKSPACE_REQUIREMENTS_FAILURE):
        category = "workspace_requirements"
        message = (
            "The agent could not load workspace requirements because its cloud configuration request failed. "
            "Check agent sign-in, workspace configuration and connectivity, then retry the stage."
        )
    elif acp_code is not None and (known_failure := _REQUEST_FAILURE_SUMMARIES.get(acp_code)):
        category, message = known_failure
    elif http_status is not None:
        category = "upstream_http"
        message = f"The agent reported upstream HTTP {http_status}. Check the upstream service and retry the stage."
    else:
        category = "unknown"
        message = "Check the agent's sign-in and configuration, then retry the stage."
    return SubagentSetupError(SessionSetupFailure(
        operation=operation,
        category=category,
        summary=f"{prefix}{f' (ACP code {acp_code})' if acp_code is not None else ''}. {message}",
        acp_code=acp_code,
        http_status=http_status,
        correlation_id=correlation_id,
        retryable=retryable,
    ))


async def _capture_stderr(stream: asyncio.StreamReader, chunks: list[str]) -> None:
    """Capture an agent process's bounded diagnostics without blocking its pipes."""
    while chunk := await stream.read(4096):
        chunks.append(chunk.decode(errors="replace"))
        joined = "".join(chunks)
        if len(joined) > _MAX_STDERR_CHARS:
            chunks[:] = [joined[-_MAX_STDERR_CHARS:]]


def _subprocess_env(pass_through_names: Iterable[str]) -> dict[str, str]:
    """Return the environment for a command-launched ACP subagent."""
    names = {*_ESSENTIAL_ENV_VARS, *pass_through_names}
    return {name: value for name in names if (value := os.environ.get(name)) is not None}
