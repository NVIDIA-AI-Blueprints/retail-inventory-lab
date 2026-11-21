# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ACP-backed subagent runtime abstractions."""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from acp import PROTOCOL_VERSION
from acp.exceptions import RequestError
from acp.schema import (
    AgentMessageChunk,
    AgentThoughtChunk,
    AllowedOutcome,
    ClientCapabilities,
    ConnectMcpResponse,
    CreateElicitationResponse,
    CreateTerminalResponse,
    DeniedOutcome,
    DisconnectMcpResponse,
    ElicitationMode,
    EnvVariable,
    Implementation,
    KillTerminalResponse,
    PermissionOption,
    ReadTextFileResponse,
    ReleaseTerminalResponse,
    RequestPermissionResponse,
    TerminalOutputResponse,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
    WaitForTerminalExitResponse,
    WriteTextFileResponse,
)

from ..... import config as inventory_config
from .....config import ACPBackendConfig
from ...errors import SubagentNotConnectedError, SubagentPermissionError
from ...models import (
    EXPERIMENT_JOB_ROLE_METADATA_KEY,
    SubagentActivityKind,
    SubagentJob,
    SubagentJobStatus,
    SubagentPermissionOption,
)
from ..protocol import (
    SubagentActivitySink,
    SubagentActivityUpdate,
    SubagentReconciliation,
    SubagentReconciliationAction,
    SubagentStatus,
    SubagentTurnResult,
)
from .process import spawn_isolated_agent_process

if TYPE_CHECKING:
    from acp.client import ClientSideConnection

_ESSENTIAL_ENV_VARS = ("PATH", "HOME", "SHELL", "USER", "TMPDIR", inventory_config.AGENT_ROOT_ENV_VAR)
_MAX_STDERR_CHARS = 16_000
_DEVELOPER_EXPORT_PROMPT = (
    "Publish the final model and all files required to load it at {policy_bundle_path}. "
    "This fixed policy-bundle directory is the only handoff to official evaluation; "
    "update it to the final candidate before completing development. "
    "Use a real policy-bundle directory containing regular files and directories only; "
    "do not use symlinks for the handoff, its ancestor directories, or any bundled files."
)
_LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class _PendingPermission:
    """Runtime state for one ACP permission request awaiting a user choice."""

    session_id: str
    options: dict[str, PermissionOption]
    resolution: asyncio.Future[str]


class _ACPBackendClient:
    """Client callbacks used by command-launched ACP subagents."""

    def __init__(self, permission_policy: Literal["ask", "allow_once", "deny"]) -> None:
        self._permission_policy: Literal["ask", "allow_once", "deny"] = permission_policy
        self._session_output: dict[str, list[str]] = {}
        self._session_output_message_ids: dict[str, str] = {}
        self._session_activity: dict[str, list[str]] = {}
        self._sessions_with_progress: set[str] = set()
        self._activity_sink: SubagentActivitySink | None = None
        self._pending_permissions: dict[str, _PendingPermission] = {}

    def on_connect(self, conn: object) -> None:
        """Accept the ACP connection callback."""
        _ = conn

    async def session_update(self, session_id: str, update: object, **kwargs: object) -> None:
        """Capture assistant messages and progress updates from the ACP subagent."""
        _ = kwargs
        if isinstance(update, AgentMessageChunk):
            text = _content_text(update.content)
            if text:
                output = self._session_output.setdefault(session_id, [])
                previous_message_id = self._session_output_message_ids.get(session_id)
                if (
                    output
                    and update.message_id is not None
                    and previous_message_id is not None
                    and update.message_id != previous_message_id
                ):
                    # Keep commentary in the activity stream while the saved
                    # result contains the last distinct assistant message.
                    output.clear()
                output.append(text)
                if update.message_id is not None:
                    self._session_output_message_ids[session_id] = update.message_id
                self._emit(session_id, SubagentActivityKind.ASSISTANT, text)
            return
        if isinstance(update, AgentThoughtChunk):
            text = _content_text(update.content)
            if text:
                self._session_activity.setdefault(session_id, []).append(text)
                # Keep raw thought text out of the user-facing activity stream.
                if session_id not in self._sessions_with_progress:
                    self._sessions_with_progress.add(session_id)
                    self._emit(session_id, SubagentActivityKind.PROGRESS, "Agent is working")
            return
        if isinstance(update, (ToolCallStart, ToolCallProgress, ToolCallUpdate)):
            label = _tool_call_label(update)
            status = _enum_value(update.status) if update.status is not None else "unknown"
            self._session_activity.setdefault(session_id, []).append(f"{label}: {status}")
            self._emit(
                session_id,
                SubagentActivityKind.TOOL,
                label,
                tool_call_id=update.tool_call_id,
                tool_status=status,
            )

    async def connect_mcp(self, server_id: str, **kwargs: object) -> ConnectMcpResponse:
        """Reject client-hosted MCP connections, which Arena does not advertise."""
        _ = server_id, kwargs
        raise RequestError.method_not_found("mcp/connect")

    async def disconnect_mcp(self, connection_id: str, **kwargs: object) -> DisconnectMcpResponse:
        """Reject disconnect requests for unsupported client-hosted MCP connections."""
        _ = connection_id, kwargs
        raise RequestError.method_not_found("mcp/disconnect")

    async def mcp_message(
        self,
        connection_id: str,
        method: str,
        params: dict[str, object] | None = None,
        **kwargs: object,
    ) -> object:
        """Reject requests routed through unsupported client-hosted MCP connections."""
        _ = connection_id, method, params, kwargs
        raise RequestError.method_not_found("mcp/message")

    async def notify_mcp(
        self,
        connection_id: str,
        method: str,
        params: dict[str, object] | None = None,
        **kwargs: object,
    ) -> None:
        """Reject notifications routed through unsupported client-hosted MCP connections."""
        _ = connection_id, method, params, kwargs
        raise RequestError.method_not_found("mcp/message")

    async def request_permission(
        self,
        session_id: str,
        tool_call: ToolCallUpdate,
        options: list[PermissionOption],
        **kwargs: object,
    ) -> RequestPermissionResponse:
        """Apply a static policy or wait for a Dashboard permission choice."""
        del kwargs
        if self._permission_policy == "ask":
            return await self._request_user_permission(session_id, tool_call, options)

        selected = next(
            (option for option in options if self._permission_policy == "allow_once" and option.kind == "allow_once"),
            None,
        )
        label = _tool_call_label(tool_call)
        if selected is not None:
            self._session_activity.setdefault(session_id, []).append(f"{label}: permission allowed once")
            self._emit(
                session_id,
                SubagentActivityKind.PERMISSION,
                label,
                tool_call_id=tool_call.tool_call_id,
                tool_status="allowed_once",
            )
            return RequestPermissionResponse(outcome=AllowedOutcome(outcome="selected", option_id=selected.option_id))

        self._session_activity.setdefault(session_id, []).append(f"{label}: permission denied")
        self._emit(
            session_id,
            SubagentActivityKind.PERMISSION,
            label,
            tool_call_id=tool_call.tool_call_id,
            tool_status="denied",
        )
        return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))

    async def _request_user_permission(
        self,
        session_id: str,
        tool_call: ToolCallUpdate,
        options: list[PermissionOption],
    ) -> RequestPermissionResponse:
        """Publish an ACP request and wait until the user resolves it."""
        permission_id = f"permission-{uuid4()}"
        resolution: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        pending = _PendingPermission(
            session_id=session_id,
            options={option.option_id: option for option in options},
            resolution=resolution,
        )
        self._pending_permissions[permission_id] = pending
        label = _tool_call_label(tool_call)
        self._session_activity.setdefault(session_id, []).append(f"{label}: permission pending")
        self._emit(
            session_id,
            SubagentActivityKind.PERMISSION,
            label,
            tool_call_id=tool_call.tool_call_id,
            tool_status="pending",
            permission_id=permission_id,
            permission_options=tuple(
                SubagentPermissionOption(
                    option_id=option.option_id,
                    name=option.name,
                    kind=option.kind,
                )
                for option in options
            ),
        )

        try:
            option_id = await resolution
        finally:
            self._pending_permissions.pop(permission_id, None)
        selected = pending.options[option_id]
        self._session_activity.setdefault(session_id, []).append(f"{label}: {selected.name}")
        self._emit(
            session_id,
            SubagentActivityKind.PERMISSION,
            label,
            tool_call_id=tool_call.tool_call_id,
            tool_status=selected.kind,
            permission_id=permission_id,
        )
        return RequestPermissionResponse(outcome=AllowedOutcome(outcome="selected", option_id=option_id))

    def resolve_permission(self, session_id: str, permission_id: str, option_id: str) -> None:
        """Resolve one request after validating its session and offered option."""
        pending = self._pending_permissions.get(permission_id)
        if pending is None or pending.session_id != session_id:
            raise SubagentPermissionError("Permission request is no longer pending.")
        if option_id not in pending.options:
            raise SubagentPermissionError("Permission option was not offered for this request.")
        if pending.resolution.done():
            raise SubagentPermissionError("Permission request is already resolved.")
        pending.resolution.set_result(option_id)

    def cancel_permissions(self, session_id: str | None = None) -> None:
        """Cancel pending requests when their ACP session is stopped."""
        for pending in self._pending_permissions.values():
            if session_id is None or pending.session_id == session_id:
                pending.resolution.cancel()

    async def write_text_file(
        self,
        session_id: str,
        path: str,
        content: str,
        **kwargs: object,
    ) -> WriteTextFileResponse:
        """Decline agent-side client file writes."""
        _ = session_id, path, content, kwargs
        return WriteTextFileResponse()

    async def read_text_file(
        self,
        session_id: str,
        path: str,
        line: int | None = None,
        limit: int | None = None,
        **kwargs: object,
    ) -> ReadTextFileResponse:
        """Decline agent-side client file reads."""
        _ = session_id, path, line, limit, kwargs
        raise RuntimeError("client-side file reads are not supported by ACP subagents")

    async def create_terminal(
        self,
        session_id: str,
        command: str,
        args: list[str] | None = None,
        env: list[EnvVariable] | None = None,
        cwd: str | None = None,
        output_byte_limit: int | None = None,
        **kwargs: object,
    ) -> CreateTerminalResponse:
        """Decline agent-side terminal creation."""
        _ = session_id, command, args, env, cwd, output_byte_limit, kwargs
        raise RuntimeError("client-side terminals are not supported by ACP subagents")

    async def terminal_output(
        self,
        session_id: str,
        terminal_id: str,
        **kwargs: object,
    ) -> TerminalOutputResponse:
        """Decline agent-side terminal output requests."""
        _ = session_id, terminal_id, kwargs
        raise RuntimeError("client-side terminals are not supported by ACP subagents")

    async def release_terminal(
        self,
        session_id: str,
        terminal_id: str,
        **kwargs: object,
    ) -> ReleaseTerminalResponse | None:
        """Decline agent-side terminal release requests."""
        _ = session_id, terminal_id, kwargs
        raise RuntimeError("client-side terminals are not supported by ACP subagents")

    async def wait_for_terminal_exit(
        self,
        session_id: str,
        terminal_id: str,
        **kwargs: object,
    ) -> WaitForTerminalExitResponse:
        """Decline agent-side terminal wait requests."""
        _ = session_id, terminal_id, kwargs
        raise RuntimeError("client-side terminals are not supported by ACP subagents")

    async def kill_terminal(
        self,
        session_id: str,
        terminal_id: str,
        **kwargs: object,
    ) -> KillTerminalResponse | None:
        """Decline agent-side terminal kill requests."""
        _ = session_id, terminal_id, kwargs
        raise RuntimeError("client-side terminals are not supported by ACP subagents")

    async def create_elicitation(
        self,
        message: str,
        mode: ElicitationMode,
        **kwargs: object,
    ) -> CreateElicitationResponse:
        """Decline agent-side elicitation requests."""
        _ = message, mode, kwargs
        raise RuntimeError("client-side elicitation is not supported by ACP subagents")

    async def complete_elicitation(self, elicitation_id: str, **kwargs: object) -> None:
        """Accept elicitation completion notifications."""
        _ = elicitation_id, kwargs

    async def ext_method(self, method: str, params: dict[str, object]) -> dict[str, object]:
        """Return an empty response for unsupported extension methods."""
        _ = method, params
        return {}

    async def ext_notification(self, method: str, params: dict[str, object]) -> None:
        """Ignore unsupported extension notifications."""
        _ = method, params

    def clear_output(self, session_id: str) -> None:
        """Clear captured output for one session."""
        self._session_output[session_id] = []
        self._session_output_message_ids.pop(session_id, None)
        self._sessions_with_progress.discard(session_id)

    def output_text(self, session_id: str) -> str:
        """Return the final assistant message when the agent supplies message IDs."""
        return "".join(self._session_output.get(session_id, ())).strip()

    def activity(self, session_id: str) -> tuple[str, ...]:
        """Return recent captured activity for one session."""
        return tuple(self._session_activity.get(session_id, ())[-100:])

    def set_activity_sink(self, sink: SubagentActivitySink | None) -> None:
        """Forward normalized activity to the owning backend service."""
        self._activity_sink = sink

    def _emit(
        self,
        session_id: str,
        kind: SubagentActivityKind,
        message: str,
        *,
        tool_call_id: str | None = None,
        tool_status: str | None = None,
        permission_id: str | None = None,
        permission_options: tuple[SubagentPermissionOption, ...] = (),
    ) -> None:
        """Emit one non-empty normalized activity update."""
        if self._activity_sink is None or not message.strip():
            return
        self._activity_sink(
            session_id,
            SubagentActivityUpdate(
                kind=kind,
                message=message,
                tool_call_id=tool_call_id,
                tool_status=tool_status,
                permission_id=permission_id,
                permission_options=permission_options,
            ),
        )


@dataclass(slots=True)
class ACPSubagentBackend:
    """Backend for a command-launched ACP subagent."""

    name: str
    config: ACPBackendConfig
    description: str
    _client: _ACPBackendClient = field(init=False)
    _process_context: AbstractAsyncContextManager[tuple[ClientSideConnection, object]] | None = None
    _conn: ClientSideConnection | None = None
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

    async def new(self) -> str:
        """Start a new ACP session and return its thread ID."""
        conn = await self._ensure_connected()
        session = await conn.new_session(cwd=str(self._workspace_root))
        await self._configure_session_mode(conn, session.session_id)
        await self._configure_model(conn, session.session_id)
        self._known_threads.add(session.session_id)
        return session.session_id

    async def resume(self, thread_id: str) -> str:
        """Resume an ACP session and return its thread ID."""
        if thread_id not in self._known_threads:
            conn = await self._ensure_connected()
            await conn.load_session(cwd=str(self._workspace_root), session_id=thread_id)
            await self._configure_session_mode(conn, thread_id)
            await self._configure_model(conn, thread_id)
            self._known_threads.add(thread_id)

        # A loaded ACP session preserves conversation context, not the prior
        # turn's terminal result. The next prompt owns a fresh result lifecycle.
        self._results.pop(thread_id, None)
        return thread_id

    async def invoke(self, job: SubagentJob) -> SubagentTurnResult:
        """Render saved conversation messages with their authors and job context.

        Artifact paths describe the experiment's workspace. Developer jobs also
        receive report and final policy export instructions when those paths
        are present. Each invocation renders this context once from the raw
        stored history, including when an interrupted job is continued.
        """
        if job.thread_id is None:
            raise ValueError(f"Subagent job {job.run_id} has no thread ID.")
        role = job.launch_metadata.get(EXPERIMENT_JOB_ROLE_METADATA_KEY)
        if not isinstance(role, str) or not role.strip():
            role = self.name
        sections = [
            f"You are a {role} agent working for Inventory Agent.\n"
            f"Your persisted Arena job ID is {job.run_id}."
        ]
        context_lines = []
        for key, label in (
            ("experiment_id", "Experiment ID"),
            ("run_dir", "Run directory"),
            ("src_dir", "Source directory"),
            ("plan_path", "Plan"),
            ("report_path", "Report"),
        ):
            value = job.launch_metadata.get(key)
            if isinstance(value, str) and value.strip():
                context_lines.append(f"{label}: {value}")
        if context_lines:
            sections.append("\n".join(context_lines))
        if job.messages:
            history = "\n\n".join(f"{message.author}:\n{message.content}" for message in job.messages)
            sections.append(f"Experiment conversation, oldest first:\n\n{history}")
        if job.prompt:
            sections.append(job.prompt)
        if role == "developer" or self.name == "developer":
            instructions = []
            report_path = job.launch_metadata.get("report_path")
            if isinstance(report_path, str) and report_path.strip():
                instructions.append(f"Write the full experiment report to {report_path}.")
            run_dir = job.launch_metadata.get("run_dir")
            if isinstance(run_dir, str) and run_dir.strip():
                instructions.append(
                    _DEVELOPER_EXPORT_PROMPT.format(policy_bundle_path=Path(run_dir) / "policy-bundle")
                )
            if instructions:
                sections.append(" ".join(instructions))
        return await self.prompt(job.thread_id, "\n\n".join(sections))

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Send an ACP prompt and return when a response is received."""
        conn = await self._ensure_connected()
        self._known_threads.add(thread_id)
        self._active_threads.add(thread_id)
        self._client.clear_output(thread_id)
        try:
            try:
                response = await conn.prompt(session_id=thread_id, prompt=[TextContentBlock(text=message)])
            except RequestError as exc:
                raise RuntimeError(self._request_error_message("prompt", exc)) from exc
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
        """Interrupt a running ACP turn."""
        self._client.cancel_permissions(thread_id)
        conn = await self._ensure_connected()
        await conn.cancel(session_id=thread_id)
        self._active_threads.discard(thread_id)
        self._results[thread_id] = SubagentTurnResult(
            thread_id=thread_id,
            state="cancelled",
            output=f"ACP thread {thread_id} was cancelled.",
        )

    async def close(self) -> None:
        """Close the ACP subprocess when one is running."""
        self._client.cancel_permissions()
        if self._process_context is None:
            return
        await self._process_context.__aexit__(None, None, None)
        if self._stderr_task is not None:
            await self._stderr_task
            self._stderr_task = None
        self._process_context = None
        self._conn = None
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
            active_turn_reasoning=tuple(
                entry for thread_id in sorted(self._active_threads) for entry in self._client.activity(thread_id)
            ),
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
        """Start the ACP subprocess and initialize its connection when needed."""
        if self._conn is not None:
            return self._conn
        self._stderr_chunks.clear()
        process_context = spawn_isolated_agent_process(
            self._client,
            self.command,
            *self.args,
            env=_subprocess_env(self.env),
            cwd=self._workspace_root,
        )
        conn, process = await process_context.__aenter__()
        self._process_context = process_context
        if process.stderr is not None:
            self._stderr_task = asyncio.create_task(self._capture_stderr(process.stderr))
        try:
            await conn.initialize(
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
        _LOGGER.info("Connected ACP backend %s.", self.name)
        return conn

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


def _subprocess_env(pass_through_names: tuple[str, ...]) -> dict[str, str]:
    """Return the environment for a command-launched ACP subagent."""
    names = {*_ESSENTIAL_ENV_VARS, *pass_through_names}
    return {name: value for name in names if (value := os.environ.get(name)) is not None}


def _content_text(content: object) -> str:
    """Return text from an ACP content block."""
    if isinstance(content, TextContentBlock):
        return content.text
    return ""


def _enum_value(value: object) -> str:
    """Return a stable display value for ACP enum-like fields."""
    enum_value = getattr(value, "value", value)
    return str(enum_value)


def _tool_call_label(update: ToolCallStart | ToolCallProgress | ToolCallUpdate) -> str:
    """Return a safe human-readable label without exposing raw tool arguments."""
    if update.title and update.title.strip():
        return update.title.strip()
    kind_labels = {
        "read": "Read file",
        "edit": "Edit file",
        "delete": "Delete file",
        "move": "Move file",
        "search": "Search",
        "execute": "Run command",
        "think": "Think",
        "fetch": "Fetch",
        "switch_mode": "Switch mode",
        "other": "Use tool",
    }
    label = kind_labels.get(update.kind or "other", "Use tool")
    if update.locations:
        return f"{label}: {update.locations[0].path}"
    return label
