# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Handle ACP client callbacks, permissions, and streamed agent output."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal
from uuid import uuid4

from acp.exceptions import RequestError
from acp.schema import (
    AgentMessageChunk,
    AgentThoughtChunk,
    AllowedOutcome,
    ConnectMcpResponse,
    CreateElicitationResponse,
    CreateTerminalResponse,
    DeniedOutcome,
    DisconnectMcpResponse,
    ElicitationMode,
    EnvVariable,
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

from ...errors import SubagentPermissionError
from ...models import SubagentActivityKind, SubagentPermissionOption
from ..protocol import SubagentActivitySink, SubagentActivityUpdate

# Agents flatten a permission request's `_meta` into keyword arguments. Codex
# marks approvals for MCP tool calls with this key.
_MCP_TOOL_APPROVAL_META_KEY = "is_mcp_tool_approval"
# Codex reports MCP tool calls with this title prefix: `mcp.<server>.<tool>`.
_MCP_TOOL_TITLE_PREFIX = "mcp."
_DECLINE_OPTION_ID = "decline"


@dataclass(slots=True)
class _PendingPermission:
    """Runtime state for one ACP permission request awaiting a user choice."""

    session_id: str
    options: dict[str, PermissionOption]
    resolution: asyncio.Future[str]


@dataclass(frozen=True, slots=True)
class _ToolCallInfo:
    """What a turn's tool call reported before a permission request names it only by ID."""

    server: str | None
    title: str | None


class _ACPBackendClient:
    """Client callbacks used by command-launched ACP subagents.

    Approvals for tools of MCP servers that Arena added to a session are
    granted once, whatever the policy; Arena never chooses a persistent
    option itself. Under the ``deny`` policy every other request is declined
    with the agent's least disruptive reject option, and the session is
    marked as declined for its current turn.
    """

    def __init__(self, permission_policy: Literal["ask", "allow_once", "deny"]) -> None:
        self._permission_policy: Literal["ask", "allow_once", "deny"] = permission_policy
        self._session_output: dict[str, list[str]] = {}
        self._session_output_message_ids: dict[str, str] = {}
        self._sessions_with_progress: set[str] = set()
        self._activity_sink: SubagentActivitySink | None = None
        self._pending_permissions: dict[str, _PendingPermission] = {}
        # Tool calls reported during each session's current turn, by tool call ID.
        self._tool_calls: dict[str, dict[str, _ToolCallInfo]] = {}
        # MCP server names that Arena itself added to each session.
        self._injected_mcp_servers: dict[str, frozenset[str]] = {}
        # Sessions whose current turn had a request declined by the deny policy.
        self._declined_sessions: set[str] = set()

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
            # Raw thought text is never retained or forwarded; report progress once per turn.
            if _content_text(update.content) and session_id not in self._sessions_with_progress:
                self._sessions_with_progress.add(session_id)
                self._emit(session_id, SubagentActivityKind.PROGRESS, "Agent is working")
            return
        if isinstance(update, (ToolCallStart, ToolCallProgress, ToolCallUpdate)):
            # A later permission request may name this call only by its ID.
            self._remember_tool_call(session_id, update)
            label = _tool_call_label(update)
            status = _enum_value(update.status) if update.status is not None else "unknown"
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
        """Apply a static policy or wait for a Dashboard permission choice.

        ``kwargs`` holds the request's flattened ``_meta``. An approval for a
        tool of an MCP server that Arena added to this session is granted once.
        """
        mcp_tool_approval = kwargs.get(_MCP_TOOL_APPROVAL_META_KEY) is True
        label = self._permission_label(session_id, tool_call)
        if mcp_tool_approval and self._is_injected_server_call(session_id, tool_call):
            allow_once = next((option for option in options if option.kind == "allow_once"), None)
            if allow_once is not None:
                return self._select(session_id, tool_call, label, allow_once, "allowed_once")

        if self._permission_policy == "ask":
            return await self._request_user_permission(session_id, tool_call, options)

        if self._permission_policy == "allow_once":
            selected = next((option for option in options if option.kind == "allow_once"), None)
            if selected is not None:
                return self._select(session_id, tool_call, label, selected, "allowed_once")
            self._emit_permission(session_id, tool_call, label, "denied")
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))

        # Decline without cancelling the turn where the agent offers that choice.
        # Rejecting an MCP tool approval fails only that tool call.
        self._declined_sessions.add(session_id)
        decline = _reject_once_option(options) if mcp_tool_approval else _decline_option(options)
        if decline is not None:
            return self._select(session_id, tool_call, label, decline, "denied")
        self._emit_permission(session_id, tool_call, label, "denied")
        return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))

    def _select(
        self,
        session_id: str,
        tool_call: ToolCallUpdate,
        label: str,
        option: PermissionOption,
        tool_status: str,
    ) -> RequestPermissionResponse:
        """Record an automatic choice and return it to the agent."""
        self._emit_permission(session_id, tool_call, label, tool_status)
        return RequestPermissionResponse(outcome=AllowedOutcome(outcome="selected", option_id=option.option_id))

    def _emit_permission(self, session_id: str, tool_call: ToolCallUpdate, label: str, tool_status: str) -> None:
        """Report an automatic permission decision as activity."""
        self._emit(
            session_id,
            SubagentActivityKind.PERMISSION,
            label,
            tool_call_id=tool_call.tool_call_id,
            tool_status=tool_status,
        )

    def _permission_label(self, session_id: str, tool_call: ToolCallUpdate) -> str:
        """Label a request with its tool call's reported title when the request has none."""
        if not (tool_call.title and tool_call.title.strip()):
            known = self._tool_calls.get(session_id, {}).get(tool_call.tool_call_id)
            if known is not None and known.title:
                return known.title
        return _tool_call_label(tool_call)

    def _is_injected_server_call(self, session_id: str, tool_call: ToolCallUpdate) -> bool:
        """Return whether an MCP approval targets a server that Arena added to this session.

        The request names the server itself when the agent cannot correlate it
        with a reported tool call; otherwise its tool call ID was reported earlier.
        """
        server = _mcp_server_name(tool_call)
        if server is None:
            known = self._tool_calls.get(session_id, {}).get(tool_call.tool_call_id)
            server = None if known is None else known.server
        return server is not None and server in self._injected_mcp_servers.get(session_id, frozenset())

    def _remember_tool_call(
        self, session_id: str, update: ToolCallStart | ToolCallProgress | ToolCallUpdate,
    ) -> None:
        """Keep a reported tool call's MCP server and title for later permission requests."""
        calls = self._tool_calls.setdefault(session_id, {})
        previous = calls.get(update.tool_call_id)
        server = _mcp_server_name(update) or (None if previous is None else previous.server)
        title = update.title.strip() if update.title and update.title.strip() else None
        calls[update.tool_call_id] = _ToolCallInfo(
            server=server,
            title=title or (None if previous is None else previous.title),
        )

    def set_injected_mcp_servers(self, session_id: str, names: Iterable[str]) -> None:
        """Record the MCP servers that Arena added to a session."""
        self._injected_mcp_servers[session_id] = frozenset(names)

    def begin_turn(self, session_id: str) -> None:
        """Start tracking declines and tool calls for a session's next turn."""
        self._declined_sessions.discard(session_id)
        self._tool_calls.pop(session_id, None)

    def declined_during_turn(self, session_id: str) -> bool:
        """Return whether the deny policy declined a request during the session's current turn."""
        return session_id in self._declined_sessions

    def forget_session(self, session_id: str) -> None:
        """Drop every per-session record for a released session."""
        self.cancel_permissions(session_id)
        self._session_output.pop(session_id, None)
        self._session_output_message_ids.pop(session_id, None)
        self._sessions_with_progress.discard(session_id)
        self._tool_calls.pop(session_id, None)
        self._injected_mcp_servers.pop(session_id, None)
        self._declined_sessions.discard(session_id)

    def emit_progress(self, session_id: str, message: str) -> None:
        """Report a backend-level progress note for a session."""
        self._emit(session_id, SubagentActivityKind.PROGRESS, message)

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
        # Streamed assistant whitespace is kept; the service decides whether it extends text.
        if self._activity_sink is None or not (message if kind is SubagentActivityKind.ASSISTANT else message.strip()):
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


def _mcp_server_name(update: ToolCallStart | ToolCallProgress | ToolCallUpdate) -> str | None:
    """Return the MCP server a tool call or approval names, when it names one.

    Codex reports MCP tool calls with ``rawInput.server`` and the title
    ``mcp.<server>.<tool>``. An approval it cannot correlate with a reported
    tool call names the server in ``rawInput.serverName``.
    """
    raw_input: object = update.raw_input
    if isinstance(raw_input, dict):
        for key in ("server", "serverName"):
            value: object = raw_input.get(key)
            if isinstance(value, str) and value:
                return value
    title = (update.title or "").strip()
    if title.startswith(_MCP_TOOL_TITLE_PREFIX):
        server, separator, tool = title.removeprefix(_MCP_TOOL_TITLE_PREFIX).partition(".")
        if server and separator and tool:
            return server
    return None


def _reject_once_option(options: list[PermissionOption]) -> PermissionOption | None:
    """Return the first one-time reject option; persistent rejections are never chosen."""
    return next((option for option in options if option.kind == "reject_once"), None)


def _decline_option(options: list[PermissionOption]) -> PermissionOption | None:
    """Prefer a reject option that lets the turn continue without the action.

    Codex offers ``decline`` ("No, continue without running it") for some
    requests and only ``cancel`` for others; cancelling ends the turn.
    """
    rejects = [option for option in options if option.kind == "reject_once"]
    for option in rejects:
        if option.option_id.lower() == _DECLINE_OPTION_ID or _DECLINE_OPTION_ID in option.name.lower():
            return option
    for option in rejects:
        if "continue" in option.name.lower():
            return option
    return rejects[0] if rejects else None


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
