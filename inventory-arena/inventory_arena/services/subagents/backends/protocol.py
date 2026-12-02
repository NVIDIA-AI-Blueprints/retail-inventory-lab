# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Base types for subagent backends."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol, TypeAlias

from ..models import SubagentActivityKind, SubagentJob, SubagentPermissionOption

SubagentBackendType: TypeAlias = Literal["acp", "process"]
SubagentRunState: TypeAlias = Literal["idle", "running", "closed", "unavailable"]
SubagentTurnState: TypeAlias = Literal["completed", "cancelled", "failed"]


@dataclass(frozen=True, slots=True)
class SubagentActivityUpdate:
    """Backend-neutral live update emitted for one active thread."""

    kind: SubagentActivityKind
    message: str
    tool_call_id: str | None = None
    tool_status: str | None = None
    permission_id: str | None = None
    permission_options: tuple[SubagentPermissionOption, ...] = field(default_factory=tuple)


SubagentActivitySink: TypeAlias = Callable[[str, SubagentActivityUpdate], None]


class SteeringStatus(StrEnum):
    """What became of one live steering message."""

    INJECTED = "injected"  # The adapter accepted it; the agent may read it now, later, or never.
    UNSUPPORTED = "unsupported"  # The agent cannot take steering; nothing was sent.
    NOT_DELIVERED = "not_delivered"  # The agent did not take it, for example because its turn ended.
    UNCONFIRMED = "unconfirmed"  # Sent, but the result is unknown; it must not be sent again automatically.
    PROTOCOL_MISMATCH = "protocol_mismatch"  # The agent started a turn that Arena does not own; steer it no more.


@dataclass(frozen=True, slots=True)
class SteeringResult:
    """Outcome of one steering attempt with a user-facing explanation."""

    status: SteeringStatus
    detail: str = ""


@dataclass(frozen=True, slots=True)
class SubagentStatus:
    """Current runtime status for a subagent backend."""

    name: str
    type: SubagentBackendType
    state: SubagentRunState
    active_thread_id: str | None = None
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class SubagentTurnResult:
    """Result returned when a subagent turn finishes.

    Only the evaluation process backend returns ``metrics``, and only for a
    completed turn.
    """

    thread_id: str
    state: SubagentTurnState
    output: str
    metrics: dict[str, float] | None = None


@dataclass(frozen=True, slots=True)
class SubagentMcpServer:
    """An HTTP MCP server that a backend adds to one new session.

    Header values can carry credentials, so they never appear in the repr.
    """

    name: str
    url: str
    headers: tuple[tuple[str, str], ...] = field(default=(), repr=False)


@dataclass(frozen=True, slots=True)
class SubagentSessionContext:
    """Options for one new backend session.

    ``cwd`` replaces the workspace root as the session's working directory,
    ``mcp_servers`` are added to that session only, and ``title`` names the
    session where the agent supports it. ``read_only`` selects the agent's
    read-only session mode where it has one. ``on_created`` receives the
    session ID as soon as the session exists, before the backend configures
    it, so activity reported during configuration can reach its run.
    ``on_exit`` receives the exit code of the process an evaluation session
    runs, as soon as it exits and before the backend reports the turn's result.
    """

    cwd: Path | None = None
    mcp_servers: tuple[SubagentMcpServer, ...] = ()
    title: str | None = None
    read_only: bool = False
    on_created: Callable[[str], None] | None = field(default=None, repr=False, compare=False)
    on_exit: Callable[[int], None] | None = field(default=None, repr=False, compare=False)


class SubagentReconciliationAction(StrEnum):
    """How a backend ends a job that was alive when Arena stopped."""

    COMPLETE = "COMPLETE"
    INTERRUPT = "INTERRUPT"


@dataclass(frozen=True, slots=True)
class SubagentReconciliation:
    """Typed backend decision for one persisted nonterminal job; ``COMPLETE`` carries the recovered result."""

    action: SubagentReconciliationAction
    reason: str
    result: SubagentTurnResult | None = None


class SubagentBackend(Protocol):
    """Runtime-facing representation of a configured subagent backend."""

    @property
    def name(self) -> str:
        """Return the configured subagent name."""
        ...

    @property
    def type(self) -> SubagentBackendType:
        """Return the configured backend type."""
        ...

    @property
    def description(self) -> str:
        """Return a short description of this subagent's role."""
        ...

    @property
    def resumable(self) -> bool:
        """Return whether existing backend threads may be resumed."""
        ...

    def prepare_prompt(self, launch_metadata: dict[str, object]) -> str:
        """Return the prompt saved on a new job, adding any launch metadata the backend records."""
        ...

    async def new(self, context: SubagentSessionContext | None = None) -> str:
        """Start a new thread, optionally with its own session context, and return its thread ID."""
        ...

    async def resume(self, thread_id: str, *, read_only: bool = False) -> str:
        """Resume a thread, in its read-only session mode when asked, and return the active thread ID."""
        ...

    async def release(self, thread_id: str) -> None:
        """Drop an isolated thread's session after its run ended, without starting a process."""
        ...

    async def invoke(self, job: SubagentJob) -> SubagentTurnResult:
        """Execute persisted work with the backend's required job context."""
        ...

    async def reconcile(self, job: SubagentJob) -> SubagentReconciliation:
        """Choose a recovery action for an immutable copy of a persisted job."""
        ...

    async def stop(self, thread_id: str) -> None:
        """Interrupt a running turn."""
        ...

    async def steer(self, thread_id: str, text: str) -> SteeringResult:
        """Deliver text to the turn running on a thread, or report that the agent cannot take it."""
        ...

    async def resolve_permission(self, thread_id: str, permission_id: str, option_id: str) -> None:
        """Resolve one pending permission request for an active thread."""
        ...

    async def close(self) -> None:
        """Close backend resources."""
        ...

    def status(self) -> SubagentStatus:
        """Return the current backend status."""
        ...

    def set_workspace_root(self, workspace_root: Path) -> None:
        """Set the workspace root for backend process/session operations."""
        ...

    def set_activity_sink(self, sink: SubagentActivitySink | None) -> None:
        """Set the callback for ephemeral activity from active threads."""
        ...
