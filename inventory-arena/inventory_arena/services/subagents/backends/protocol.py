# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Base types for subagent backends."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol, TypeAlias

from ..models import SubagentActivityKind, SubagentJob, SubagentJobStatus, SubagentPermissionOption

SubagentBackendType: TypeAlias = Literal["acp", "process"]
SubagentRunState: TypeAlias = Literal["idle", "running", "closed", "unavailable"]
SubagentTurnState: TypeAlias = Literal["completed", "cancelled", "failed"]
SubagentSteeringOutcome: TypeAlias = Literal["injected", "promptRequired", "startedNewTurn", "failed", "unconfirmed"]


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
    session up front where the agent supports it. ``on_created`` receives the
    session ID as soon as the session exists, before the backend configures
    it, so activity reported during configuration can reach its run.
    """

    cwd: Path | None = None
    mcp_servers: tuple[SubagentMcpServer, ...] = ()
    title: str | None = None
    on_created: Callable[[str], None] | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class SubagentSteeringCapability:
    """Whether a thread can receive live steering on its current backend connection.

    The connection generation changes whenever the backend starts a new agent
    connection; a capability never carries over from an earlier connection.
    """

    supported: bool
    connection_generation: int | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class SubagentSteeringResult:
    """The outcome of one live steering request.

    An ``unconfirmed`` result may carry the still-pending request's eventual
    outcome; awaiting it never resends the message.
    """

    outcome: SubagentSteeringOutcome
    reason: str | None = None
    connection_generation: int | None = None
    late_result: asyncio.Future[SubagentSteeringResult] | None = field(default=None, repr=False, compare=False)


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
    """Result returned when a subagent turn finishes."""

    thread_id: str
    state: SubagentTurnState
    output: str


class SubagentReconciliationAction(StrEnum):
    """Service action selected by a backend during restart recovery."""

    MONITOR = "MONITOR"
    COMPLETE = "COMPLETE"
    REDISPATCH = "REDISPATCH"
    INTERRUPT = "INTERRUPT"
    CANCEL = "CANCEL"
    FAIL = "FAIL"


@dataclass(frozen=True, slots=True)
class SubagentReconciliation:
    """Typed backend decision for one persisted nonterminal job."""

    action: SubagentReconciliationAction
    reason: str
    thread_id: str | None = None
    remote_job_id: str | None = None
    backend_status: str | None = None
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

    @property
    def response_cache(self) -> Path | None:
        """Return the configured response cache directory."""
        ...

    async def new(self, context: SubagentSessionContext | None = None) -> str:
        """Start a new thread, optionally with its own session context, and return its thread ID."""
        ...

    async def resume(self, thread_id: str) -> str:
        """Resume a thread and return the active thread ID."""
        ...

    async def release(self, thread_id: str) -> None:
        """Drop an isolated thread's session after its run ended, without starting a process."""
        ...

    def steering_capability(self, thread_id: str) -> SubagentSteeringCapability:
        """Return whether a thread's current connection accepts live steering."""
        ...

    async def steer(self, thread_id: str, text: str) -> SubagentSteeringResult:
        """Send text to a thread's running turn and report the delivery outcome."""
        ...

    async def invoke(self, job: SubagentJob) -> SubagentTurnResult:
        """Execute persisted work with the backend's required job context."""
        ...

    async def reconcile(self, job: SubagentJob) -> SubagentReconciliation:
        """Choose a recovery action for an immutable copy of a persisted job."""
        ...

    async def job_status(self, thread_id: str) -> SubagentJobStatus:
        """Return the current job status for a backend thread."""
        ...

    def active_remote_job_id(self, thread_id: str) -> str | None:
        """Return the active remote job ID for a backend thread when known."""
        ...

    def restore_active_job(self, thread_id: str, remote_job_id: str) -> None:
        """Restore runtime ownership of a persisted remote job."""
        ...

    async def remote_job_status(self, remote_job_id: str) -> SubagentJobStatus:
        """Return the status of a durable remote job."""
        ...

    async def remote_job_result(self, thread_id: str, remote_job_id: str) -> SubagentTurnResult:
        """Return the final result for a durable remote job."""
        ...

    async def cancel_remote_job(self, remote_job_id: str) -> None:
        """Cancel a durable remote job by backend-specific job ID."""
        ...

    async def stop(self, thread_id: str) -> None:
        """Interrupt a running agent turn."""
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
