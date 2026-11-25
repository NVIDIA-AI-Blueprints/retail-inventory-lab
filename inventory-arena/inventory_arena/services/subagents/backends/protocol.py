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
    session where the agent supports it. ``on_created`` receives the session
    ID as soon as the session exists, before the backend configures it, so
    activity reported during configuration can reach its run.
    """

    cwd: Path | None = None
    mcp_servers: tuple[SubagentMcpServer, ...] = ()
    title: str | None = None
    on_created: Callable[[str], None] | None = field(default=None, repr=False, compare=False)


class SubagentReconciliationAction(StrEnum):
    """Service action selected by a backend during restart recovery."""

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
    def isolated(self) -> bool:
        """Return whether each run gets a fresh session in its own directory."""
        ...

    @property
    def arena_mcp(self) -> str | None:
        """Return the Arena MCP endpoint added to each isolated session, if any."""
        ...

    @property
    def response_cache(self) -> Path | None:
        """Return the configured response cache directory."""
        ...

    def prepare_prompt(self, task: str, launch_metadata: dict[str, object]) -> str:
        """Return the prompt saved on a new job, adding any launch metadata the backend records."""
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

    async def invoke(self, job: SubagentJob) -> SubagentTurnResult:
        """Execute persisted work with the backend's required job context."""
        ...

    async def reconcile(self, job: SubagentJob) -> SubagentReconciliation:
        """Choose a recovery action for an immutable copy of a persisted job."""
        ...

    async def stop(self, thread_id: str) -> None:
        """Interrupt a running turn."""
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
