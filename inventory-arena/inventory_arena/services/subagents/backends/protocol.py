# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Base types for subagent backends."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol, TypeAlias

from ..models import SubagentActivityKind, SubagentJob, SubagentJobStatus, SubagentPermissionOption
from .preparation import ExperimentTaskContext, PreparedExperimentTask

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


class SubagentOperationNotSupported(RuntimeError):
    """Raised when a backend does not support a requested operation."""


class SubagentPermissionError(RuntimeError):
    """Raised when a pending permission request cannot be resolved."""


class SubagentNotConnectedError(RuntimeError):
    """Raised when a backend operation needs a running connection."""


@dataclass(frozen=True, slots=True)
class SubagentStatus:
    """Current runtime status for a subagent backend."""

    name: str
    type: SubagentBackendType
    state: SubagentRunState
    active_thread_id: str | None = None
    active_turn_reasoning: tuple[str, ...] = field(default_factory=tuple)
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

    def prepare_experiment_task(
        self,
        context: ExperimentTaskContext,
        *,
        prompt: str | None = None,
        thread_id: str | None = None,
    ) -> PreparedExperimentTask:
        """Validate inputs and prepare experiment work without starting it."""
        ...

    async def new(self) -> str:
        """Start a new thread and return its thread ID."""
        ...

    async def resume(self, thread_id: str) -> str:
        """Resume a thread and return the active thread ID."""
        ...

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Send a prompt and return when a response is received."""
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
