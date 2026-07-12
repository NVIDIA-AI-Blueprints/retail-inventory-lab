"""Base types for subagent backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, TypeAlias

from ..models import SubagentJobStatus

SubagentBackendType: TypeAlias = Literal["aiq", "acp"]
SubagentRunState: TypeAlias = Literal["idle", "running", "closed", "unavailable"]
SubagentTurnState: TypeAlias = Literal["completed", "cancelled", "failed"]


class SubagentOperationNotSupported(RuntimeError):
    """Raised when a backend does not support a requested operation."""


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

    async def new(self) -> str:
        """Start a new thread and return its thread ID."""
        ...

    async def resume(self, thread_id: str) -> str:
        """Resume a thread and return the active thread ID."""
        ...

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Send a prompt and return when a response is received."""
        ...

    async def job_status(self, thread_id: str) -> SubagentJobStatus:
        """Return the current job status for a backend thread."""
        ...

    def active_remote_job_id(self, thread_id: str) -> str | None:
        """Return the active remote job ID for a backend thread when known."""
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

    async def close(self) -> None:
        """Close backend resources."""
        ...

    def status(self) -> SubagentStatus:
        """Return the current backend status."""
        ...

    async def steer(self, thread_id: str, message: str) -> None:
        """Interrupt and send steering guidance without waiting for a response."""
        ...

    def set_workspace_root(self, workspace_root: Path) -> None:
        """Set the workspace root for backend process/session operations."""
        ...
