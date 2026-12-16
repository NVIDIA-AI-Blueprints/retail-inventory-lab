# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Base types for subagent backends."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from ..models import (
    SteeringResult,
    SubagentActivitySink,
    SubagentBackendType,
    SubagentJob,
    SubagentReconciliation,
    SubagentSessionContext,
    SubagentStatus,
    SubagentTurnResult,
)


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

    async def prepare(self) -> None:
        """Prepare runtime dependencies before Arena accepts work."""
        ...

    def prepare_prompt(self, launch_metadata: dict[str, object]) -> str:
        """Return the prompt saved on a new job, adding any launch metadata the backend records."""
        ...

    async def new(self, context: SubagentSessionContext | None = None) -> str:
        """Start a new thread, optionally with its own session context, and return its thread ID."""
        ...

    async def resume(self, thread_id: str, context: SubagentSessionContext | None = None) -> str:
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
