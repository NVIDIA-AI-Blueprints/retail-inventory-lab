# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exceptions raised by subagent dispatch and backend operations."""


class SubagentOperationNotSupported(RuntimeError):
    """Raised when a backend does not support a requested operation."""


class SubagentPermissionError(RuntimeError):
    """Raised when a pending permission request cannot be resolved."""


class SubagentNotConnectedError(RuntimeError):
    """Raised when a backend operation needs a running connection."""


class SubagentServiceClosingError(RuntimeError):
    """Raised when new subagent work or steering is requested while the service shuts down."""


class SubagentSteeringError(RuntimeError):
    """Raised when a run cannot accept a live steering message; nothing was sent or recorded."""


class SubagentRunStoppedError(RuntimeError):
    """Raised by dispatch when its run was stopped before the run's session started."""


class SubagentThreadBusyError(RuntimeError):
    """Raised when a new turn targets a subagent thread with active work."""

    def __init__(
        self, subagent_name: str, thread_id: str, active_run_ids: tuple[str, ...], *, unowned_turn: bool = False,
    ) -> None:
        self.subagent_name: str = subagent_name
        self.thread_id: str = thread_id
        self.active_run_ids: tuple[str, ...] = active_run_ids
        self.unowned_turn: bool = unowned_turn
        if unowned_turn:
            message = (
                f"Subagent thread {thread_id} may be running a turn that the agent started on its own after a "
                "live message, which Arena does not own. Stop the thread with stop_subagent before retrying."
            )
        else:
            runs = ", ".join(active_run_ids)
            message = (
                f"Subagent thread {thread_id} is busy with active run(s): {runs}. "
                "Cancel the current work with stop_subagent before retrying."
            )
        super().__init__(message)
