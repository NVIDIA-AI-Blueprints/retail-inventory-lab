# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exceptions raised by subagent dispatch and backend operations."""


class SubagentOperationNotSupported(RuntimeError):
    """Raised when a backend does not support a requested operation."""


class SubagentPermissionError(RuntimeError):
    """Raised when a pending permission request cannot be resolved."""


class SubagentNotConnectedError(RuntimeError):
    """Raised when a backend operation needs a running connection."""


class SubagentThreadBusyError(RuntimeError):
    """Raised when a new turn targets a subagent thread with active work."""

    def __init__(self, subagent_name: str, thread_id: str, active_run_ids: tuple[str, ...]) -> None:
        self.subagent_name: str = subagent_name
        self.thread_id: str = thread_id
        self.active_run_ids: tuple[str, ...] = active_run_ids
        runs = ", ".join(active_run_ids)
        super().__init__(
            f"Subagent thread {thread_id} is busy with active run(s): {runs}. "
            "Cancel the current work with stop_subagent before retrying."
        )
