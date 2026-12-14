# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exceptions raised by subagent dispatch and backend operations."""

from .models import SessionSetupFailure


class SubagentOperationNotSupported(RuntimeError):
    """Raised when a backend does not support a requested operation."""


class SubagentPermissionError(RuntimeError):
    """Raised when a pending permission request cannot be resolved."""


class SubagentNotConnectedError(RuntimeError):
    """Raised when a backend operation needs a running connection."""


class SubagentSetupError(SubagentNotConnectedError):
    """An agent session failed to open, with a safe diagnostic for the run record."""

    def __init__(self, failure: SessionSetupFailure) -> None:
        super().__init__(failure.summary)
        self.failure = failure
