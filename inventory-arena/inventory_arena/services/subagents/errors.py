# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exceptions raised by subagent dispatch and backend operations."""


class SubagentOperationNotSupported(RuntimeError):
    """Raised when a backend does not support a requested operation."""


class SubagentPermissionError(RuntimeError):
    """Raised when a pending permission request cannot be resolved."""


class SubagentNotConnectedError(RuntimeError):
    """Raised when a backend operation needs a running connection."""


class SubagentDispatchRefusedError(RuntimeError):
    """Raised when an experiment's next run is refused, such as while a developer sandbox is not confirmed deleted."""
