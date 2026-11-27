# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Failures of one sandboxed run, classified by who caused them.

An environment failure may fall back to the host under ``auto``. A failure
caused by the run's own paths refuses the run in every mode. A cleanup failure
means a sandbox may still be running, so the run never falls back.
"""

from __future__ import annotations

from .decision import ReasonCode


class SandboxEnvironmentError(RuntimeError):
    """The sandbox could not be used for a reason outside the run's inputs; ``reason`` names it."""

    def __init__(self, reason: ReasonCode) -> None:
        super().__init__(f"OpenShell sandbox unavailable ({reason})")
        self.reason = reason


class SandboxRunPathsError(RuntimeError):
    """The run's own run or source directory cannot be mounted; the run is refused in every mode."""

    def __init__(self) -> None:
        super().__init__("The run's directories cannot be mounted into a sandbox.")


class SandboxCleanupError(RuntimeError):
    """OpenShell did not confirm that a sandbox is gone; the sandbox may still be running."""

    def __init__(self) -> None:
        super().__init__("OpenShell did not confirm that the sandbox was deleted; it may still be running.")
