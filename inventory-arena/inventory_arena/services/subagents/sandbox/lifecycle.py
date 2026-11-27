# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create a run's sandbox, wait until it is ready, and verify that it is gone.

Every wait is bounded by a module-level timeout that tests may shrink. Deletion
is judged by absence: a successful delete acknowledgement alone does not count,
and a sandbox the gateway cannot describe counts as not verified.
"""

from __future__ import annotations

import asyncio
import logging

from .decision import REASON_START_FAILED
from .errors import SandboxCleanupError, SandboxEnvironmentError
from .openshell import CliError, OpenShellCli, SandboxCreateSpec

READY_TIMEOUT_SECONDS = 300.0
READY_POLL_SECONDS = 1.0
ABSENCE_TIMEOUT_SECONDS = 60.0
ABSENCE_POLL_SECONDS = 1.0
_READY_PHASE = "ready"
_FAILED_PHASES = frozenset({"failed", "error"})
_LOGGER = logging.getLogger(__name__)


async def create_ready_sandbox(cli: OpenShellCli, spec: SandboxCreateSpec) -> None:
    """Create a sandbox and wait until the gateway reports it ready.

    Raises ``SandboxEnvironmentError`` when creation fails, the sandbox reports
    a failed phase, or it is not ready within ``READY_TIMEOUT_SECONDS``.
    """
    try:
        _ = await cli.sandbox_create(spec)
    except (CliError, ValueError) as exc:
        raise SandboxEnvironmentError(REASON_START_FAILED) from exc
    loop = asyncio.get_running_loop()
    deadline = loop.time() + READY_TIMEOUT_SECONDS
    while True:
        try:
            current = await cli.sandbox_get(spec.name)
        except CliError as exc:
            raise SandboxEnvironmentError(REASON_START_FAILED) from exc
        if current is not None:
            phase = (current.phase or "").lower()
            if phase == _READY_PHASE:
                return
            if phase in _FAILED_PHASES:
                raise SandboxEnvironmentError(REASON_START_FAILED)
        if loop.time() >= deadline:
            raise SandboxEnvironmentError(REASON_START_FAILED)
        await asyncio.sleep(READY_POLL_SECONDS)


async def delete_and_verify(cli: OpenShellCli, name: str) -> None:
    """Request deletion, then poll until the gateway no longer reports the sandbox.

    A failed delete request does not end the wait: the sandbox may already be
    going. Raises ``SandboxCleanupError`` when absence is not confirmed in time.
    """
    try:
        await cli.sandbox_delete(name)
    except CliError:
        _LOGGER.warning("OpenShell rejected the delete request for sandbox %s; checking whether it is gone.", name)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + ABSENCE_TIMEOUT_SECONDS
    while True:
        try:
            if await cli.sandbox_get(name) is None:
                return
        except CliError:
            # Not confirmed gone; keep polling until the deadline.
            pass
        if loop.time() >= deadline:
            raise SandboxCleanupError()
        await asyncio.sleep(ABSENCE_POLL_SECONDS)
