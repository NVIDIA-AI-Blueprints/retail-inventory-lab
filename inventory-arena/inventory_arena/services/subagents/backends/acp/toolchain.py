# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare private ACP tools once per Arena lifetime, using any package manager."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from .process import ProcessExecutor, _stop_process

_LOGGER = logging.getLogger(__name__)
_SETUP_TIMEOUT_SECONDS = 600
_SETUP = '''set -eu
export ARENA_TOOLCHAIN_DIR="$HOME/.arena/toolchains/$1"
mkdir -p "$ARENA_TOOLCHAIN_DIR"
sh -eu -c "$2" >&2
test -x "$ARENA_TOOLCHAIN_DIR/$3"
printf '%s\\n' "$ARENA_TOOLCHAIN_DIR/$3"
'''


@dataclass(slots=True)
class ACPToolchain:
    """A private install shared by every session of one configured backend.

    A fresh prefix on each Arena startup avoids replacing a binary that
    OpenShell already pinned. The sandbox's persistent home also preserves
    this install if its container is recovered during the same Arena run.
    """

    setup_command: str
    executable: str
    _id: str = field(default_factory=lambda: uuid4().hex)
    _command: str | None = None

    @property
    def command(self) -> str:
        """Return the prepared executable; session launch must never install."""
        if self._command is None:
            raise RuntimeError("ACP toolchain is not prepared; start Arena before dispatching work.")
        return self._command

    async def prepare(self, *, executor: ProcessExecutor | None, cwd: Path) -> None:
        """Run setup once in the adapter's host or sandbox, failing startup on errors."""
        if self._command is not None:
            return
        _LOGGER.info("Preparing ACP toolchain for this Arena run.")
        process = await (executor or asyncio.create_subprocess_exec)(
            "sh", "-c", _SETUP, "arena-toolchain", self._id, self.setup_command, self.executable,
            cwd=str(cwd), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), _SETUP_TIMEOUT_SECONDS)
            if process.returncode != 0:
                raise RuntimeError(
                    f"Could not prepare ACP toolchain (exit {process.returncode}); "
                    "check setup_command and its executable, then restart Arena."
                )
            command = stdout.decode().strip()
            if not command.startswith("/") or "\n" in command:
                raise RuntimeError("Toolchain setup did not return an absolute executable path.")
            self._command = command
            _LOGGER.info("Prepared ACP toolchain at %s.", command)
        finally:
            await _stop_process(process)
