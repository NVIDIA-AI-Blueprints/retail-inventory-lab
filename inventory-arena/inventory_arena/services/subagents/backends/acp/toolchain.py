# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install an ACP preset once per Arena lifetime, outside npx's mutable cache."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from .process import ProcessExecutor, _stop_process

_LOGGER = logging.getLogger(__name__)
_INSTALL_TIMEOUT_SECONDS = 600
_INSTALL = '''set -eu
prefix="$HOME/.arena/toolchains/$1"
npm install --prefix "$prefix" --no-save --package-lock=false --no-audit --no-fund --prefer-online -- "$2" >&2
test -x "$prefix/node_modules/.bin/$3"
printf '%s\\n' "$prefix/node_modules/.bin/$3"
'''


@dataclass(slots=True)
class NpmToolchain:
    """A private install shared by every session of one configured backend.

    A fresh prefix on each Arena startup avoids replacing a binary that
    OpenShell already pinned. The sandbox's persistent home also preserves
    this install if its container is recovered during the same Arena run.
    """

    package: str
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
        """Resolve latest once in the adapter's host or sandbox, failing startup on errors."""
        if self._command is not None:
            return
        _LOGGER.info("Installing %s for this Arena run.", self.package)
        process = await (executor or asyncio.create_subprocess_exec)(
            "sh", "-c", _INSTALL, "arena-toolchain", self._id, self.package, self.executable,
            cwd=str(cwd), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), _INSTALL_TIMEOUT_SECONDS)
            if process.returncode != 0:
                raise RuntimeError(
                    f"Could not install {self.package} (exit {process.returncode}); "
                    "check npm and registry access, then restart Arena."
                )
            command = stdout.decode().strip()
            if not command.startswith("/") or "\n" in command:
                raise RuntimeError("Toolchain installation did not return an absolute executable path.")
            self._command = command
            _LOGGER.info("Prepared ACP toolchain at %s.", command)
        finally:
            await _stop_process(process)
