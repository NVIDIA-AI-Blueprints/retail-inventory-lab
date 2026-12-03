# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Refresh the sandbox image.

OpenShell's Docker driver pulls an image that is missing and otherwise uses the
local copy, so a moving tag such as ``latest`` stays where it was until it is
pulled again.
"""

from __future__ import annotations

import logging
from typing import Final

from .errors import ImageError
from .openshell import CommandRunner, run_command

PULL_TIMEOUT_SECONDS: Final = 1200.0
_LOG_LINES: Final = 20
_LOGGER = logging.getLogger(__name__)


async def pull_image(image: str, *, runner: CommandRunner = run_command) -> None:
    """Pull ``image`` with Docker. Raises ``ImageError`` when Docker cannot be run or the pull fails."""
    try:
        pulled = await runner(["docker", "pull", image], timeout=PULL_TIMEOUT_SECONDS, env={})
    except FileNotFoundError:
        raise ImageError("the docker command is not on PATH") from None
    if pulled.timed_out or pulled.returncode != 0:
        # Pull output names the registry and layers, not secrets, and is the only way to see why it failed.
        tail = "\n".join((pulled.stdout + pulled.stderr).splitlines()[-_LOG_LINES:])
        _LOGGER.warning("Docker could not pull the sandbox image %s:\n%s", image, tail)
        raise ImageError(f"Docker could not pull the sandbox image {image}")
