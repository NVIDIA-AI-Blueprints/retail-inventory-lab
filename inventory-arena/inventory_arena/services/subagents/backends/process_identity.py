# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identify a process group leader independently of PID reuse.

Backends that start a process in its own group signal the group by the
leader's PID. Once the leader is gone and the group is empty, the kernel can
give that number to an unrelated process, so a backend compares identities
before it sends a signal.
"""

from __future__ import annotations

import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class ProcessIdentity(BaseModel):
    """Identify one Linux process independently of PID reuse and reboot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pid: int = Field(gt=0)
    boot_id: str
    start_ticks: int = Field(ge=0)


def process_identity(pid: int) -> ProcessIdentity | None:
    """Return the identity of a running process group leader, or None when there is none to read.

    None means the PID names no process, a process that leads no group, or a
    platform without Linux ``/proc``.
    """
    if sys.platform != "linux":
        return None
    try:
        fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", maxsplit=1)[1].split()
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
        if int(fields[2]) != pid:
            return None
        return ProcessIdentity(pid=pid, boot_id=boot_id, start_ticks=int(fields[19]))
    except (OSError, ValueError, IndexError):
        return None
