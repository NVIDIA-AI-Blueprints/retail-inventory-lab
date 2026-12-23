# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data types of the sandbox service: what each sandbox needs, and what the OpenShell CLI is asked and says."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

# Where a subagent runs, decided once at startup.
AgentState = Literal["host", "sandbox", "refused"]

GpuRequest = Literal["all", "none"] | int


@dataclass(frozen=True, slots=True)
class SandboxedAgent:
    """What one ACP subagent's sandbox needs: its configuration, and its stage's session options.

    ``writes`` gives it ``src/``, ``configs/`` and ``runs/``; ``arena_mcp`` lets it
    reach the selected MCP endpoint; ``session_root`` holds its isolated session directories.
    ``model_hosts`` are endpoint entries it may reach beyond its preset's model service.
    """

    type: str
    env: tuple[str, ...] = ()
    model_hosts: tuple[str, ...] = ()
    writes: bool = False
    arena_mcp: Literal["judge", "manager"] | None = None
    session_root: Path | None = None


@dataclass(frozen=True, slots=True)
class GpuFlags:
    """CLI arguments for the GPU setting, plus the CDI devices that belong in the driver configuration."""

    args: tuple[str, ...]
    cdi_devices: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CommandResult:
    """The outcome of one subprocess; ``timed_out`` means the process group was killed."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


@dataclass(frozen=True, slots=True)
class Mount:
    """One Docker driver mount: a host directory (bind) or a named volume, at a path in the sandbox."""

    kind: Literal["bind", "volume"]
    source: str
    target: str
    read_only: bool


@dataclass(frozen=True, slots=True)
class SandboxInfo:
    """The fields Arena reads from a sandbox response; each is None when the key is absent."""

    name: str | None
    phase: str | None
    labels: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SandboxCreateSpec:
    """Everything one ``sandbox create`` call needs; flags are built only from these fields.

    ``image`` None leaves out ``--from``, so OpenShell uses its default image.
    ``command`` is the sandbox's main process, which keeps it running.
    """

    name: str
    image: str | None
    policy_file: Path
    labels: Mapping[str, str]
    gpu: GpuFlags
    mounts: tuple[Mount, ...]
    providers: tuple[str, ...] = ()
    command: tuple[str, ...] = ()
