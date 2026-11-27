# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Settings that the application passes to the subagent service for sandboxed runs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ....config import ACPBackendConfig
from .gpus import GpuRequest
from .policy import ArenaListener


@dataclass(frozen=True, slots=True)
class SandboxSettings:
    """What sandboxed runs need, all taken from configuration by the application.

    ``agents`` holds the configuration of each ACP subagent; only these can run in
    a sandbox. ``state_root`` is a private host directory, outside the checkout,
    that holds each run's scratch directory, the judge's fresh state, and the
    developer's retained state. ``listener`` is the judge listener's address on
    the Docker bridge, required for judge runs. ``device_dir`` is where GPU
    device nodes are looked up; it is ``/dev`` except in tests. ``project`` is the
    16-hex project digest from ``config.project_digest``, which labels sandboxes;
    the readable repository name is never a label value.
    """

    image: str | None
    providers: tuple[str, ...]
    gpus: GpuRequest
    gateway: str | None
    project: str
    state_root: Path
    agents: Mapping[str, ACPBackendConfig]
    listener: ArenaListener | None = None
    device_dir: Path = Path("/dev")
    # Where developers' retained state directories live, one per agent and experiment. The application
    # passes AGENT_ROOT/projects/<key>/sandboxes; unset, they stay under state_root.
    retained_root: Path | None = None

    def retained_state_root(self) -> Path:
        """Return the directory that holds each developer's retained state, by agent and experiment."""
        return self.retained_root if self.retained_root is not None else self.state_root / "agent-state"

    def complete_for(self, subagent: str) -> bool:
        """Return whether the subagent has everything a sandboxed run needs from configuration."""
        agent = self.agents.get(subagent)
        return (
            self.image is not None
            and bool(self.providers)
            and agent is not None
            and agent.container_path is not None
        )


@dataclass(frozen=True, slots=True)
class SandboxLaunch:
    """What the backend factory needs to start one run's adapter inside its sandbox."""

    run_id: str
    subagent: str
    sandbox_name: str
    workdir: str
    env: tuple[tuple[str, str], ...]
    gateway: str | None
