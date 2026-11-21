# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inputs and prepared work exchanged before an experiment job is launched."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ExperimentTaskContext:
    """Supply experiment artifact paths without exposing its owning service.

    Paths retain their stored spelling so a backend can validate symlink
    ancestors before resolving them against its workspace root.
    """

    experiment_id: str
    run_dir_path: Path | None
    report_md_path: Path | None


@dataclass(frozen=True, slots=True)
class PreparedExperimentTask:
    """Describe work and state that must be persisted before execution.

    Backends may supply evidence fields through ``record_updates``. The
    experiment service validates these against its record model and retains
    ownership of lifecycle transitions and persistence.
    """

    task: str
    launch_metadata: dict[str, object] = field(default_factory=dict)
    record_updates: dict[str, object] = field(default_factory=dict)
