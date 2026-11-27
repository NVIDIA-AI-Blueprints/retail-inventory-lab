# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Map the sandbox ``gpus`` setting to CLI flags and CDI devices.

Unverified on a GPU host: these mappings come from the 0.1.8 CLI help and
documentation. A bare ``--gpu`` is one GPU, so "all" adds the CDI device
``nvidia.com/gpu=all`` to the driver configuration, which the sandbox create
builder merges with the mounts into one ``--driver-config-json``. Nothing here
was checked on a machine with GPUs or with a gateway.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

GpuRequest = Literal["all", "none"] | int
NVIDIA_ALL_CDI_DEVICE = "nvidia.com/gpu=all"


@dataclass(frozen=True, slots=True)
class GpuFlags:
    """CLI arguments for the GPU setting, plus the CDI devices that belong in the driver configuration."""

    args: tuple[str, ...]
    cdi_devices: tuple[str, ...]


def gpu_flags(gpus: GpuRequest) -> GpuFlags:
    """Return the flags for ``all`` (every GPU through CDI), ``none``, or an integer count."""
    if isinstance(gpus, str):
        if gpus == "none":
            return GpuFlags(args=(), cdi_devices=())
        if gpus == "all":
            return GpuFlags(args=("--gpu",), cdi_devices=(NVIDIA_ALL_CDI_DEVICE,))
        raise ValueError("gpus must be 'all', 'none', or a positive integer")
    if isinstance(gpus, bool) or not isinstance(gpus, int) or gpus < 1:
        raise ValueError("gpus must be 'all', 'none', or a positive integer")
    return GpuFlags(args=("--gpu", str(gpus)), cdi_devices=())
