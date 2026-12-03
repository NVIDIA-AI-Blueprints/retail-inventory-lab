# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Map the sandbox ``gpus`` setting to CLI flags and CDI devices.

A bare ``--gpu`` is one GPU, so "all" adds the CDI device ``nvidia.com/gpu=all``
to the driver configuration, which the sandbox create builder merges with the
mounts into one ``--driver-config-json``. OpenShell then gives the sandbox the
GPUs' device nodes itself; the policy does not list them.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .models import GpuFlags, GpuRequest

NVIDIA_ALL_CDI_DEVICE = "nvidia.com/gpu=all"
_LOGGER = logging.getLogger(__name__)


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


def available_gpus(requested: GpuRequest, device_dir: Path) -> GpuRequest:
    """Return the GPU setting to use: ``all`` becomes ``none`` on a host without NVIDIA devices."""
    if requested == "all" and not (device_dir / "nvidiactl").exists():
        _LOGGER.info("No NVIDIA GPU devices were found; sandboxes start without GPUs.")
        return "none"
    return requested
