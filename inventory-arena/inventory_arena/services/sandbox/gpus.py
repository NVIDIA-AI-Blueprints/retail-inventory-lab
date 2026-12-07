# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Map the sandbox ``gpus`` setting to CLI flags and CDI devices.

A bare ``--gpu`` is one GPU, so "all" adds the CDI device ``nvidia.com/gpu=all``
to the driver configuration, which the sandbox create builder merges with the
mounts into one ``--driver-config-json``. OpenShell then gives the sandbox the
GPUs' device nodes itself; the policy does not list them.
"""

from __future__ import annotations

import json
import logging
import subprocess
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


def docker_cdi_status() -> bool | None:
    """Inspect the Docker daemon's CDI capability; None means the check was inconclusive."""
    try:
        result = subprocess.run(
            ["docker", "info", "--format", "{{json .CDISpecDirs}}"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        dirs = json.loads(result.stdout)
        return bool(dirs) if isinstance(dirs, list) else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def available_gpus(requested: GpuRequest, device_dir: Path) -> GpuRequest:
    """Resolve a default GPU request, or reject an explicit count that cannot be satisfied."""
    if requested == "none":
        return requested
    devices = [path for path in device_dir.glob("nvidia[0-9]*") if path.name[6:].isdigit()]
    reason = None
    if not (device_dir / "nvidiactl").exists() or not devices:
        reason = "no NVIDIA GPU devices were found"
    elif isinstance(requested, int) and len(devices) < requested:
        reason = f"requested {requested} GPUs but only {len(devices)} NVIDIA devices were found"
    else:
        cdi = docker_cdi_status()
        if cdi is False:
            reason = "Docker CDI support is disabled"
        elif cdi is None:
            _LOGGER.warning("Could not check Docker CDI support; OpenShell will validate the GPU request.")
    if reason is None:
        return requested
    guidance = "See the OpenShell sandbox documentation for GPU and CDI setup."
    if requested == "all":
        _LOGGER.warning("%s; sandboxes will start without GPUs. %s", reason, guidance)
        return "none"
    raise ValueError(f"{reason}; {guidance}")
