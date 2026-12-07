# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the GPU setting to flag mapping."""

from __future__ import annotations

import pytest

from inventory_arena.services.sandbox import gpus
from inventory_arena.services.sandbox.gpus import gpu_flags
from inventory_arena.services.sandbox.models import GpuFlags


@pytest.mark.parametrize(("output", "expected"), [('["/etc/cdi"]', True), ("[]", False), ("null", None), ("bad", None)])
def test_docker_cdi_status(monkeypatch: pytest.MonkeyPatch, output: str, expected: bool | None) -> None:
    """Use the daemon's reported CDI directories, and treat unrecognised output as unknown."""
    from types import SimpleNamespace

    monkeypatch.setattr(gpus.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=output))
    assert gpus.docker_cdi_status() is expected


def test_all_maps_to_a_bare_gpu_flag_and_the_cdi_all_device() -> None:
    assert gpu_flags("all") == GpuFlags(args=("--gpu",), cdi_devices=("nvidia.com/gpu=all",))


def test_a_count_maps_to_gpu_with_the_count_and_no_cdi_device() -> None:
    assert gpu_flags(2) == GpuFlags(args=("--gpu", "2"), cdi_devices=())
    assert gpu_flags(1) == GpuFlags(args=("--gpu", "1"), cdi_devices=())


def test_none_maps_to_no_flags() -> None:
    assert gpu_flags("none") == GpuFlags(args=(), cdi_devices=())


@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, "some", "ALL", ""])
def test_other_values_are_refused(value: object) -> None:
    with pytest.raises(ValueError):
        gpu_flags(value)  # type: ignore[arg-type]
