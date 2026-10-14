# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Profiler event attribution correctness, independent of CUDA capture."""

import pytest
import torch
from torch.autograd.profiler_util import FunctionEvent

from tests.profiler_helpers import assert_profile_range_has_no_sync_or_d2h


def _function_event(
    event_id: int,
    name: str,
    *,
    device_type: torch.autograd.DeviceType = torch.autograd.DeviceType.CPU,
    linked_correlation_id: int = 0,
) -> FunctionEvent:
    return FunctionEvent(
        id=event_id,
        name=name,
        thread=1,
        start_us=float(event_id),
        end_us=float(event_id + 1),
        use_device="cuda",
        device_type=device_type,
        linked_correlation_id=linked_correlation_id,
    )


def test_profile_range_attributes_linked_d2h_device_event() -> None:
    range_name = "configured_hot_path"
    profile_range = _function_event(1, range_name)
    runtime_copy = _function_event(2, "cudaMemcpyAsync")
    runtime_copy.set_cpu_parent(profile_range)
    assert_profile_range_has_no_sync_or_d2h(
        [profile_range, runtime_copy],
        range_name,
    )

    device_copy = _function_event(
        3,
        "Memcpy DtoH",
        device_type=torch.autograd.DeviceType.CUDA,
        linked_correlation_id=runtime_copy.id,
    )
    with pytest.raises(AssertionError, match="Memcpy DtoH"):
        assert_profile_range_has_no_sync_or_d2h(
            [profile_range, runtime_copy, device_copy],
            range_name,
        )

    dynamic_index = _function_event(4, "aten::nonzero")
    dynamic_index.set_cpu_parent(profile_range)
    with pytest.raises(AssertionError, match="aten::nonzero"):
        assert_profile_range_has_no_sync_or_d2h(
            [profile_range, dynamic_index],
            range_name,
        )
