# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scoped profiler assertions shared by CUDA performance gates."""

from collections.abc import Iterable

import torch
from torch.autograd.profiler_util import FunctionEvent


def assert_profile_range_has_no_sync_or_d2h(
    events: Iterable[FunctionEvent],
    range_name: str,
    *,
    require_cuda_activity: bool = False,
) -> None:
    """Reject synchronization, D2H copies, and dynamic indices in one range."""
    all_events = list(events)
    selected_indices: set[int] = set()
    selected_ids: set[int] = set()
    for index, event in enumerate(all_events):
        current = event
        while current is not None:
            if current.name == range_name:
                selected_indices.add(index)
                selected_ids.add(event.id)
                break
            current = current.cpu_parent

    assert selected_indices, f"profile range {range_name!r} was not recorded"
    # CUDA activities have no cpu_parent; Kineto links them to CPU events by
    # correlation ID instead.
    changed = True
    while changed:
        changed = False
        for index, event in enumerate(all_events):
            if index in selected_indices:
                continue
            if event.linked_correlation_id > 0 and event.linked_correlation_id in selected_ids:
                selected_indices.add(index)
                selected_ids.add(event.id)
                changed = True

    if require_cuda_activity:
        assert any(all_events[index].device_type == torch.autograd.DeviceType.CUDA for index in selected_indices), (
            f"{range_name} recorded no linked CUDA activities"
        )

    forbidden = (
        "cudadevicesynchronize",
        "cudastreamsynchronize",
        "cudaeventsynchronize",
        "cudamemcpydtoh",
        "memcpy dtoh",
        "memcpy d2h",
        "aten::nonzero",
    )
    offenders = [
        all_events[index].name
        for index in sorted(selected_indices)
        if any(token in all_events[index].name.lower() for token in forbidden)
    ]
    assert not offenders, f"{range_name} contains forbidden CUDA events: {offenders}"
