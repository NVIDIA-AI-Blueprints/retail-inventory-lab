# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private trajectory field contract and bounded recording ownership."""

from __future__ import annotations

import torch
from torch import Tensor

TRAJECTORY_FIELDS = (
    "inventory",
    "inventory_after_arrivals",
    "demand",
    "lost_sales",
    "costs",
    "actions",
    "costs_by_node_sku",
    "realized_inbound_shipments_by_node_sku",
    "lead_times",
)


def validate_trajectory_options(
    store: bool,
    fields: tuple[str, ...] | None,
    chunk_size: int | None,
) -> tuple[str, ...]:
    if not store and (fields is not None or chunk_size is not None):
        raise ValueError("trajectory options require store_trajectories=True")
    if fields is not None and (
        not isinstance(fields, tuple)
        or not fields
        or any(not isinstance(name, str) or name not in TRAJECTORY_FIELDS for name in fields)
        or len(set(fields)) != len(fields)
    ):
        raise ValueError("trajectory_fields must be a nonempty tuple of unique known field names")
    if chunk_size is not None and (isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0):
        raise ValueError("trajectory_chunk_size must be a positive integer")
    return tuple(name for name in TRAJECTORY_FIELDS if fields is None or name in fields)


class TrajectoryRecorder:
    """One device chunk and one pinned staging chunk, drained before reuse.

    Copies use the producer's current stream, preserving input readiness without
    cross-stream hazards. Boundary backpressure intentionally synchronizes; no
    asynchronous source or pinned allocation survives a boundary, even on error.
    Complete outputs are pageable CPU allocations and can grow with episode count.
    The default unchunked path retains legacy device clones and concatenation.
    """

    def __init__(
        self,
        shapes: dict[str, tuple[int, ...]],
        batch: int,
        horizon: int,
        episodes: int,
        device: torch.device,
        chunk_size: int | None,
    ):
        self.chunked = chunk_size is not None
        self.width = min(chunk_size or horizon, horizon)
        self.horizon = horizon
        self.device = device
        self.buffers = {
            name: torch.empty((batch, self.width, *shape), device=device, dtype=torch.float32)
            for name, shape in shapes.items()
        }
        self.collected: dict[str, list[Tensor]] = {name: [] for name in shapes}
        self.outputs = (
            {
                name: torch.empty((episodes, horizon, *shape), device="cpu", dtype=torch.float32)
                for name, shape in shapes.items()
            }
            if self.chunked
            else {}
        )
        self.staging = (
            {name: torch.empty_like(value, device="cpu", pin_memory=True) for name, value in self.buffers.items()}
            if self.chunked and device.type == "cuda"
            else {}
        )
        self.device_storage_bytes = (
            sum(t.numel() * t.element_size() for t in self.buffers.values()) if device.type == "cuda" else 0
        )
        self.pinned_storage_bytes = sum(t.numel() * t.element_size() for t in self.staging.values())

    def record(self, name: str, period: int, value: Tensor) -> None:
        if name in self.buffers:
            self.buffers[name][:, period % self.width].copy_(value.detach() if self.chunked else value)

    def boundary(self, period: int, episode_offset: int, count: int) -> None:
        if not self.chunked or ((period + 1) % self.width and period + 1 != self.horizon):
            return
        length = period % self.width + 1
        start = period + 1 - length
        with torch.profiler.record_function("inventory_lab.rollout.trajectory_export"):
            if self.staging:
                # Synchronize in finally even if a later copy raises: all prior
                # copies must finish before Python releases/reuses their storage.
                try:
                    for name, value in self.buffers.items():
                        self.staging[name].copy_(value, non_blocking=True)
                finally:
                    event = torch.cuda.Event()  # type: ignore[no-untyped-call]
                    event.record(torch.cuda.current_stream(self.device))
                    event.synchronize()
            for name, value in self.buffers.items():
                source = self.staging.get(name, value)
                self.outputs[name][episode_offset : episode_offset + count, start : period + 1].copy_(
                    source[:count, :length]
                )

    def end_cycle(self, count: int) -> None:
        if not self.chunked:
            for name, value in self.buffers.items():
                self.collected[name].append(value[:count].clone())

    def finish(self) -> dict[str, Tensor]:
        with torch.profiler.record_function("inventory_lab.rollout.trajectory_export"):
            return (
                self.outputs
                if self.chunked
                else {name: torch.cat(values).cpu() for name, values in self.collected.items()}
            )
