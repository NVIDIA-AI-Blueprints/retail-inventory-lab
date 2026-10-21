# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pre-allocated scratch tensors for the transition hot path.

Each ``step()`` call needs several initialized work tensors whose shapes
are fixed for the lifetime of a rollout (they depend only on B, N, E, K,
L_max, and num_pools — all constant).  Allocating them once and zeroing or overwriting
in-place avoids per-step GPU allocator pressure.

These tensors are *not* MDP state and must not be persisted or inspected
between steps.  ``SimState`` is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from inventory_lab.graph.types import CompiledGraph


@dataclass
class StepBuffers:
    """Scratch workspace reused across transition steps.

    Each operation initializes its scratch before reading it: zeroing scatter
    targets or overwriting the pipeline prefix and clearing its final bucket.
    No stale data can leak between steps.

    Attributes
    ----------
    arrivals : Tensor, shape (B, N, K), float32
        Scatter target for pipeline-arrival aggregation (transition step 1).
    deductions : Tensor, shape (B, N, K), float32
        Scatter target for shipment-deduction aggregation (transition step 5).
    new_pipeline : Tensor, shape (B, E, K, L_max), float32
        Next-period pipeline built by shift + insert (transition step 6).
    a_ek : Tensor, shape (B, E, K), float32
        Dense action expansion in rationing (step 4, stage 1).
    total_out : Tensor, shape (B, N, K), float32
        Per-source outbound request totals in rationing (step 4, stage 1).
    ratio : Tensor, shape (B, N, K), float32
        Per-source-node rationing scale factors (step 4, stage 1).
    pool_consumption : Tensor, shape (B, num_pools), float32
        Capacity-pool consumption scratch (step 4, stage 2b).
        Shape is ``(B, 0)`` when no pools exist.
    demand_noise : Tensor, shape (B, N_ret, K), float32
        Scratch for `DemandSampler.sample`'s standard-normal draw (step 7).
    lead_time_noise : Tensor, shape (B, E, K), float32
        Scratch for `LeadTimeModule.sample`'s standard-normal draw in
        stochastic mode (step 6 input). Unused in fixed mode but kept for
        signature stability.
    """

    arrivals: Tensor
    deductions: Tensor
    new_pipeline: Tensor
    a_ek: Tensor
    total_out: Tensor
    ratio: Tensor
    pool_consumption: Tensor
    demand_noise: Tensor
    lead_time_noise: Tensor

    @classmethod
    def create(
        cls,
        batch_size: int,
        graph: CompiledGraph,
        L_max: int,
        device: torch.device | str,
    ) -> StepBuffers:
        """Allocate all scratch tensors once on *device*.

        Parameters
        ----------
        batch_size:
            Number of parallel environments (B).
        graph:
            Compiled graph providing N, E, K, and capacity-pool count.
        L_max:
            Maximum lead time in periods (pipeline depth).
        device:
            Target device (e.g. ``"cuda:0"``).
        """
        dev = torch.device(device)
        B = batch_size
        N = graph.num_nodes
        E = graph.num_edges
        K = graph.num_skus
        num_pools = graph.capacity_pools.pool_daily_cap.shape[0]
        N_ret = int(graph.retailer_mask.sum().item())

        return cls(
            arrivals=torch.zeros(B, N, K, dtype=torch.float32, device=dev),
            deductions=torch.zeros(B, N, K, dtype=torch.float32, device=dev),
            new_pipeline=torch.zeros(B, E, K, L_max, dtype=torch.float32, device=dev),
            a_ek=torch.zeros(B, E, K, dtype=torch.float32, device=dev),
            total_out=torch.zeros(B, N, K, dtype=torch.float32, device=dev),
            ratio=torch.ones(B, N, K, dtype=torch.float32, device=dev),
            pool_consumption=torch.zeros(B, num_pools, dtype=torch.float32, device=dev),
            demand_noise=torch.empty(B, N_ret, K, dtype=torch.float32, device=dev),
            lead_time_noise=torch.empty(B, E, K, dtype=torch.float32, device=dev),
        )


__all__ = ["StepBuffers"]
