# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native rollout collection and globally permuted, independently sampled SKUs."""

from __future__ import annotations

import torch
import torch.distributed as dist
from inventory_lab.distributed import allreduce_mean
from numerics import ActorCritic
from reference.collector import NativeCollector
from reference.features import Projection
from reference.model import gae


@torch.no_grad()
def collect(
    model: ActorCritic,
    projection: Projection,
    collector: NativeCollector,
    generator: torch.Generator,
    steps: int,
    next_groups: list[list[int]],
) -> dict[str, torch.Tensor]:
    """Capture pre-reset successors, stop GAE across resets, and normalize globally.

    Each local group remains intact for its full horizon. The caller supplies
    registered subsequent groups; exhaustion is an error, not implicit reseeding.
    """
    rows = []
    flows = torch.zeros(3, 12, device=projection.q_scale.device, dtype=torch.float64)
    for _ in range(steps):
        if collector.day == collector.horizon:
            if not next_groups:
                raise RuntimeError("Registered native groups exhausted")
            collector.reset(next_groups.pop(0))
        dynamic = projection.dynamic(collector.state)
        features = projection.features(dynamic)
        value = model.critic(features)
        request, gates, u, ell, pars = model.distribution.sample(features, generator)
        reward, _, successor, reset = collector.advance(projection.native(request))
        successor_value = model.critic(projection.features(successor))
        realized = projection.canonical(
            collector.state.realized_shipments[
                :, collector.c.graph.action_edge, collector.c.graph.action_sku
            ]
        )
        flows[0] += request.double().sum((0, 1))
        flows[1] += realized.double().sum((0, 1))
        flows[2] += gates.double().sum((0, 1))
        rows.append(
            {
                "dynamic": dynamic,
                "value": value,
                "reward": reward,
                "successor_value": successor_value,
                "gate": gates,
                "u": u,
                "ell": ell,
                "logp": pars[0],
                "logoff": pars[1],
                "mu": pars[2],
                "sigma": pars[3].expand_as(pars[2]).clone(),
                "reset": torch.full(
                    (collector.b,), reset, device=features.device, dtype=torch.bool
                ),
            }
        )
    stacked = {key: torch.stack([row[key] for row in rows]) for key in rows[0]}
    adv, returns = gae(
        stacked["reward"],
        stacked["value"],
        stacked["successor_value"],
        stacked["reset"],
        torch.zeros_like(stacked["reset"]),
    )
    rms = allreduce_mean(adv.square().mean()).sqrt().clamp_min(1e-8)
    stacked["advantage"] = adv / rms
    stacked["returns"] = returns
    keep = [
        "dynamic",
        "gate",
        "u",
        "ell",
        "logp",
        "logoff",
        "mu",
        "sigma",
        "advantage",
        "returns",
    ]
    flat = {
        key: stacked[key].reshape(-1, 12)
        if stacked[key].ndim == 4
        else stacked[key].flatten()
        for key in keep
    }
    flat["diag_flows"] = flows[None]
    flat["diag_advantage_rms"] = rms.reshape(1)
    flat["diag_reward"] = torch.stack(
        (
            stacked["reward"].double().sum(),
            torch.tensor(
                stacked["reward"].numel(), device=rms.device, dtype=torch.float64
            ),
        )
    )[None]
    ordered = projection.q_scale.argsort(stable=True)
    cohorts = [ordered[:600]] + [ordered[i * 500 : (i + 1) * 500] for i in range(4)]
    moments = []
    for ids in cohorts:
        target = returns[..., ids].double()
        error = target - stacked["value"][..., ids].double()
        moments.append(
            torch.stack(
                (
                    torch.tensor(
                        target.numel(), device=rms.device, dtype=torch.float64
                    ),
                    target.sum(),
                    target.square().sum(),
                    error.sum(),
                    error.square().sum(),
                )
            )
        )
    flat["diag_critic_moments"] = torch.stack(moments)[None]
    return flat


def gather_rollout(local: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Replicate compact rank-major rollout data for one true global permutation.

    Only compact dynamic data and likelihood/target fields move; static 635-field
    inputs are reconstructed after SKU indexing. Whole-rank blocks each contain
    complete rows of 2,000 SKUs, so global index modulo 2,000 is the SKU identity.
    """
    if not dist.is_initialized():
        return local
    combined = {}
    world = dist.get_world_size()
    for key, value in local.items():
        target = torch.empty(
            (world * len(value), *value.shape[1:]),
            device=value.device,
            dtype=value.dtype,
        )
        dist.all_gather_into_tensor(target, value.contiguous())
        combined[key] = target
    return combined


def minibatch(
    batch: dict[str, torch.Tensor], index: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Gather one independent-SKU logical shard using a common index vector."""
    return {
        key: value[index] for key, value in batch.items() if not key.startswith("diag_")
    }
