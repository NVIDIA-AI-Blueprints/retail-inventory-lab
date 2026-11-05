# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Training-only imitation KL on supported routes of low-demand SKUs."""

from __future__ import annotations

import copy

import torch
import torch.distributed as dist
from inventory_lab.sim import SimState
from torch import Tensor
from torch.nn import functional as F

from common.gated_mlp_policy.bundle import POLICY_FAMILY
from common.gated_mlp_policy.model import GatedActorCritic
from common.policy_bundle import family


def masked_joint_kl(
    student_logits: Tensor,
    student_locations: Tensor,
    parent_logits: Tensor,
    parent_locations: Tensor,
    route_indices: Tensor,
    quantity_std: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return mean gate KL, gated quantity KL, and threshold disagreement.

    Actor input tensors have shape [batch, SKU, edge]; route_indices contains
    static flattened SKU/edge indices. Each returned statistic is a scalar.
    All masked routes must be supported, so their effective gate logits equal
    the raw logits. With shared fixed quantity scale and action transform, the
    joint KL(parent || student) is Bernoulli KL plus parent opening probability
    times Normal KL. The mean weights each protected route decision equally.
    Parent tensors are detached here as well as in teacher inference.
    """
    parent_logits = parent_logits.detach().flatten(-2).index_select(-1, route_indices)
    parent_locations = (
        parent_locations.detach().flatten(-2).index_select(-1, route_indices)
    )
    student_logits = student_logits.flatten(-2).index_select(-1, route_indices)
    student_locations = student_locations.flatten(-2).index_select(-1, route_indices)
    parent_probability = parent_logits.sigmoid()
    gate_kl = F.binary_cross_entropy_with_logits(
        student_logits, parent_probability, reduction="none"
    ) - F.binary_cross_entropy_with_logits(
        parent_logits, parent_probability, reduction="none"
    )
    quantity_kl = (
        parent_probability
        * (student_locations - parent_locations).square()
        / (2.0 * quantity_std**2)
    )
    disagreement = ((student_logits >= 0) != (parent_logits >= 0)).float().mean()
    return gate_kl.mean(), quantity_kl.mean(), disagreement.detach()


class ImitationAnchor:
    """Frozen imitation teacher and a static mask derived from native forecasts.

    This object belongs to the trainer, never the deployable model or bundle.
    Construct it before PPO updates from the explicitly loaded imitation parent.
    """

    def __init__(
        self,
        parent: GatedActorCritic,
        initial_state: SimState,
        *,
        max_retailer_demand: float,
    ) -> None:
        """Freeze a parent copy and select SKUs by maximum retailer mean demand."""
        if family(parent) != POLICY_FAMILY:
            raise ValueError("imitation_anchor requires the per-SKU gated MLP family")
        forecast = initial_state.policy_inputs.demand_forecast.mu
        if forecast.ndim != 3 or forecast.shape[-1] != parent.eligible_mask.shape[0]:
            raise ValueError("Expected native demand mean [environment, retailer, SKU]")
        if not torch.equal(forecast, forecast[:1].expand_as(forecast)):
            raise ValueError("imitation_anchor requires identical initial forecasts")
        if not bool(torch.isfinite(forecast).all() & (forecast >= 0).all()):
            raise ValueError(
                "imitation_anchor requires finite nonnegative demand means"
            )
        self.protected_skus = forecast[0].amax(dim=0) <= max_retailer_demand
        self.protected_routes = (
            self.protected_skus.unsqueeze(-1)
            & parent.eligible_mask
            & parent.supported_mask
        )
        self.protected_sku_count = int(self.protected_skus.sum())
        self.protected_route_count = int(self.protected_routes.sum())
        if self.protected_route_count == 0:
            raise ValueError("imitation_anchor selected no supported eligible routes")
        # Resolve the dynamic-size mask once, outside the minibatch hot path.
        self.route_indices = self.protected_routes.flatten().nonzero().squeeze(-1)
        self.max_retailer_demand = max_retailer_demand
        self.teacher = copy.deepcopy(parent).requires_grad_(False).eval()
        self.quantity_std = parent.quantity_std

    def validate_distributed(self, rows_per_batch: int, world_size: int) -> None:
        """Require equal row counts and masks so DDP averages global route means."""
        if not dist.is_initialized():
            if world_size != 1:
                raise ValueError("An imitation anchor with multiple ranks requires DDP")
            return
        if dist.get_world_size() != world_size:
            raise ValueError("Declared world size differs from the distributed group")
        # Boolean masks inherit the transposed graph layout; NCCL requires a
        # contiguous collective input even when the values are unchanged.
        reference = self.protected_routes.contiguous().clone()
        dist.broadcast(reference, src=0)
        mismatch = torch.tensor(
            int(not torch.equal(reference, self.protected_routes)),
            device=self.protected_routes.device,
        )
        dist.all_reduce(mismatch, op=dist.ReduceOp.MAX)
        if int(mismatch):
            raise ValueError("Protected route masks must match across ranks")
        minimum = torch.tensor(rows_per_batch, device=self.protected_routes.device)
        maximum = minimum.clone()
        dist.all_reduce(minimum, op=dist.ReduceOp.MIN)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
        if int(minimum) != int(maximum):
            raise ValueError(
                "Imitation anchor batches must have equal rows across ranks"
            )

    def describe(self, rows_per_batch: int) -> dict[str, int | float | str]:
        """Describe the mask and normalization without exporting teacher tensors."""
        return {
            "max_retailer_demand": self.max_retailer_demand,
            "protected_sku_count": self.protected_sku_count,
            "protected_route_count": self.protected_route_count,
            "protected_decisions_per_rank_minibatch": rows_per_batch
            * self.protected_route_count,
            "route_scope": "all supported eligible supply tiers",
            "normalization": "mean over protected route decisions across equal-size ranks",
            "direction": "KL(imitation_parent || PPO_student)",
            "teacher_in_deployment": "absent",
        }

    def loss(
        self, raw_features: Tensor, student_logits: Tensor, student_locations: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Evaluate the frozen parent on the same raw observations as the student."""
        with torch.no_grad():
            parent_logits, parent_locations, _ = self.teacher(raw_features)
        return masked_joint_kl(
            student_logits,
            student_locations,
            parent_logits,
            parent_locations,
            self.route_indices,
            self.quantity_std,
        )
