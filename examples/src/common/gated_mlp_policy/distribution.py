# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bernoulli orders and bounded logistic-normal positive quantities."""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.distributions import Bernoulli, Normal
from torch.nn import functional as F


def effective_gate_logits(
    logits: Tensor, supported: Tensor, exploration_floor: float
) -> Tensor:
    """Keep a small exploration probability on routes absent from the teacher."""
    if exploration_floor == 0:
        return logits
    probability = exploration_floor + (1.0 - 2.0 * exploration_floor) * logits.sigmoid()
    return torch.where(supported, logits, torch.logit(probability))


def route_log_prob_and_entropy(
    *,
    gate_logits: Tensor,
    quantity_loc: Tensor,
    gates: Tensor,
    latents: Tensor,
    bounds: Tensor,
    eligible: Tensor,
    supported: Tensor,
    quantity_std: float,
    exploration_floor: float,
) -> tuple[Tensor, Tensor]:
    """Return one joint log density and summed gate entropy per SKU.

    Closed gates contribute only Bernoulli mass. The quantity Jacobian is
    evaluated stably from the retained pre-sigmoid latent, never by inverting
    a rounded or feasibility-constrained shipment.
    """
    gate_distribution = Bernoulli(
        logits=effective_gate_logits(gate_logits, supported, exploration_floor),
        validate_args=False,
    )
    quantity_distribution = Normal(
        quantity_loc, quantity_loc.new_full((), quantity_std), validate_args=False
    )
    log_jacobian = bounds.log() + F.logsigmoid(latents) + F.logsigmoid(-latents)
    positive_log_prob = quantity_distribution.log_prob(latents) - log_jacobian
    joint = gate_distribution.log_prob(gates) + gates * positive_log_prob
    return (
        joint.masked_fill(~eligible, 0.0).sum(dim=-1),
        gate_distribution.entropy().masked_fill(~eligible, 0.0).sum(dim=-1),
    )


def sample_routes(
    gate_logits: Tensor,
    quantity_loc: Tensor,
    *,
    eligible: Tensor,
    supported: Tensor,
    quantity_std: float,
    exploration_floor: float,
    deterministic: bool,
) -> tuple[Tensor, Tensor]:
    effective_logits = effective_gate_logits(gate_logits, supported, exploration_floor)
    if deterministic:
        gates = (effective_logits >= 0).to(quantity_loc.dtype)
        latents = quantity_loc
    else:
        gates = torch.bernoulli(effective_logits.sigmoid()).detach()
        latents = (
            quantity_loc + quantity_std * torch.randn_like(quantity_loc)
        ).detach()
    return gates * eligible, latents


def validate_distribution_settings(
    quantity_std: float, exploration_floor: float
) -> None:
    if not math.isfinite(quantity_std) or quantity_std <= 0:
        raise ValueError("quantity_std must be finite and positive")
    if not math.isfinite(exploration_floor) or not 0 <= exploration_floor < 0.5:
        raise ValueError("exploration_floor must be finite and in [0, .5)")
