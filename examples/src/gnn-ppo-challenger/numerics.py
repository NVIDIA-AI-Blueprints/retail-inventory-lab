# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synchronized PPO primitives and the unchanged effective action distribution."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
from graph import GraphActor
from inventory_lab.config.scenario import ScenarioComponents
from inventory_lab.distributed import allreduce_mean
from reference.artifacts import load_bundle
from reference.features import Projection
from reference.model import Critic, Distribution
from torch import nn


class ActorCritic(nn.Module):
    """One replicated actor, spread, immutable reference, and separate critic."""

    def __init__(self, distribution: Distribution, critic: Critic) -> None:
        """Bind numerical components without modifying the reference distribution."""
        super().__init__()
        self.distribution = distribution
        self.critic = critic

    def forward(
        self, features: torch.Tensor, sku: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Return effective post-wrapper parameters and values for arbitrary SKUs."""
        return (*self.distribution.parameters_at(features, sku), self.critic(features))


def initialize(
    teacher: Path, components: ScenarioComponents, backend: str
) -> tuple[Projection, Distribution, ActorCritic]:
    """Preserve uploaded teacher/reference tensors; initialize only one seed-42 GNN."""
    projection, frozen, _ = load_bundle(teacher, components)
    frozen.requires_grad_(False)
    torch.manual_seed(42)
    student = copy.deepcopy(frozen)
    student.actor = GraphActor(projection, backend).to(components.graph.device)
    student.rho.requires_grad_(True)
    torch.manual_seed(42_001)
    critic = Critic(frozen.actor)
    return projection, frozen, ActorCritic(student, critic)


def optimizer(model: ActorCritic, actor_lr: float = 3e-5) -> torch.optim.Adam:
    """Use fixed group rates and a single replicated clipping/Adam step."""
    return torch.optim.Adam(
        [
            {"params": model.distribution.actor.parameters(), "lr": actor_lr},
            {"params": [model.distribution.rho], "lr": actor_lr / 10},
            {"params": model.critic.parameters(), "lr": 3e-4},
        ],
        weight_decay=0,
        capturable=next(model.parameters()).is_cuda,
    )


def joint_kl(
    old: tuple[torch.Tensor, ...], new: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    """Teacher/old-to-student analytical joint KL, one value per SKU example."""
    oldp, oldq, oldmu, oldsd = old[:4]
    lp, lq, mu, sd = new[:4]
    normal = (
        (sd / oldsd).log()
        + (oldsd.square() + (oldmu - mu).square()) / (2 * sd.square())
        - 0.5
    )
    return (
        oldp.exp() * (oldp - lp) + oldq.exp() * (oldq - lq) + oldp.exp() * normal
    ).sum(-1)


def ppo_loss(
    output: tuple[torch.Tensor, ...],
    batch: dict[str, torch.Tensor],
    scale: torch.Tensor,
    warmup: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return local mean loss and diagnostics; caller reduces equally sized shards.

    Diagnostics are policy loss, critic MSE, route-mean entropy, analytical joint
    KL, and clip fraction. The caller must synchronize KL before backward and clip
    the DDP-averaged full gradient exactly once before Adam.
    """
    lp, lq, mu, sd, value = output
    value_loss = (value - batch["returns"]).square().mean()
    if warmup:
        zero = value_loss.detach() * 0
        return 0.5 * value_loss, torch.stack(
            (zero, value_loss.detach(), zero, zero, zero)
        )
    ell = Distribution.likelihood(
        batch["gate"], batch["u"], lp, lq, mu, sd, scale[:, None]
    )
    ratio = (ell - batch["ell"]).exp()
    advantages = batch["advantage"]
    actor_loss = -torch.minimum(
        ratio * advantages, ratio.clamp(0.9, 1.1) * advantages
    ).mean()
    entropy = -(lp.exp() * lp + lq.exp() * lq).mean()
    with torch.no_grad():
        kl = joint_kl(
            tuple(batch[k] for k in ("logp", "logoff", "mu", "sigma")), output
        ).mean()
        clipping = ((ratio - 1).abs() > 0.1).float().mean()
    return actor_loss + 0.5 * value_loss - 0.001 * entropy, torch.stack(
        (actor_loss.detach(), value_loss.detach(), entropy.detach(), kl, clipping)
    )


def global_statistics(local: torch.Tensor) -> torch.Tensor:
    """Reduce equal-size local means to global sample-weighted statistics."""
    return allreduce_mean(local)
