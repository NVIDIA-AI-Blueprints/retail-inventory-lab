# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-SKU PPO math with pre-reset bootstrap and globally pooled RMS."""

import torch
from inventory_lab.distributed import allreduce_sum
from torch import Tensor


def generalised_advantage(
    rewards: Tensor,
    values: Tensor,
    next_values: Tensor,
    resets: Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[Tensor, Tensor]:
    """Bootstrap administrative cutoffs, without crossing reset trajectories.

    Inputs are [time, environment, SKU], except reset flags [time, environment].
    ``next_values`` must use the final pre-reset state at every cutoff.
    """
    if rewards.shape != values.shape or rewards.shape != next_values.shape:
        raise ValueError("Reward and value arrays must share [time, environment, SKU]")
    if resets.shape != rewards.shape[:-1]:
        raise ValueError("Reset flags must have shape [time, environment]")
    advantage = torch.empty_like(rewards)
    carry = torch.zeros_like(rewards[0])
    for index in reversed(range(rewards.shape[0])):
        delta = rewards[index] + gamma * next_values[index] - values[index]
        continuation = (~resets[index]).unsqueeze(-1)
        carry = delta + gamma * gae_lambda * continuation * carry
        advantage[index] = carry
    return advantage, advantage + values


def pooled_advantage_rms(advantages: Tensor) -> Tensor:
    """One RMS over all ranks and SKU transitions, without centering."""
    moments = torch.stack(
        (
            advantages.double().square().sum(),
            advantages.new_tensor(advantages.numel()).double(),
        )
    )
    moments = allreduce_sum(moments)
    return (moments[0] / moments[1]).sqrt().clamp_min(1e-8).to(advantages.dtype)


def ppo_objective(
    log_prob: Tensor,
    old_log_prob: Tensor,
    advantage: Tensor,
    value: Tensor,
    target: Tensor,
    gate_entropy: Tensor,
    *,
    clip_ratio: float,
    value_coef: float,
    gate_entropy_coef: float,
    actor_enabled: bool = True,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Clip the joint eligible-route likelihood ratio once per SKU."""
    log_ratio = log_prob - old_log_prob
    ratio = log_ratio.exp()
    actor_loss = -torch.minimum(
        ratio * advantage,
        ratio.clamp(1.0 - clip_ratio, 1.0 + clip_ratio) * advantage,
    ).mean()
    value_loss = (value - target).square().mean()
    entropy = gate_entropy.mean()
    # The zero term keeps DDP's actor graph complete during critic-only warmup.
    policy_term = actor_loss - gate_entropy_coef * entropy
    if not actor_enabled:
        policy_term = (log_prob.sum() + gate_entropy.sum()) * 0.0
    loss = policy_term + value_coef * value_loss
    return loss, {
        "actor_loss": actor_loss.detach(),
        "value_loss": value_loss.detach(),
        "gate_entropy": entropy.detach(),
        "approx_kl": ((ratio - 1.0) - log_ratio).mean().detach(),
        "clip_fraction": ((ratio - 1.0).abs() > clip_ratio).float().mean().detach(),
    }
