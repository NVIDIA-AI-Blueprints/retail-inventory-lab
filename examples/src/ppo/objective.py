# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TorchRL PPO and GAE with the recipe's per-SKU regularization and RMS."""

import torch
from actor import GatedRoutes, distribution_actor
from inventory_lab.distributed import allreduce_sum
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torch import Tensor, nn
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value.functional import generalized_advantage_estimate

from common.gated_mlp_policy.model import GatedActorCritic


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
    done = resets.unsqueeze(-1).expand_as(rewards)
    return generalized_advantage_estimate(
        gamma=gamma,
        lmbda=gae_lambda,
        state_value=values,
        next_state_value=next_values,
        reward=rewards,
        done=done,
        terminated=torch.zeros_like(done),
        time_dim=0,
    )


def pooled_advantage_rms(advantages: Tensor) -> Tensor:
    """One RMS over all ranks and SKU transitions, without centering."""
    moments = torch.stack(
        (
            advantages.double().square().sum(),
            advantages.new_full((), advantages.numel(), dtype=torch.float64),
        )
    )
    moments = allreduce_sum(moments)
    return (moments[0] / moments[1]).sqrt().clamp_min(1e-8).to(advantages.dtype)


class PPOObjective(nn.Module):
    """Delegate clipping and value loss to TorchRL, retaining recipe choices.

    Inputs come from one ordinary or DDP model forward. Disabling TorchRL's
    functionalization keeps the resulting gradients attached to that forward.
    Entropy covers gates only, matching the imitation-parent recipe.
    """

    def __init__(
        self,
        model: GatedActorCritic,
        *,
        clip_ratio: float,
        value_coef: float,
        gate_entropy_coef: float,
    ) -> None:
        super().__init__()
        self.actor = distribution_actor(model)
        self.loss_module = ClipPPOLoss(
            self.actor,
            TensorDictModule(
                nn.Identity(), in_keys=["value_prediction"], out_keys=["state_value"]
            ),
            clip_epsilon=clip_ratio,
            entropy_bonus=False,
            critic_coeff=1.0,
            loss_critic_type="l2",
            normalize_advantage=False,
            functional=False,
            log_explained_variance=False,
            device=model.bounds.device,
        )
        self.value_coef = value_coef
        self.gate_entropy_coef = gate_entropy_coef

    def forward(
        self,
        gate_logits: Tensor,
        quantity_loc: Tensor,
        route_sample: Tensor,
        old_log_prob: Tensor,
        advantage: Tensor,
        value: Tensor,
        target: Tensor,
        *,
        actor_enabled: bool = True,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        data = TensorDict(
            {
                "gate_logits": gate_logits,
                "quantity_loc": quantity_loc,
                "route_sample": route_sample,
                "log_prob": old_log_prob,
                "advantage": advantage.unsqueeze(-1),
                "value_prediction": value.unsqueeze(-1),
                "value_target": target.unsqueeze(-1),
            },
            batch_size=value.shape,
        )
        losses = self.loss_module(data)
        distribution: GatedRoutes = self.actor.get_dist(data)
        entropy = distribution.gate_entropy().mean()
        actor_loss, value_loss = losses["loss_objective"], losses["loss_critic"]
        policy_term = actor_loss - self.gate_entropy_coef * entropy
        if not actor_enabled:
            # Complete the DDP actor graph during critic-only warmup.
            policy_term = policy_term * 0.0
        loss = policy_term + self.value_coef * value_loss
        with torch.no_grad():
            log_ratio = distribution.log_prob(route_sample) - old_log_prob
            approx_kl = (log_ratio.expm1() - log_ratio).mean()
        return loss, {
            "actor_loss": actor_loss.detach(),
            "value_loss": value_loss.detach(),
            "gate_entropy": entropy.detach(),
            "approx_kl": approx_kl,
            "clip_fraction": losses["clip_fraction"].detach(),
        }
