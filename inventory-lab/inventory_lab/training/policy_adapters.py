# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Policy adapters used by training and evaluation examples."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from tensordict import TensorDict
from torch import nn
from torchrl.envs.utils import ExplorationType, set_exploration_type

from inventory_lab.config.policy import ActionConfig, ObservationConstructionConfig
from inventory_lab.envs.actions import decode_actions
from inventory_lab.envs.observations import build_obs
from inventory_lab.sim.policy_inputs import PolicyInputProvider


@dataclass(frozen=True)
class TorchRLSimulatorPolicy:
    """Adapt a TorchRL actor to the simulator policy call interface."""

    actor: nn.Module
    graph: Any
    observation_config: ObservationConstructionConfig
    action_config: ActionConfig
    observation_transform: nn.Module | None = None
    policy_input_provider: PolicyInputProvider | None = None
    exploration: ExplorationType = ExplorationType.MEAN

    def __call__(self, state: Any) -> torch.Tensor:
        obs = build_obs(state, self.graph, self.observation_config)
        tensordict = TensorDict(
            {"observation": obs},
            batch_size=[obs.shape[0]],
            device=obs.device,
        )
        if self.observation_transform is not None:
            tensordict = self.observation_transform(tensordict)
        with torch.no_grad(), set_exploration_type(self.exploration):
            out = self.actor(tensordict)
        return decode_actions(
            out["action"],
            self.graph,
            self.action_config,
        )


def make_torchrl_simulator_policy(
    *,
    actor: nn.Module,
    env: Any,
    observation_transform: nn.Module | None = None,
    policy_input_provider: PolicyInputProvider | None = None,
    stochastic: bool = False,
) -> TorchRLSimulatorPolicy:
    """Create a simulator-callable policy from a TorchRL actor and vec env."""
    return TorchRLSimulatorPolicy(
        actor=actor,
        graph=env.graph,
        observation_config=env.observation_config,
        action_config=env.action_config,
        observation_transform=observation_transform,
        policy_input_provider=(
            policy_input_provider if policy_input_provider is not None else getattr(env, "policy_input_provider", None)
        ),
        exploration=ExplorationType.RANDOM if stochastic else ExplorationType.MEAN,
    )


__all__ = ["TorchRLSimulatorPolicy", "make_torchrl_simulator_policy"]
