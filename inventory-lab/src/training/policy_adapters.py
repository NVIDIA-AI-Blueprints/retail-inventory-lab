"""Policy adapters used by training and evaluation examples."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from tensordict import TensorDict
from torch import nn
from torchrl.envs.utils import ExplorationType, set_exploration_type

from inventory_lab.envs.actions import NonNegativityMethod, decode_actions
from inventory_lab.envs.observations import ObservationConfig, build_obs
from inventory_lab.sim.policy_inputs import PolicyInputProvider


@dataclass(frozen=True)
class TorchRLSimulatorPolicy:
    """Adapt a TorchRL actor to the simulator policy call interface."""

    actor: nn.Module
    graph: Any
    obs_config: ObservationConfig
    action_method: NonNegativityMethod
    action_scale: float = 1.0
    action_round_to_int: bool = False
    observation_transform: nn.Module | None = None
    policy_input_provider: PolicyInputProvider | None = None
    exploration: ExplorationType = ExplorationType.MEAN

    def __call__(self, state: Any) -> torch.Tensor:
        obs = build_obs(state, self.graph, self.obs_config)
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
            method=self.action_method,
            scale=self.action_scale,
            round_to_int=self.action_round_to_int,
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
        obs_config=env.obs_config,
        action_method=env.action_method,
        action_scale=env.action_scale,
        action_round_to_int=env.action_round_to_int,
        observation_transform=observation_transform,
        policy_input_provider=(
            policy_input_provider
            if policy_input_provider is not None
            else getattr(env, "policy_input_provider", None)
        ),
        exploration=ExplorationType.RANDOM if stochastic else ExplorationType.MEAN,
    )


__all__ = ["TorchRLSimulatorPolicy", "make_torchrl_simulator_policy"]
