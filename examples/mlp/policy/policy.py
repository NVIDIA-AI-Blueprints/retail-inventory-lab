# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Policy wrapper for TorchRL-native MLP policy bundles."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from tensordict import TensorDict
from torch import nn
from torchrl.envs.utils import ExplorationType, set_exploration_type

from inventory_lab.config.policy import ActionConfig, ObservationConstructionConfig
from inventory_lab.envs.actions import decode_actions
from inventory_lab.envs.observations import build_obs
from inventory_lab.training.normalization import normalize_and_clip_transform_from_state

from .bundle import (
    POLICY_FAMILY,
    actor_state_from_bundle,
    context_from_bundle,
    is_policy_bundle,
    load_checkpoint,
    model_config_from_bundle,
    unwrap_ddp_state_dict,
    validate_policy_bundle,
)
from .model import make_actor_critic


class NativeMLPPolicy:
    """Production-shaped adapter for the native TorchRL MLP policy.

    The adapter accepts simulator ``SimState`` objects and returns decoded
    simulator actions. It loads self-contained native MLP policy bundles.
    """

    def __init__(
        self,
        *,
        actor: nn.Module,
        graph: Any,
        observation_config: ObservationConstructionConfig,
        action_config: ActionConfig,
        observation_transform: nn.Module | None,
        stochastic: bool = False,
    ) -> None:
        self.actor = actor
        self.graph = graph
        self.observation_config = observation_config
        self.action_config = action_config
        self.observation_transform = observation_transform
        self.exploration = ExplorationType.RANDOM if stochastic else ExplorationType.MEAN

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path | Mapping[str, Any],
        *,
        device: torch.device | str | None = None,
        stochastic: bool = False,
    ) -> NativeMLPPolicy:
        """Load a policy from a self-contained native MLP policy bundle."""
        return cls._from_policy_bundle(
            load_checkpoint(checkpoint),
            device=torch.device("cpu" if device is None else device),
            stochastic=stochastic,
        )

    @classmethod
    def _from_policy_bundle(
        cls,
        bundle: Mapping[str, Any],
        *,
        device: torch.device,
        stochastic: bool,
    ) -> NativeMLPPolicy:
        if not is_policy_bundle(bundle):
            raise ValueError(
                "native MLP policy loading requires a policy bundle. "
                "Export Trainer checkpoints with bundle.save_policy_bundle first."
            )
        validate_policy_bundle(bundle)
        context = context_from_bundle(bundle, device=device)
        model_config = model_config_from_bundle(bundle)
        actor_critic = make_actor_critic(
            obs_dim=int(model_config["obs_dim"]),
            action_dim=int(model_config["action_dim"]),
            hidden_sizes=tuple(int(size) for size in model_config["hidden_sizes"]),
            activation=str(model_config["activation"]),
            device=device,
            log_std_min=model_config.get("log_std_min"),
            log_std_max=model_config.get("log_std_max"),
        )
        actor = actor_critic.get_policy_operator()
        actor.load_state_dict(
            unwrap_ddp_state_dict(actor_state_from_bundle(bundle)),
            strict=True,
        )
        actor.eval()
        return cls(
            actor=actor,
            graph=context.graph,
            observation_config=context.observation_config,
            action_config=context.action_config,
            observation_transform=normalize_and_clip_transform_from_state(
                bundle.get("observation_transform"),
                in_key="observation",
                feature_ndim=1,
                device=device,
            ),
            stochastic=stochastic,
        )

    def __call__(self, state: Any) -> torch.Tensor:
        """Return decoded simulator actions for the current simulator state."""
        return self.decoded_action(state)

    def raw_action(self, state: Any) -> torch.Tensor:
        """Return raw actor outputs before non-negativity/scale/round decoding."""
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
        return out["action"]

    def decoded_action(self, state: Any) -> torch.Tensor:
        """Return simulator-ready actions with the configured decoder applied."""
        return decode_actions(
            self.raw_action(state),
            self.graph,
            self.action_config,
        )


__all__ = [
    "POLICY_FAMILY",
    "NativeMLPPolicy",
]
