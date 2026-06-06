"""Inference wrapper for TorchRL-native MLP policy checkpoints."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from bundle import (
    POLICY_FAMILY,
    actor_state_from_bundle,
    context_from_bundle,
    is_policy_bundle,
    load_checkpoint,
    model_config_from_bundle,
    unwrap_ddp_state_dict,
    validate_policy_bundle,
)
from model import make_actor_critic
from tensordict import TensorDict
from torch import nn
from torchrl.envs.utils import ExplorationType, set_exploration_type

from inventory_lab.envs.actions import NonNegativityMethod, decode_actions
from inventory_lab.envs.observations import ObservationConfig, build_obs
from inventory_lab.training.normalization import normalize_and_clip_transform_from_state


class NativeMLPPolicyInference:
    """Production-shaped inference adapter for the native TorchRL MLP policy.

    The adapter accepts simulator ``SimState`` objects and returns decoded
    simulator actions. It loads self-contained native MLP policy bundles.
    """

    def __init__(
        self,
        *,
        actor: nn.Module,
        graph: Any,
        obs_config: ObservationConfig,
        action_method: NonNegativityMethod,
        action_scale: float,
        action_round_to_int: bool,
        observation_transform: nn.Module | None,
        stochastic: bool = False,
    ) -> None:
        self.actor = actor
        self.graph = graph
        self.obs_config = obs_config
        self.action_method = action_method
        self.action_scale = float(action_scale)
        self.action_round_to_int = bool(action_round_to_int)
        self.observation_transform = observation_transform
        self.exploration = ExplorationType.RANDOM if stochastic else ExplorationType.MEAN

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path | Mapping[str, Any],
        *,
        device: torch.device | str | None = None,
        stochastic: bool = False,
    ) -> NativeMLPPolicyInference:
        """Load inference from a self-contained native MLP policy bundle."""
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
    ) -> NativeMLPPolicyInference:
        if not is_policy_bundle(bundle):
            raise ValueError(
                "native MLP inference requires a policy bundle. "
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
            obs_config=context.obs_config,
            action_method=context.action_method,
            action_scale=context.action_scale,
            action_round_to_int=context.action_round_to_int,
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
        return out["action"]

    def decoded_action(self, state: Any) -> torch.Tensor:
        """Return simulator-ready actions with the configured decoder applied."""
        return decode_actions(
            self.raw_action(state),
            self.graph,
            method=self.action_method,
            scale=self.action_scale,
            round_to_int=self.action_round_to_int,
        )


__all__ = [
    "POLICY_FAMILY",
    "NativeMLPPolicyInference",
]
