"""TorchRL MLP actor-critic policy used by the TorchRL examples."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torch import nn
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import IndependentNormal, NormalParamExtractor, ProbabilisticActor
from torchrl.modules.tensordict_module import ValueOperator

from inventory_lab.envs.actions import NonNegativityMethod, decode_actions
from inventory_lab.envs.observations import ObservationConfig, build_obs


@dataclass(frozen=True)
class TorchMLPPolicy:
    """Actor-critic MLP policy that can also act as a simulator policy."""

    actor: ProbabilisticActor
    value: ValueOperator | None
    actor_network: nn.Module
    value_network: nn.Module | None
    obs_dim: int
    action_dim: int
    hidden_sizes: tuple[int, ...]
    activation: str
    graph: Any | None = None
    obs_config: ObservationConfig | None = None
    action_method: NonNegativityMethod | None = None
    action_scale: float = 1.0
    action_round_to_int: bool = False
    exploration: ExplorationType = ExplorationType.MEAN

    @classmethod
    def build(
        cls,
        *,
        obs_dim: int,
        action_dim: int,
        device: torch.device,
        hidden_dim: int | None = None,
        hidden_sizes: Sequence[int] | None = None,
        activation: str = "tanh",
        graph: Any | None = None,
        obs_config: ObservationConfig | None = None,
        action_method: NonNegativityMethod | None = None,
        action_scale: float = 1.0,
        action_round_to_int: bool = False,
        stochastic: bool = False,
    ) -> TorchMLPPolicy:
        """Build matching actor and critic networks."""
        resolved_hidden_sizes = _resolve_hidden_sizes(
            hidden_dim=hidden_dim,
            hidden_sizes=hidden_sizes,
        )
        actor, actor_network = _build_actor(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_sizes=resolved_hidden_sizes,
            activation=activation,
            device=device,
        )
        value, value_network = _build_value(
            obs_dim=obs_dim,
            hidden_sizes=resolved_hidden_sizes,
            activation=activation,
            device=device,
        )
        return cls(
            actor=actor,
            value=value,
            actor_network=actor_network,
            value_network=value_network,
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_sizes=resolved_hidden_sizes,
            activation=activation,
            graph=graph,
            obs_config=obs_config,
            action_method=action_method,
            action_scale=action_scale,
            action_round_to_int=action_round_to_int,
            exploration=ExplorationType.RANDOM if stochastic else ExplorationType.MEAN,
        )

    @classmethod
    def load(
        cls,
        checkpoint: str | Path | dict[str, Any],
        *,
        env: Any,
        stochastic: bool,
    ) -> TorchMLPPolicy:
        """Load a checkpoint and attach env metadata for simulator evaluation."""
        if not isinstance(checkpoint, dict):
            checkpoint = torch.load(
                checkpoint,
                map_location=torch.device(env.device),
                weights_only=False,
            )

        if (
            checkpoint.get("num_actions") is not None
            and int(checkpoint["num_actions"]) != env.num_actions
        ):
            raise ValueError(
                "Checkpoint action count does not match this experiment "
                f"({checkpoint['num_actions']} != {env.num_actions})."
            )
        if (
            checkpoint.get("observation_dim") is not None
            and int(checkpoint["observation_dim"]) != env.observation_dim
        ):
            raise ValueError(
                "Checkpoint observation dim does not match this experiment "
                f"({checkpoint['observation_dim']} != {env.observation_dim})."
            )

        train_config = checkpoint.get("train_config", {})
        hidden_sizes = train_config.get("hidden_sizes")
        if hidden_sizes is None:
            hidden_dim = int(train_config.get("hidden_dim", 64))
            hidden_sizes = (hidden_dim, hidden_dim)
        policy = cls.build(
            obs_dim=env.observation_dim,
            action_dim=env.num_actions,
            device=torch.device(env.device),
            hidden_sizes=tuple(int(size) for size in hidden_sizes),
            activation=str(train_config.get("activation", "tanh")),
            graph=env.graph,
            obs_config=env.obs_config,
            action_method=env.action_method,
            action_scale=env.action_scale,
            action_round_to_int=env.action_round_to_int,
            stochastic=stochastic,
        )
        policy.actor.load_state_dict(checkpoint["actor_state_dict"])
        if policy.value is not None and "value_state_dict" in checkpoint:
            policy.value.load_state_dict(checkpoint["value_state_dict"])
        policy.actor.eval()
        if policy.value is not None:
            policy.value.eval()
        return policy

    def as_torchrl_modules(
        self,
        *,
        actor_network: nn.Module | None = None,
        value_network: nn.Module | None = None,
    ) -> tuple[ProbabilisticActor, ValueOperator]:
        """Wrap optional replacement modules with the same TorchRL interfaces."""
        actor_module = TensorDictModule(
            actor_network or self.actor_network,
            in_keys=["observation"],
            out_keys=["loc", "scale"],
        )
        actor = ProbabilisticActor(
            module=actor_module,
            in_keys=["loc", "scale"],
            out_keys=["action"],
            distribution_class=IndependentNormal,
            return_log_prob=True,
        ).to(next(actor_module.parameters()).device)

        critic_network = value_network or self.value_network
        if critic_network is None:
            raise RuntimeError("TorchMLPPolicy requires a value network.")
        value = ValueOperator(
            module=critic_network,
            in_keys=["observation"],
            out_keys=["state_value"],
        ).to(next(critic_network.parameters()).device)
        return actor, value

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        """Return actor and critic parameters for a shared optimizer."""
        params = list(self.actor.parameters())
        if self.value is not None:
            params.extend(self.value.parameters())
        return params

    def __call__(self, state: Any) -> torch.Tensor:
        """Build the env observation, run the TorchRL actor, and decode actions."""
        if self.graph is None or self.obs_config is None or self.action_method is None:
            raise RuntimeError(
                "TorchMLPPolicy needs graph, observation config, and action decoder "
                "metadata before it can be used as a simulator rollout policy."
            )
        obs = build_obs(state, self.graph, self.obs_config)
        tensordict = TensorDict(
            {"observation": obs},
            batch_size=[obs.shape[0]],
            device=obs.device,
        )
        with torch.no_grad(), set_exploration_type(self.exploration):
            out = self.actor(tensordict)
        return decode_actions(
            out["action"],
            self.graph,
            method=self.action_method,
            scale=self.action_scale,
            round_to_int=self.action_round_to_int,
        )


def _build_actor(
    *,
    obs_dim: int,
    action_dim: int,
    hidden_sizes: tuple[int, ...],
    activation: str,
    device: torch.device,
) -> tuple[ProbabilisticActor, nn.Module]:
    """Build the TorchRL stochastic actor that samples raw shipment actions."""
    # NormalParamExtractor splits the final layer into loc/scale tensors and
    # keeps scale positive for a valid Gaussian policy.
    network = nn.Sequential(
        *_mlp_layers(
            input_dim=obs_dim,
            hidden_sizes=hidden_sizes,
            output_dim=2 * action_dim,
            activation=activation,
        ),
        NormalParamExtractor(),
    ).to(device)
    module = TensorDictModule(
        network,
        in_keys=["observation"],
        out_keys=["loc", "scale"],
    )
    actor = ProbabilisticActor(
        module=module,
        in_keys=["loc", "scale"],
        out_keys=["action"],
        distribution_class=IndependentNormal,
        return_log_prob=True,
    ).to(device)
    return actor, network


def _build_value(
    *,
    obs_dim: int,
    hidden_sizes: tuple[int, ...],
    activation: str,
    device: torch.device,
) -> tuple[ValueOperator, nn.Module]:
    """Build the TorchRL critic that predicts expected future return."""
    network = nn.Sequential(
        *_mlp_layers(
            input_dim=obs_dim,
            hidden_sizes=hidden_sizes,
            output_dim=1,
            activation=activation,
        ),
    ).to(device)
    value = ValueOperator(
        module=network,
        in_keys=["observation"],
        out_keys=["state_value"],
    ).to(device)
    return value, network


def _resolve_hidden_sizes(
    *,
    hidden_dim: int | None,
    hidden_sizes: Sequence[int] | None,
) -> tuple[int, ...]:
    """Normalize the hidden-layer config accepted by this example."""
    if hidden_dim is not None:
        return (hidden_dim, hidden_dim)
    if hidden_sizes is None:
        raise ValueError("Provide hidden_sizes or hidden_dim.")
    resolved = tuple(int(size) for size in hidden_sizes)
    if not resolved or any(size <= 0 for size in resolved):
        raise ValueError(f"hidden_sizes must be positive, got {resolved}.")
    return resolved


def _mlp_layers(
    *,
    input_dim: int,
    hidden_sizes: tuple[int, ...],
    output_dim: int,
    activation: str,
) -> list[nn.Module]:
    """Build simple feed-forward layers from config architecture values."""
    layers: list[nn.Module] = []
    last_dim = input_dim
    for hidden_size in hidden_sizes:
        layers.append(nn.Linear(last_dim, hidden_size))
        layers.append(_activation(activation))
        last_dim = hidden_size
    layers.append(nn.Linear(last_dim, output_dim))
    return layers


def _activation(name: str) -> nn.Module:
    """Return the activation module named by the training config."""
    match name:
        case "relu":
            return nn.ReLU()
        case "tanh":
            return nn.Tanh()
        case "elu":
            return nn.ELU()
        case "leaky_relu":
            return nn.LeakyReLU()
        case _:
            raise ValueError(f"Unsupported activation: {name}")
