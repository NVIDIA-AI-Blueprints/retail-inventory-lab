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
    obs_normalizer: dict[str, torch.Tensor] | None = None
    log_std_min: float | None = None
    log_std_max: float | None = None
    actor_std_mode: str = "state_independent"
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
        obs_normalizer: dict[str, torch.Tensor] | None = None,
        log_std_min: float | None = None,
        log_std_max: float | None = None,
        actor_std_mode: str = "state_independent",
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
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            actor_std_mode=actor_std_mode,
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
            obs_normalizer=obs_normalizer,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            actor_std_mode=actor_std_mode,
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
            obs_normalizer=_checkpoint_obs_normalizer(checkpoint, env.device),
            log_std_min=train_config.get("log_std_min"),
            log_std_max=train_config.get("log_std_max"),
            actor_std_mode=str(train_config.get("actor_std_mode", "state_dependent")),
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
        if self.obs_normalizer is not None:
            obs = _normalize_obs(obs, self.obs_normalizer)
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
    log_std_min: float | None,
    log_std_max: float | None,
    actor_std_mode: str,
) -> tuple[ProbabilisticActor, nn.Module]:
    """Build the TorchRL stochastic actor that samples raw shipment actions."""
    if actor_std_mode == "state_independent":
        network = StateIndependentGaussianActor(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_sizes=hidden_sizes,
            activation=activation,
            log_std_min=-20.0 if log_std_min is None else float(log_std_min),
            log_std_max=2.0 if log_std_max is None else float(log_std_max),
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
    if actor_std_mode != "state_dependent":
        raise ValueError(
            "actor_std_mode must be 'state_independent' or 'state_dependent', "
            f"got {actor_std_mode!r}."
        )
    # NormalParamExtractor splits the final layer into loc/scale tensors and
    # keeps scale positive for a valid Gaussian policy.
    network = nn.Sequential(
        *_mlp_layers(
            input_dim=obs_dim,
            hidden_sizes=hidden_sizes,
            output_dim=2 * action_dim,
            activation=activation,
        ),
        _normal_param_extractor(
            log_std_min=log_std_min,
            log_std_max=log_std_max,
        ),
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


def _checkpoint_obs_normalizer(
    checkpoint: dict[str, Any],
    device: torch.device | str,
) -> dict[str, torch.Tensor] | None:
    state = checkpoint.get("obs_normalizer")
    if state is None:
        return None
    return {
        "mean": state["mean"].to(device),
        "var": state["var"].to(device),
        "count": state["count"].to(device),
    }


def _normalize_obs(
    obs: torch.Tensor,
    normalizer: dict[str, torch.Tensor],
) -> torch.Tensor:
    return ((obs - normalizer["mean"]) / (normalizer["var"].sqrt() + 1e-8)).clamp(
        -10.0,
        10.0,
    )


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
    _init_ppo_mlp_weights(network, output_gain=1.0)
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


class StateIndependentGaussianActor(nn.Module):
    """MLP Gaussian actor with main-trainer style global learnable log-std."""

    def __init__(
        self,
        *,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: tuple[int, ...],
        activation: str,
        log_std_min: float,
        log_std_max: float,
    ) -> None:
        super().__init__()
        if log_std_min > log_std_max:
            raise ValueError(
                f"log_std_min must be <= log_std_max, got {log_std_min} > {log_std_max}."
            )
        self.trunk = nn.Sequential(
            *_mlp_layers(
                input_dim=obs_dim,
                hidden_sizes=hidden_sizes,
                output_dim=hidden_sizes[-1],
                activation=activation,
            )[:-1],
        )
        self.loc_head = nn.Linear(hidden_sizes[-1], action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim, dtype=torch.float32))
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        _init_ppo_mlp_weights(self.trunk, output_gain=2**0.5)
        nn.init.orthogonal_(self.loc_head.weight, gain=0.01)
        nn.init.zeros_(self.loc_head.bias)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        loc = self.loc_head(self.trunk(obs))
        scale = self.log_std.clamp(self.log_std_min, self.log_std_max).exp()
        return loc, scale.expand_as(loc)


def _init_ppo_mlp_weights(module: nn.Module, *, output_gain: float) -> None:
    linear_layers = [child for child in module.modules() if isinstance(child, nn.Linear)]
    if not linear_layers:
        return
    for layer in linear_layers[:-1]:
        nn.init.orthogonal_(layer.weight, gain=2**0.5)
        nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(linear_layers[-1].weight, gain=output_gain)
    nn.init.zeros_(linear_layers[-1].bias)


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


def _normal_param_extractor(
    *,
    log_std_min: float | None,
    log_std_max: float | None,
) -> nn.Module:
    if log_std_min is None and log_std_max is None:
        return NormalParamExtractor()
    return ClampedNormalParamExtractor(
        log_std_min=-20.0 if log_std_min is None else float(log_std_min),
        log_std_max=2.0 if log_std_max is None else float(log_std_max),
    )


class ClampedNormalParamExtractor(nn.Module):
    """Split loc/log-std output and clamp std to configured PPO bounds."""

    def __init__(self, *, log_std_min: float, log_std_max: float) -> None:
        super().__init__()
        if log_std_min > log_std_max:
            raise ValueError(
                f"log_std_min must be <= log_std_max, got {log_std_min} > {log_std_max}."
            )
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def forward(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        loc, log_std = tensor.chunk(2, dim=-1)
        scale = log_std.clamp(self.log_std_min, self.log_std_max).exp()
        return loc, scale
