# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TorchRL-native MLP actor-critic model factory.

The model mirrors the known-good shared actor-critic MLP layout:
one shared backbone owns the action-mean head, value head, and global learned
log-std vector. TorchRL actor/value operators are views over that same module.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch
from tensordict.nn import TensorDictModule
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torchrl.modules import (
    ActorValueOperator,
    IndependentNormal,
    ProbabilisticActor,
    ValueOperator,
)

from inventory_lab.distributed import get_dist_info
from inventory_lab.training.networks import resolve_hidden_sizes


def make_actor_critic(
    *,
    obs_dim: int,
    action_dim: int,
    hidden_sizes: Sequence[int],
    activation: str = "tanh",
    device: torch.device | str = "cpu",
    log_std_min: float | None = None,
    log_std_max: float | None = None,
) -> ActorValueOperator:
    """Build a shared MLP actor-critic using TorchRL module views."""
    device = torch.device(device)
    shared = SharedActorCriticNetwork(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_sizes=resolve_hidden_sizes(hidden_sizes),
        activation=activation,
        log_std_min=_log_std_min(log_std_min),
        log_std_max=_log_std_max(log_std_max),
    ).to(device)
    return _make_actor_critic_from_shared(shared, device=device)


def _make_actor_critic_from_shared(
    shared_network: nn.Module,
    *,
    device: torch.device | str | None = None,
) -> ActorValueOperator:
    """Build TorchRL actor/value views over one shared raw module."""
    actor_network = SharedGaussianActor(shared_network)
    value_network = SharedValueNetwork(shared_network)
    policy = ProbabilisticActor(
        module=TensorDictModule(
            actor_network,
            in_keys=["observation"],
            out_keys=["loc", "scale"],
        ),
        in_keys=["loc", "scale"],
        out_keys=["action"],
        distribution_class=IndependentNormal,
        return_log_prob=True,
    )
    value = ValueOperator(
        module=value_network,
        in_keys=["observation"],
        out_keys=["state_value"],
    )
    actor_critic = ActorValueOperator(
        common_operator=TensorDictModule(
            nn.Identity(),
            in_keys=["observation"],
            out_keys=["observation"],
        ),
        policy_operator=policy,
        value_operator=value,
    )
    if device is not None:
        actor_critic = actor_critic.to(torch.device(device))
    return cast(ActorValueOperator, actor_critic)


def wrap_ddp(
    actor_critic: ActorValueOperator,
    *,
    device: torch.device | str | None = None,
) -> ActorValueOperator:
    """Wrap the single shared actor-critic module with DDP."""
    dist_info = get_dist_info()
    shared_network = _shared_module(actor_critic)
    return _make_actor_critic_from_shared(
        DDP(
            shared_network,
            device_ids=[dist_info.local_rank],
            output_device=dist_info.local_rank,
        ),
        device=device,
    )


def _shared_module(actor_critic: ActorValueOperator) -> nn.Module:
    """Return the raw shared module from a native MLP ActorValueOperator."""
    policy_operator = actor_critic.get_policy_head()
    actor_module = policy_operator.module[0].module  # pyright: ignore[reportIndexIssue]
    if not isinstance(actor_module, SharedGaussianActor):
        raise TypeError(
            "expected native MLP policy head to wrap SharedGaussianActor, "
            f"got {type(actor_module).__name__}."
        )
    return actor_module.shared


class SharedActorCriticNetwork(nn.Module):
    """Shared-backbone Gaussian actor and value network matching old PPO."""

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
        if obs_dim <= 0:
            raise ValueError(f"obs_dim must be positive, got {obs_dim}.")
        if action_dim <= 0:
            raise ValueError(f"action_dim must be positive, got {action_dim}.")
        if not hidden_sizes or any(size <= 0 for size in hidden_sizes):
            raise ValueError(f"hidden_sizes must be positive, got {hidden_sizes}.")
        if log_std_min > log_std_max:
            raise ValueError(
                f"log_std_min must be <= log_std_max, got {log_std_min} > {log_std_max}."
            )

        self.backbone = nn.Sequential(
            *_mlp_layers(
                input_dim=obs_dim,
                hidden_sizes=hidden_sizes,
                output_dim=hidden_sizes[-1],
                activation=activation,
            )[:-1],
        )
        self.loc_head = nn.Linear(hidden_sizes[-1], action_dim)
        self.value_head = nn.Linear(hidden_sizes[-1], 1)
        self.log_std = nn.Parameter(torch.zeros(action_dim, dtype=torch.float32))
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        _init_ppo_weights(self.backbone, output_gain=2**0.5)
        nn.init.orthogonal_(self.loc_head.weight, gain=0.01)
        nn.init.zeros_(self.loc_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.backbone(observation)
        loc = self.loc_head(features)
        scale = self.log_std.clamp(self.log_std_min, self.log_std_max).exp()
        value = self.value_head(features)
        return loc, scale.expand_as(loc), value


class SharedGaussianActor(nn.Module):
    """Actor view over a shared actor-critic network."""

    def __init__(self, shared: nn.Module) -> None:
        super().__init__()
        self.shared = shared

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        loc, scale, _value = self.shared(observation)
        return loc, scale


class SharedValueNetwork(nn.Module):
    """Value view over a shared actor-critic network."""

    def __init__(self, shared: nn.Module) -> None:
        super().__init__()
        self.shared = shared

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        _loc, _scale, value = self.shared(observation)
        return value


def _mlp_layers(
    *,
    input_dim: int,
    hidden_sizes: tuple[int, ...],
    output_dim: int,
    activation: str,
) -> list[nn.Module]:
    layers: list[nn.Module] = []
    last_dim = input_dim
    for hidden_size in hidden_sizes:
        layers.append(nn.Linear(last_dim, hidden_size))
        layers.append(_activation(activation))
        last_dim = hidden_size
    layers.append(nn.Linear(last_dim, output_dim))
    return layers


def _init_ppo_weights(module: nn.Module, *, output_gain: float) -> None:
    """Initialize linear layers with PPO-style orthogonal initialization."""
    linear_layers = [layer for layer in module.modules() if isinstance(layer, nn.Linear)]
    if not linear_layers:
        return
    for layer in linear_layers[:-1]:
        nn.init.orthogonal_(layer.weight, gain=2**0.5)  # pyright: ignore[reportArgumentType]
        nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(linear_layers[-1].weight, gain=output_gain)  # pyright: ignore[reportArgumentType]
    nn.init.zeros_(linear_layers[-1].bias)


def _log_std_min(log_std_min: float | None) -> float:
    return -20.0 if log_std_min is None else float(log_std_min)


def _log_std_max(log_std_max: float | None) -> float:
    return 2.0 if log_std_max is None else float(log_std_max)


def _activation(name: str) -> nn.Module:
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


__all__ = [
    "SharedActorCriticNetwork",
    "SharedGaussianActor",
    "SharedValueNetwork",
    "make_actor_critic",
    "wrap_ddp",
]
