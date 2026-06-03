"""TorchRL MLP actor-critic policy with per-action visibility constraints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torch import Tensor, nn
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import IndependentNormal, NormalParamExtractor, ProbabilisticActor
from torchrl.modules.tensordict_module import ValueOperator

from inventory_lab.envs.actions import NonNegativityMethod, decode_actions
from inventory_lab.envs.observations import ObservationConfig, build_obs
from inventory_lab.graph.types import CompiledGraph

VisibilityMode = Literal["local", "local-plus-global-summary"]


@dataclass(frozen=True)
class VisibilityConstrainedMLPPolicy:
    """Actor-critic MLP policy that can also act as a simulator policy."""

    actor: ProbabilisticActor
    value: ValueOperator | None
    actor_network: nn.Module
    value_network: nn.Module | None
    graph: CompiledGraph
    obs_config: ObservationConfig
    visibility: VisibilityMode
    hidden_dim: int
    sku_dim: int
    action_method: NonNegativityMethod | None = None
    action_scale: float = 1.0
    action_round_to_int: bool = False
    exploration: ExplorationType = ExplorationType.MEAN

    @classmethod
    def build(
        cls,
        *,
        graph: CompiledGraph,
        obs_config: ObservationConfig,
        visibility: VisibilityMode,
        hidden_dim: int,
        sku_dim: int,
        device: torch.device,
        action_method: NonNegativityMethod | None = None,
        action_scale: float = 1.0,
        action_round_to_int: bool = False,
        stochastic: bool = False,
    ) -> VisibilityConstrainedMLPPolicy:
        """Build matching actor and critic networks."""
        actor, actor_network = _build_actor(
            graph=graph,
            visibility=visibility,
            hidden_dim=hidden_dim,
            sku_dim=sku_dim,
            device=device,
        )
        value, value_network = _build_value(
            graph=graph,
            visibility=visibility,
            hidden_dim=hidden_dim,
            sku_dim=sku_dim,
            device=device,
        )
        return cls(
            actor=actor,
            value=value,
            actor_network=actor_network,
            value_network=value_network,
            graph=graph,
            obs_config=obs_config,
            visibility=visibility,
            hidden_dim=hidden_dim,
            sku_dim=sku_dim,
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
        stochastic: bool = False,
    ) -> VisibilityConstrainedMLPPolicy:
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

        train_config = checkpoint.get("train_config", {})
        policy = cls.build(
            graph=env.graph,
            obs_config=env.obs_config,
            visibility=train_config.get("visibility", "local"),
            hidden_dim=int(train_config.get("hidden_dim", 64)),
            sku_dim=int(train_config.get("sku_dim", 16)),
            device=torch.device(env.device),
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
            raise RuntimeError("VisibilityConstrainedMLPPolicy requires a value network.")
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

    def __call__(self, state: Any) -> Tensor:
        """Build the env observation, run the TorchRL actor, and decode actions."""
        if self.action_method is None:
            raise RuntimeError(
                "VisibilityConstrainedMLPPolicy needs action decoder metadata "
                "before it can be used as a simulator rollout policy."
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
    graph: CompiledGraph,
    visibility: VisibilityMode,
    hidden_dim: int,
    sku_dim: int,
    device: torch.device,
) -> tuple[ProbabilisticActor, nn.Module]:
    """Build the TorchRL stochastic actor that samples raw shipment actions."""
    # This follows the plain MLP example. The only difference is that the
    # network first filters the full observation into per-action visible fields.
    network = _VisibilityActorNetwork(
        graph=graph,
        visibility=visibility,
        hidden_dim=hidden_dim,
        sku_dim=sku_dim,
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
    graph: CompiledGraph,
    visibility: VisibilityMode,
    hidden_dim: int,
    sku_dim: int,
    device: torch.device,
) -> tuple[ValueOperator, nn.Module]:
    """Build the TorchRL critic that predicts expected future return."""
    network = _VisibilityValueNetwork(
        graph=graph,
        visibility=visibility,
        hidden_dim=hidden_dim,
        sku_dim=sku_dim,
    ).to(device)
    value = ValueOperator(
        module=network,
        in_keys=["observation"],
        out_keys=["state_value"],
    ).to(device)
    return value, network


class _VisibilityFeatureMixin(nn.Module):
    """Turns full env observations into per-action visible features."""

    def __init__(
        self,
        *,
        graph: CompiledGraph,
        visibility: VisibilityMode,
        sku_dim: int,
    ) -> None:
        super().__init__()
        self.visibility = visibility
        self.num_nodes = graph.num_nodes
        self.num_skus = graph.num_skus
        self.num_retailers = int(graph.retailer_mask.sum().item())
        self.num_actions = graph.num_actions

        self.register_buffer("retailer_indices", graph.retailer_indices)
        self.register_buffer("action_sku", graph.action_sku)
        self.register_buffer("action_src", graph.edge_src[graph.action_edge])
        self.register_buffer("action_dst", graph.edge_dst[graph.action_edge])
        self.register_buffer(
            "node_type_onehot",
            torch.nn.functional.one_hot(graph.node_types, num_classes=4).float(),
        )

        local_dim = 6 + 1 + 4 + 4 + sku_dim
        summary_dim = 3 if visibility == "local-plus-global-summary" else 0
        self.feature_dim = local_dim + summary_dim
        self.sku_embedding = nn.Embedding(self.num_skus, sku_dim)

    def _visible_action_features(self, obs: Tensor) -> Tensor:
        # Parse the full env observation, then select only the source/dest
        # fields each edge action is allowed to see.
        inventory, pipeline, lost_sales, time_feature = self._parse_obs(obs)

        src = self.action_src
        dst = self.action_dst
        sku = self.action_sku

        local_scalars = torch.stack(
            [
                inventory[:, src, sku],
                inventory[:, dst, sku],
                pipeline[:, src, sku],
                pipeline[:, dst, sku],
                lost_sales[:, src, sku],
                lost_sales[:, dst, sku],
            ],
            dim=-1,
        )
        time = time_feature.view(obs.shape[0], 1, 1).expand(-1, self.num_actions, -1)
        src_type = self.node_type_onehot[src].unsqueeze(0).expand(obs.shape[0], -1, -1)
        dst_type = self.node_type_onehot[dst].unsqueeze(0).expand(obs.shape[0], -1, -1)
        sku_features = self.sku_embedding(sku).unsqueeze(0).expand(obs.shape[0], -1, -1)

        parts = [local_scalars, time, src_type, dst_type, sku_features]
        if self.visibility == "local-plus-global-summary":
            summary = torch.stack(
                [
                    inventory.mean(dim=(1, 2)),
                    pipeline.mean(dim=(1, 2)),
                    lost_sales.mean(dim=(1, 2)),
                ],
                dim=-1,
            )
            parts.append(summary.unsqueeze(1).expand(-1, self.num_actions, -1))

        return torch.cat(parts, dim=-1)

    def _parse_obs(self, obs: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        batch = obs.shape[0]
        offset = 0

        node_sku_size = self.num_nodes * self.num_skus
        inventory = obs[:, offset : offset + node_sku_size].view(
            batch,
            self.num_nodes,
            self.num_skus,
        )
        offset += node_sku_size

        pipeline = obs[:, offset : offset + node_sku_size].view(
            batch,
            self.num_nodes,
            self.num_skus,
        )
        offset += node_sku_size

        lost_size = self.num_retailers * self.num_skus
        retailer_lost_sales = obs[:, offset : offset + lost_size].view(
            batch,
            self.num_retailers,
            self.num_skus,
        )
        offset += lost_size

        time_feature = obs[:, offset : offset + 1]

        lost_sales = torch.zeros_like(inventory)
        lost_sales[:, self.retailer_indices, :] = retailer_lost_sales
        return inventory, pipeline, lost_sales, time_feature


class _VisibilityActorNetwork(_VisibilityFeatureMixin):
    """Visibility-aware version of the plain MLP actor network."""

    def __init__(
        self,
        *,
        graph: CompiledGraph,
        visibility: VisibilityMode,
        hidden_dim: int,
        sku_dim: int,
    ) -> None:
        super().__init__(graph=graph, visibility=visibility, sku_dim=sku_dim)
        self.network = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2),
            NormalParamExtractor(),
        )

    def forward(self, observation: Tensor) -> tuple[Tensor, Tensor]:
        """Predict Gaussian action parameters from visible action features."""
        leading_shape = observation.shape[:-1]
        flat_obs = observation.reshape(-1, observation.shape[-1])
        features = self._visible_action_features(flat_obs)
        loc, scale = self.network(features)
        return (
            loc.squeeze(-1).reshape(*leading_shape, self.num_actions),
            scale.squeeze(-1).reshape(*leading_shape, self.num_actions),
        )


class _VisibilityValueNetwork(_VisibilityFeatureMixin):
    """Visibility-aware version of the plain MLP value network."""

    def __init__(
        self,
        *,
        graph: CompiledGraph,
        visibility: VisibilityMode,
        hidden_dim: int,
        sku_dim: int,
    ) -> None:
        super().__init__(graph=graph, visibility=visibility, sku_dim=sku_dim)
        self.network = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, observation: Tensor) -> Tensor:
        """Predict expected future return from visible action features."""
        leading_shape = observation.shape[:-1]
        flat_obs = observation.reshape(-1, observation.shape[-1])
        features = self._visible_action_features(flat_obs)
        value = self.network(features.mean(dim=1))
        return value.reshape(*leading_shape, 1)
