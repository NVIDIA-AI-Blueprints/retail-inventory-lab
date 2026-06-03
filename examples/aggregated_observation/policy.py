"""TorchRL actor-critic policy that aggregates observations downstream.

The simulator and env expose the true state. The public
``TorchAggregatedObservationPolicy`` mirrors the other neural examples: it
builds/loads a policy, exposes TorchRL actor/value wrappers, and acts as a
simulator ``policy(sim_state)`` during Monte Carlo evaluation. The private
``_AggregatedObservationNetwork`` is the custom part: it compresses node/SKU
state into retailer groups before producing action and value heads.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torch import Tensor, nn
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import IndependentNormal, ProbabilisticActor
from torchrl.modules.tensordict_module import ValueOperator

from inventory_lab.envs.actions import NonNegativityMethod, decode_actions
from inventory_lab.envs.observations import ObservationConfig, build_obs
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.state import SimState


@dataclass
class TorchAggregatedObservationPolicy:
    """Example policy wrapper around an aggregated actor-critic network."""

    actor: ProbabilisticActor
    value: ValueOperator
    policy_network: nn.Module
    graph: CompiledGraph
    obs_config: ObservationConfig
    retailer_group_size: int
    hidden_dim: int
    sku_dim: int
    action_method: NonNegativityMethod | None = None
    action_scale: float = 1.0
    action_round_to_int: bool = False
    exploration: ExplorationType = ExplorationType.MEAN

    def __post_init__(self) -> None:
        """Initialize cached tensors that are not part of the checkpoint."""
        self._pipe_buffer: Tensor | None = None

    @classmethod
    def build(
        cls,
        *,
        graph: CompiledGraph,
        obs_config: ObservationConfig,
        retailer_group_size: int,
        hidden_dim: int,
        sku_dim: int,
        device: torch.device,
        action_method: NonNegativityMethod | None = None,
        action_scale: float = 1.0,
        action_round_to_int: bool = False,
        stochastic: bool = False,
    ) -> TorchAggregatedObservationPolicy:
        """Build a fresh aggregated policy and TorchRL wrappers."""
        policy_network = _AggregatedObservationNetwork(
            graph=graph,
            retailer_group_size=retailer_group_size,
            hidden_dim=hidden_dim,
            sku_dim=sku_dim,
        ).to(device)
        actor, value = _build_torchrl_modules(policy_network)
        return cls(
            actor=actor,
            value=value,
            policy_network=policy_network,
            graph=graph,
            obs_config=obs_config,
            retailer_group_size=retailer_group_size,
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
    ) -> TorchAggregatedObservationPolicy:
        """Load a trained aggregated policy for the supplied environment."""
        if not isinstance(checkpoint, dict):
            checkpoint = torch.load(
                checkpoint,
                map_location=torch.device(env.device),
                weights_only=False,
            )

        if (
            checkpoint.get("num_actions") is not None
            and int(checkpoint["num_actions"]) != env.graph.num_actions
        ):
            raise ValueError(
                "Checkpoint action count does not match this experiment "
                f"({checkpoint['num_actions']} != {env.graph.num_actions})."
            )

        train_config = checkpoint.get("train_config", {})
        policy = cls.build(
            graph=env.graph,
            obs_config=env.obs_config,
            retailer_group_size=int(train_config.get("retailer_group_size", 5)),
            hidden_dim=int(train_config.get("hidden_dim", 64)),
            sku_dim=int(train_config.get("sku_dim", 16)),
            device=torch.device(env.device),
            action_method=env.action_method,
            action_scale=env.action_scale,
            action_round_to_int=env.action_round_to_int,
            stochastic=stochastic,
        )
        policy.policy_network.load_state_dict(checkpoint["model_state_dict"])
        policy.policy_network.eval()
        policy.actor.eval()
        policy.value.eval()
        return policy

    def as_torchrl_modules(
        self,
        *,
        policy_network: nn.Module | None = None,
    ) -> tuple[ProbabilisticActor, ValueOperator]:
        """Return TorchRL actor/value wrappers for this policy network."""
        return _build_torchrl_modules(policy_network or self.policy_network)

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        """Return policy-network parameters for the optimizer."""
        return list(self.policy_network.parameters())

    def __call__(self, state: SimState) -> Tensor:
        """Act on simulator state using the trained aggregated actor."""
        if self.action_method is None:
            raise RuntimeError(
                "TorchAggregatedObservationPolicy needs action decoder metadata "
                "before it can be used as a simulator rollout policy."
            )
        obs = build_obs(
            state,
            self.graph,
            self.obs_config,
            pipe_buffer=self._ensure_pipe_buffer(state),
        )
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

    def _ensure_pipe_buffer(self, state: SimState) -> Tensor:
        """Return a reusable pipeline summary buffer for ``build_obs``."""
        batch = state.inventory.shape[0]
        shape = (batch, self.graph.num_nodes, self.graph.num_skus)
        device = state.inventory.device
        buf = self._pipe_buffer
        if buf is None or buf.shape != shape or buf.device != device:
            buf = torch.zeros(shape, dtype=torch.float32, device=device)
            self._pipe_buffer = buf
        return buf


def _build_torchrl_modules(
    policy_network: nn.Module,
) -> tuple[ProbabilisticActor, ValueOperator]:
    """Wrap the shared aggregated network in TorchRL actor/value interfaces."""
    actor_params = TensorDictModule(
        _ActorParamAdapter(policy_network),
        in_keys=["observation"],
        out_keys=["loc", "scale"],
    )
    actor = ProbabilisticActor(
        module=actor_params,
        in_keys=["loc", "scale"],
        out_keys=["action"],
        distribution_class=IndependentNormal,
        return_log_prob=True,
    ).to(next(policy_network.parameters()).device)
    value = ValueOperator(
        module=_ValueAdapter(policy_network),
        in_keys=["observation"],
        out_keys=["state_value"],
    ).to(next(policy_network.parameters()).device)
    return actor, value


class _AggregatedObservationNetwork(nn.Module):
    """Actor-critic network that acts on retailer-group summaries."""

    def __init__(
        self,
        *,
        graph: CompiledGraph,
        retailer_group_size: int,
        hidden_dim: int,
        sku_dim: int,
    ) -> None:
        super().__init__()
        if retailer_group_size <= 0:
            raise ValueError("retailer_group_size must be positive.")

        self.retailer_group_size = retailer_group_size
        self.num_nodes = graph.num_nodes
        self.num_skus = graph.num_skus
        self.num_retailers = int(graph.retailer_mask.sum().item())
        self.num_actions = graph.num_actions

        group_ids, group_counts = self._build_group_tensors(graph, retailer_group_size)
        self.num_groups = int(group_counts.numel())

        # Buffers move with the module across CPU/GPU and are saved with the
        # checkpoint, but are not trainable parameters.
        self.register_buffer("retailer_indices", graph.retailer_indices)
        self.register_buffer("group_ids", group_ids)
        self.register_buffer("group_counts", group_counts)
        self.register_buffer("action_sku", graph.action_sku)
        self.register_buffer("action_src", graph.edge_src[graph.action_edge])
        self.register_buffer("action_dst", graph.edge_dst[graph.action_edge])
        self.register_buffer("action_src_group", group_ids[self.action_src])
        self.register_buffer("action_dst_group", group_ids[self.action_dst])
        node_type_onehot = torch.nn.functional.one_hot(graph.node_types, num_classes=4).float()
        self.register_buffer("node_type_onehot", node_type_onehot)
        self.register_buffer("group_type_mix", self._group_type_mix(node_type_onehot))

        feature_dim = 6 + 1 + 4 + 4 + sku_dim
        self.sku_embedding = nn.Embedding(self.num_skus, sku_dim)
        self.action_head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.log_std = nn.Parameter(torch.full((self.num_actions,), -0.5))

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return action means, state values, and log stds for TorchRL."""
        action_mean, value = self._forward_obs(obs)
        log_std = self.log_std.expand_as(action_mean)
        return action_mean, value, log_std

    def _forward_obs(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        """Run the aggregated actor/value heads on flat observations."""
        leading_shape = obs.shape[:-1]
        flat_obs = obs.reshape(-1, obs.shape[-1])
        features = self._aggregated_action_features(flat_obs)
        action_mean = self.action_head(features).squeeze(-1)
        value = self.value_head(features.mean(dim=1)).squeeze(-1)
        return (
            action_mean.reshape(*leading_shape, self.num_actions),
            value.reshape(*leading_shape),
        )

    def _aggregated_action_features(self, obs: Tensor) -> Tensor:
        """Build per-action features from grouped node/SKU summaries."""
        inventory, pipeline, lost_sales, time_feature = self._parse_obs(obs)

        # This is the dimensionality-reduction step: the true node/SKU tensors
        # are averaged into group/SKU tensors before the network sees them.
        group_inventory = self._group_sku_values(inventory)
        group_pipeline = self._group_sku_values(pipeline)
        group_lost_sales = self._group_sku_values(lost_sales)

        src_group = self.action_src_group
        dst_group = self.action_dst_group
        sku = self.action_sku
        batch = obs.shape[0]

        group_scalars = torch.stack(
            [
                group_inventory[:, src_group, sku],
                group_inventory[:, dst_group, sku],
                group_pipeline[:, src_group, sku],
                group_pipeline[:, dst_group, sku],
                group_lost_sales[:, src_group, sku],
                group_lost_sales[:, dst_group, sku],
            ],
            dim=-1,
        )
        time = time_feature.view(batch, 1, 1).expand(-1, self.num_actions, -1)
        src_type = self.group_type_mix[src_group].unsqueeze(0).expand(batch, -1, -1)
        dst_type = self.group_type_mix[dst_group].unsqueeze(0).expand(batch, -1, -1)
        sku_features = self.sku_embedding(sku).unsqueeze(0).expand(batch, -1, -1)
        return torch.cat([group_scalars, time, src_type, dst_type, sku_features], dim=-1)

    def _parse_obs(self, obs: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Parse InventoryVecEnv's flat observation into node/SKU tensors."""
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

    def _group_sku_values(self, values: Tensor) -> Tensor:
        """Average node/SKU values into configured aggregation groups."""
        batch = values.shape[0]
        grouped = values.new_zeros(batch, self.num_groups, self.num_skus)
        index = self.group_ids.view(1, -1, 1).expand(batch, -1, self.num_skus)

        # scatter_add keeps the aggregation vectorized on the active device.
        grouped.scatter_add_(1, index, values)
        return grouped / self.group_counts.view(1, -1, 1)

    def _group_type_mix(self, node_type_onehot: Tensor) -> Tensor:
        """Average node-type one-hot vectors into each aggregation group."""
        grouped = node_type_onehot.new_zeros(self.num_groups, node_type_onehot.shape[-1])
        index = self.group_ids.view(-1, 1).expand(-1, node_type_onehot.shape[-1])
        grouped.scatter_add_(0, index, node_type_onehot)
        return grouped / self.group_counts.view(-1, 1)

    @staticmethod
    def _build_group_tensors(
        graph: CompiledGraph,
        retailer_group_size: int,
    ) -> tuple[Tensor, Tensor]:
        """Assign nodes to aggregation groups and count group membership."""
        device = graph.device
        retailer_indices = graph.retailer_indices
        non_retailer_indices = (~graph.retailer_mask).nonzero(as_tuple=False).flatten()
        num_non_retailers = int(non_retailer_indices.numel())
        num_retailers = int(retailer_indices.numel())
        num_retailer_groups = (
            (num_retailers + retailer_group_size - 1) // retailer_group_size
            if num_retailers > 0
            else 0
        )

        # Non-retailers remain singletons; only retailers are compressed.
        group_ids = torch.empty(graph.num_nodes, dtype=torch.long, device=device)
        if num_non_retailers > 0:
            group_ids[non_retailer_indices] = torch.arange(
                num_non_retailers,
                dtype=torch.long,
                device=device,
            )
        if num_retailers > 0:
            retail_group_ids = (
                torch.arange(num_retailers, dtype=torch.long, device=device)
                // retailer_group_size
            )
            group_ids[retailer_indices] = num_non_retailers + retail_group_ids

        num_groups = num_non_retailers + num_retailer_groups
        group_counts = torch.bincount(group_ids, minlength=num_groups).float().clamp_min(1.0)
        return group_ids, group_counts


class _ActorParamAdapter(nn.Module):
    """Select the action-distribution tensors needed by ``ProbabilisticActor``."""

    def __init__(self, policy_network: nn.Module) -> None:
        super().__init__()
        self.policy_network = policy_network

    def forward(self, observation: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``loc`` and ``scale`` tensors for the Gaussian actor."""
        action_mean, _value, log_std = self.policy_network(observation)
        scale = log_std.exp().expand_as(action_mean)
        return action_mean, scale


class _ValueAdapter(nn.Module):
    """Select the critic tensor needed by TorchRL's ``ValueOperator``."""

    def __init__(self, policy_network: nn.Module) -> None:
        super().__init__()
        self.policy_network = policy_network

    def forward(self, observation: Tensor) -> Tensor:
        """Return ``state_value`` with the trailing dimension TorchRL expects."""
        _action_mean, value, _log_std = self.policy_network(observation)
        return value.unsqueeze(-1)
