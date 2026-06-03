"""TorchRL graph neural actor-critic policy used by the GNN example scripts.

The public ``TorchGNNPolicy`` mirrors the MLP examples: it knows how to build
the model, load checkpoints, expose TorchRL actor/value wrappers, and act as a
simulator ``policy(sim_state)`` during Monte Carlo evaluation. The private
``_GNNActorCriticNetwork`` is the custom part: it parses the flat observation
back into graph-shaped tensors and runs message passing before producing action
and value heads.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from tensordict import TensorDict
from torch import Tensor, nn
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import IndependentNormal, ProbabilisticActor
from torchrl.modules.tensordict_module import ValueOperator

from inventory_lab.envs.actions import NonNegativityMethod, decode_actions
from inventory_lab.envs.observations import ObservationConfig, build_obs
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.state import SimState


@dataclass
class TorchGNNPolicy:
    """Example policy wrapper around a shared graph actor-critic network.

    ``policy_network`` is the raw trainable ``nn.Module``. ``actor`` and
    ``value`` are TorchRL wrappers around that same network so PPO can collect
    rollouts and compute value estimates. During evaluation, ``__call__`` turns
    simulator state into the same flat observation used during training, calls
    the actor, and decodes raw actions back into simulator shipment tensors.
    """

    actor: ProbabilisticActor
    value: ValueOperator
    policy_network: nn.Module
    graph: CompiledGraph
    obs_config: ObservationConfig
    hidden_dim: int
    sku_dim: int
    message_steps: int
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
        hidden_dim: int,
        sku_dim: int,
        message_steps: int,
        device: torch.device,
        action_method: NonNegativityMethod | None = None,
        action_scale: float = 1.0,
        action_round_to_int: bool = False,
        stochastic: bool = False,
    ) -> TorchGNNPolicy:
        """Build a fresh graph policy and the TorchRL modules around it."""
        policy_network = _GNNActorCriticNetwork(
            graph=graph,
            hidden_dim=hidden_dim,
            sku_dim=sku_dim,
            message_steps=message_steps,
        ).to(device)
        actor, value = _build_torchrl_modules(policy_network)
        return cls(
            actor=actor,
            value=value,
            policy_network=policy_network,
            graph=graph,
            obs_config=obs_config,
            hidden_dim=hidden_dim,
            sku_dim=sku_dim,
            message_steps=message_steps,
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
    ) -> TorchGNNPolicy:
        """Load a trained graph policy for the supplied environment."""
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
            hidden_dim=int(train_config.get("hidden_dim", 64)),
            sku_dim=int(train_config.get("sku_dim", 16)),
            message_steps=int(train_config.get("message_steps", 2)),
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
        """Return TorchRL actor/value wrappers for this policy network.

        Training passes a DDP-wrapped replacement network here during
        distributed runs. Evaluation uses the plain local ``policy_network``.
        """
        return _build_torchrl_modules(policy_network or self.policy_network)

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        """Return policy-network parameters for the optimizer."""
        return list(self.policy_network.parameters())

    def __call__(self, state: SimState) -> Tensor:
        """Act on simulator state using the trained graph actor.

        The Monte Carlo evaluator expects a callable that accepts ``SimState``
        and returns simulator action tensors. This method adapts the TorchRL
        actor back to that evaluator-facing interface.
        """
        if self.action_method is None:
            raise RuntimeError(
                "TorchGNNPolicy needs action decoder metadata before it can be "
                "used as a simulator rollout policy."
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
    """Wrap the shared GNN network in TorchRL actor and value interfaces.

    The GNN network returns three tensors at once: action means, value estimates,
    and log standard deviations. TorchRL wants the actor and value as separate
    modules, so the small adapters below select the relevant parts.
    """
    from tensordict.nn import TensorDictModule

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


class _GNNActorCriticNetwork(nn.Module):
    """Graph message-passing model with action and value heads.

    The environment observation is still the standard flat vector from
    ``InventoryVecEnv``. This network parses that vector into node/SKU tensors,
    runs message passing over inventory edges, and then scores each eligible
    ``(edge, SKU)`` action.
    """

    def __init__(
        self,
        *,
        graph: CompiledGraph,
        hidden_dim: int,
        sku_dim: int,
        message_steps: int,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.message_steps = message_steps

        self.num_nodes = graph.num_nodes
        self.num_skus = graph.num_skus
        self.num_retailers = int(graph.retailer_mask.sum().item())
        self.num_actions = graph.num_actions

        self.register_buffer("edge_src", graph.edge_src)
        self.register_buffer("edge_dst", graph.edge_dst)
        self.register_buffer("retailer_indices", graph.retailer_indices)
        self.register_buffer("action_edge", graph.action_edge)
        self.register_buffer("action_sku", graph.action_sku)
        self.register_buffer("action_src", graph.edge_src[graph.action_edge])
        self.register_buffer("action_dst", graph.edge_dst[graph.action_edge])
        self.register_buffer(
            "node_type_onehot",
            torch.nn.functional.one_hot(graph.node_types, num_classes=4).float(),
        )

        node_feature_dim = 8
        self.node_encoder = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.message_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim * 2, hidden_dim),
                    nn.Tanh(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(message_steps)
            ]
        )
        self.update_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim * 2, hidden_dim),
                    nn.Tanh(),
                )
                for _ in range(message_steps)
            ]
        )
        self.sku_embedding = nn.Embedding(self.num_skus, sku_dim)
        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + sku_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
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
        """Run graph message passing on a flat batch of observations."""
        leading_shape = obs.shape[:-1]
        flat_obs = obs.reshape(-1, obs.shape[-1])
        node_features = self._node_features(flat_obs)
        node_h = self.node_encoder(node_features)

        for message_layer, update_layer in zip(
            self.message_layers,
            self.update_layers,
            strict=True,
        ):
            src_h = node_h[:, self.edge_src, :]
            dst_h = node_h[:, self.edge_dst, :]
            messages = message_layer(torch.cat([src_h, dst_h], dim=-1))

            aggregated = torch.zeros_like(node_h)
            index = self.edge_dst.view(1, -1, 1).expand(
                flat_obs.shape[0],
                -1,
                self.hidden_dim,
            )
            aggregated.scatter_add_(1, index, messages)
            node_h = update_layer(torch.cat([node_h, aggregated], dim=-1))

        action_src_h = node_h[:, self.action_src, :]
        action_dst_h = node_h[:, self.action_dst, :]
        sku_h = self.sku_embedding(self.action_sku).unsqueeze(0).expand(
            flat_obs.shape[0],
            -1,
            -1,
        )
        action_mean = self.action_head(
            torch.cat([action_src_h, action_dst_h, sku_h], dim=-1)
        ).squeeze(-1)
        value = self.value_head(node_h.mean(dim=1)).squeeze(-1)
        return (
            action_mean.reshape(*leading_shape, self.num_actions),
            value.reshape(*leading_shape),
        )

    def _node_features(self, obs: Tensor) -> Tensor:
        """Convert the flat env observation into per-node feature vectors."""
        # Keep this parsing local to the example. The simulator and env still
        # expose the normal flat observation; the GNN chooses to reinterpret it.
        batch = obs.shape[0]
        offset = 0

        inv_size = self.num_nodes * self.num_skus
        inventory = obs[:, offset : offset + inv_size].view(
            batch,
            self.num_nodes,
            self.num_skus,
        )
        offset += inv_size

        pipeline = obs[:, offset : offset + inv_size].view(
            batch,
            self.num_nodes,
            self.num_skus,
        )
        offset += inv_size

        lost_size = self.num_retailers * self.num_skus
        retailer_lost_sales = obs[:, offset : offset + lost_size].view(
            batch,
            self.num_retailers,
            self.num_skus,
        )
        offset += lost_size

        time_feature = obs[:, offset : offset + 1].view(batch, 1, 1)

        lost_sales = torch.zeros_like(inventory)
        lost_sales[:, self.retailer_indices, :] = retailer_lost_sales

        node_continuous = torch.stack(
            [
                inventory.mean(dim=-1),
                pipeline.mean(dim=-1),
                lost_sales.mean(dim=-1),
                time_feature.expand(batch, self.num_nodes, 1).squeeze(-1),
            ],
            dim=-1,
        )
        node_types = self.node_type_onehot.unsqueeze(0).expand(batch, -1, -1)
        return torch.cat([node_continuous, node_types], dim=-1)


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
