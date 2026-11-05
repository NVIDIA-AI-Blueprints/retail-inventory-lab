# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared per-SKU gated actor and a separate per-SKU value network."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import torch
from inventory_lab.policies.baseline_ss import BaselineSSPolicy
from inventory_lab.training import resolve_hidden_sizes
from torch import Tensor, nn

from .distribution import (
    route_log_prob_and_entropy,
    sample_routes,
    validate_distribution_settings,
)
from .features import SKUFeatures, graph_contract


def baseline_action_geometry(
    graph: Any, state: Any, multiplier: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Obtain bounds from native baseline levels, not a copied (s,S) formula."""
    if multiplier <= 1:
        raise ValueError("bound multiplier must exceed one")
    baseline = BaselineSSPolicy(graph)
    _, _, _, _, order_up_to = baseline.compute_reorder_levels(state)
    if not torch.allclose(order_up_to, order_up_to[:1].expand_as(order_up_to)):
        raise ValueError("fixed bounds require matching initial forecast snapshots")
    node_levels = state.inventory.new_zeros(graph.num_nodes, graph.num_skus)
    node_levels[baseline.active_node_idx, baseline.active_sku_idx] = order_up_to[0]
    bounds = multiplier * node_levels[graph.edge_dst].T.clamp_min(1.0)
    supported = torch.zeros_like(graph.edge_sku_mask.T)
    supported[graph.action_sku, graph.action_edge] = baseline.active_action_mask

    # Aggregate observable demand along the baseline's public primary route map.
    # This is a policy feature/prior, not an implementation of simulator dynamics.
    incidence = state.inventory.new_zeros(
        graph.num_nodes, graph.retailer_indices.numel(), graph.num_skus
    )
    primary = baseline.primary_edge_idx.detach().cpu().tolist()
    sources = graph.edge_src.detach().cpu().tolist()
    retailers = graph.retailer_indices.detach().cpu().tolist()
    for retailer_position, retailer_node in enumerate(retailers):
        for sku in range(graph.num_skus):
            node = retailer_node
            visited: set[int] = set()
            while primary[node][sku] >= 0:
                if node in visited:
                    raise ValueError("cycle in baseline primary supply routes")
                visited.add(node)
                incidence[node, retailer_position, sku] = 1.0
                node = sources[primary[node][sku]]
    demand = state.policy_inputs.demand_forecast.mu[0]
    destination_demand = (incidence * demand.unsqueeze(0)).sum(dim=1)
    prior = (0.25 * destination_demand[graph.edge_dst].T).clamp_min(1.0)
    if not bool((prior < bounds).all()):
        raise ValueError(
            "unsupported-route quantity prior must be strictly below its bound"
        )
    return bounds, prior, supported


def _backbone(input_dim: int, hidden_sizes: Sequence[int]) -> nn.Sequential:
    hidden_sizes = resolve_hidden_sizes(hidden_sizes)
    layers: list[nn.Module] = []
    for width in hidden_sizes:
        layers.extend((nn.Linear(input_dim, width), nn.SiLU()))
        input_dim = width
    return nn.Sequential(*layers)


class GatedActor(nn.Module):
    def __init__(
        self, feature_dim: int, num_edges: int, hidden_sizes: Sequence[int]
    ) -> None:
        super().__init__()
        self.backbone = _backbone(feature_dim, hidden_sizes)
        self.gate_head = nn.Linear(hidden_sizes[-1], num_edges)
        self.quantity_head = nn.Linear(hidden_sizes[-1], num_edges)
        # Sparse support differs by SKU. A separate zero-initialized residual
        # preserves the prior on unsupported routes throughout imitation.
        self.unsupported_quantity_head = nn.Linear(hidden_sizes[-1], num_edges)
        nn.init.zeros_(self.unsupported_quantity_head.weight)
        nn.init.zeros_(self.unsupported_quantity_head.bias)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        hidden = self.backbone(features)
        return (
            self.gate_head(hidden),
            self.quantity_head(hidden),
            self.unsupported_quantity_head(hidden),
        )


class GatedActorCritic(nn.Module):
    def __init__(
        self,
        graph: Any,
        initial_state: Any | None = None,
        *,
        hidden_sizes: Sequence[int] = (128, 128),
        quantity_std: float = 0.1,
        exploration_floor: float = 0.005,
        bound_multiplier: float = 4.0,
        quantity_scale: float = 128.0,
        bounds: Tensor | None = None,
        prior_quantity: Tensor | None = None,
        supported_mask: Tensor | None = None,
    ) -> None:
        super().__init__()
        validate_distribution_settings(quantity_std, exploration_floor)
        if bounds is None or prior_quantity is None or supported_mask is None:
            if initial_state is None:
                raise ValueError(
                    "fresh construction requires an initial native simulator state"
                )
            bounds, prior_quantity, supported_mask = baseline_action_geometry(
                graph, initial_state, bound_multiplier
            )
        shape = (graph.num_skus, graph.num_edges)
        if any(
            tensor.shape != shape for tensor in (bounds, prior_quantity, supported_mask)
        ):
            raise ValueError(f"action geometry must have shape {shape}")
        valid_geometry = (
            torch.isfinite(bounds).all()
            & torch.isfinite(prior_quantity).all()
            & (bounds > 0).all()
            & (prior_quantity > 0).all()
            & (prior_quantity < bounds).all()
        )
        if not bool(valid_geometry):
            raise ValueError(
                "action bounds and priors must be finite, positive and ordered"
            )
        if bool((supported_mask.bool() & ~graph.edge_sku_mask.T).any()):
            raise ValueError("teacher support must contain only eligible routes")
        self.graph_contract = graph_contract(graph)
        self.hidden_sizes = tuple(hidden_sizes)
        self.quantity_std = float(quantity_std)
        self.exploration_floor = float(exploration_floor)
        self.bound_multiplier = float(bound_multiplier)
        self.encoder = SKUFeatures(graph, quantity_scale=quantity_scale)
        self.register_buffer("eligible_mask", graph.edge_sku_mask.T.detach().clone())
        self.register_buffer("supported_mask", supported_mask.detach().clone().bool())
        self.register_buffer("bounds", bounds.detach().clone())
        self.register_buffer("prior_quantity", prior_quantity.detach().clone())
        self.register_buffer("prior_logits", torch.logit(prior_quantity / bounds))
        self.actor = GatedActor(
            self.encoder.feature_dim, graph.num_edges, self.hidden_sizes
        )
        self.critic = nn.Sequential(
            _backbone(self.encoder.feature_dim, self.hidden_sizes),
            nn.Linear(self.hidden_sizes[-1], 1),
        )
        self.to(graph.device)

    def features_from_state(self, state: Any) -> Tensor:
        return self.encoder.from_state(state)

    def set_normalization(self, mean: Tensor, std: Tensor) -> None:
        self.encoder.set_normalization(mean, std)

    def actor_parameters(self) -> Iterable[nn.Parameter]:
        return self.actor.parameters()

    def critic_parameters(self) -> Iterable[nn.Parameter]:
        return self.critic.parameters()

    def value(self, raw_features: Tensor) -> Tensor:
        """Bootstrap with the shared critic without running the MLP or GNN actor."""
        return self.critic(self.encoder(raw_features)).squeeze(-1)

    def forward(self, raw_features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        features = self.encoder(raw_features)
        gate_logits, supported_quantity, unsupported_residual = self.actor(features)
        quantity_loc = torch.where(
            self.supported_mask,
            supported_quantity,
            self.prior_logits + unsupported_residual,
        )
        return gate_logits, quantity_loc, self.critic(features).squeeze(-1)

    def flat_to_routes(self, actions: Tensor) -> Tensor:
        return self.encoder.flat_to_routes(actions)

    def decode(self, gates: Tensor, latents: Tensor) -> Tensor:
        routes = gates * self.bounds * latents.sigmoid() * self.eligible_mask
        return self.encoder.routes_to_flat(routes)

    def distribution_from_outputs(
        self, gate_logits: Tensor, quantity_loc: Tensor, gates: Tensor, latents: Tensor
    ) -> tuple[Tensor, Tensor]:
        return route_log_prob_and_entropy(
            gate_logits=gate_logits,
            quantity_loc=quantity_loc,
            gates=gates,
            latents=latents,
            bounds=self.bounds,
            eligible=self.eligible_mask,
            supported=self.supported_mask,
            quantity_std=self.quantity_std,
            exploration_floor=self.exploration_floor,
        )

    def sample(
        self, raw_features: Tensor, *, deterministic: bool = False
    ) -> dict[str, Tensor]:
        gate_logits, quantity_loc, value = self(raw_features)
        gates, latents = sample_routes(
            gate_logits,
            quantity_loc,
            eligible=self.eligible_mask,
            supported=self.supported_mask,
            quantity_std=self.quantity_std,
            exploration_floor=self.exploration_floor,
            deterministic=deterministic,
        )
        log_prob, entropy = self.distribution_from_outputs(
            gate_logits, quantity_loc, gates, latents
        )
        return {
            "action": self.decode(gates, latents),
            "gates": gates,
            "latents": latents,
            "log_prob": log_prob,
            "entropy": entropy,
            "value": value,
        }
