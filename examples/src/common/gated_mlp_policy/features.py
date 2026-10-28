# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Clock-free, per-SKU observations and a portable graph contract."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Mapping

import torch
from inventory_lab.sim.state import INFINITE_SUPPLIER_INVENTORY
from torch import Tensor, nn

GRAPH_SCALARS = (
    "compiled_graph_id",
    "graph_name",
    "num_nodes",
    "num_edges",
    "num_skus",
    "num_actions",
    "node_id_to_idx",
    "edge_id_to_idx",
    "sku_id_to_idx",
    "node_idx_to_name",
    "node_name_to_idx",
)
GRAPH_TENSORS = (
    "edge_src",
    "edge_dst",
    "edge_priority",
    "action_edge",
    "action_sku",
    "retailer_indices",
    "supplier_mask",
    "retailer_mask",
    "edge_sku_mask",
)
FEATURE_BLOCKS = (
    "on_hand",
    "inbound_total",
    "demand_mean",
    "demand_std",
    "holding_cost",
    "lost_sales_cost",
    "lead_time_mean",
    "lead_time_std",
    "fixed_order_cost",
    "variable_order_cost",
    "shipping_cost",
    "source_node",
    "destination_node",
    "route_priority",
    "route_eligible",
)


def graph_contract(graph: Any) -> dict[str, Any]:
    """Copy the complete graph identity needed by this policy, without paths."""
    result = {name: getattr(graph, name) for name in GRAPH_SCALARS}
    result.update(
        {name: getattr(graph, name).detach().cpu().clone() for name in GRAPH_TENSORS}
    )
    return result


def graph_from_contract(contract: Mapping[str, Any], device: torch.device | str) -> Any:
    values = {name: contract[name] for name in GRAPH_SCALARS}
    values.update({name: contract[name].to(device) for name in GRAPH_TENSORS})
    return SimpleNamespace(**values, device=torch.device(device))


def check_graph_contract(contract: Mapping[str, Any], graph: Any) -> None:
    """Reject a bundle for another topology or action ordering."""
    actual = graph_contract(graph)
    for name in GRAPH_SCALARS:
        if contract[name] != actual[name]:
            raise ValueError(f"policy graph contract mismatch: {name}")
    for name in GRAPH_TENSORS:
        if not torch.equal(contract[name].cpu(), actual[name]):
            raise ValueError(f"policy graph contract mismatch: {name}")


class SKUFeatures(nn.Module):
    """Share feature meaning across SKUs while excluding clocks and other SKUs.

    Each SKU sees all nodes and routes for that SKU. Route eligibility is an
    explicit feature because this scenario has sparse, SKU-dependent routes.
    Pipeline arrival buckets are reduced to total incoming stock. Frozen
    population statistics are fitted by the trainer on imitation data only.
    """

    def __init__(self, graph: Any, *, quantity_scale: float = 128.0) -> None:
        super().__init__()
        if not math.isfinite(quantity_scale) or quantity_scale <= 0:
            raise ValueError("quantity_scale must be finite and positive")
        self.num_nodes = int(graph.num_nodes)
        self.num_edges = int(graph.num_edges)
        self.num_skus = int(graph.num_skus)
        self.num_retailers = int(graph.retailer_indices.numel())
        self.quantity_scale = float(quantity_scale)
        self.feature_dim = (
            3 * self.num_nodes + 3 * self.num_retailers + 9 * self.num_edges
        )
        for name in ("edge_dst", "supplier_mask", "action_edge", "action_sku"):
            self.register_buffer(name, getattr(graph, name).detach().clone())
        metadata = torch.cat(
            [
                graph.edge_src.float().expand(self.num_skus, -1),
                graph.edge_dst.float().expand(self.num_skus, -1),
                graph.edge_priority.float().expand(self.num_skus, -1),
                graph.edge_sku_mask.T.float(),
            ],
            dim=-1,
        )
        self.register_buffer("route_metadata", metadata)
        self.register_buffer(
            "feature_mean", torch.zeros(self.feature_dim, device=graph.device)
        )
        self.register_buffer(
            "feature_std", torch.ones(self.feature_dim, device=graph.device)
        )

    @torch.no_grad()
    def set_normalization(self, mean: Tensor, std: Tensor) -> None:
        if mean.shape != self.feature_mean.shape or std.shape != self.feature_std.shape:
            raise ValueError(
                f"normalization requires vectors of length {self.feature_dim}"
            )
        if not bool(
            torch.isfinite(mean).all() & torch.isfinite(std).all() & (std > 0).all()
        ):
            raise ValueError(
                "normalization must be finite with positive standard deviations"
            )
        self.feature_mean.copy_(mean)
        self.feature_std.copy_(std)

    def forward(self, raw_features: Tensor) -> Tensor:
        if raw_features.shape[-1] != self.feature_dim:
            raise ValueError(f"expected {self.feature_dim} per-SKU features")
        return (raw_features - self.feature_mean) / self.feature_std

    def from_state(self, state: Any) -> Tensor:
        """Return raw ``[batch, SKU, feature]`` observations at decision time."""
        batch = state.inventory.shape[0]
        inventory = state.inventory.masked_fill(
            self.supplier_mask.view(1, -1, 1)
            & (state.inventory >= INFINITE_SUPPLIER_INVENTORY),
            0.0,
        )
        pipeline = torch.zeros_like(inventory)
        pipeline.scatter_add_(
            1,
            self.edge_dst.view(1, -1, 1).expand(batch, -1, self.num_skus),
            state.pipeline.sum(dim=-1),
        )
        inputs = state.policy_inputs
        if inputs is None:
            raise ValueError(
                "per-SKU observations require current native policy inputs"
            )
        costs = inputs.costs

        def sku(values: Tensor) -> Tensor:
            return values.transpose(-1, -2)

        def broadcast_route(values: Tensor) -> Tensor:
            return values.unsqueeze(-2).expand(batch, self.num_skus, -1)

        def static_sku(values: Tensor) -> Tensor:
            return sku(values).unsqueeze(0).expand(batch, -1, -1)

        parts = [
            sku(inventory) / self.quantity_scale,
            sku(pipeline) / self.quantity_scale,
            sku(inputs.demand_forecast.mu) / self.quantity_scale,
            sku(inputs.demand_forecast.sigma) / self.quantity_scale,
            static_sku(costs.holding),
            static_sku(costs.lost_sales_penalty),
            broadcast_route(inputs.lead_time_forecast.mu),
            broadcast_route(inputs.lead_time_forecast.sigma),
            costs.fixed_order.view(1, 1, -1).expand(batch, self.num_skus, -1),
            static_sku(costs.variable_order),
            static_sku(costs.shipping),
            self.route_metadata.unsqueeze(0).expand(batch, -1, -1),
        ]
        return torch.cat(parts, dim=-1)

    def flat_to_routes(self, actions: Tensor) -> Tensor:
        """Scatter native eligible actions to a masked ``[..., SKU, edge]`` grid."""
        if actions.shape[-1] != self.action_edge.numel():
            raise ValueError("native action width does not match graph")
        routes = actions.new_zeros(*actions.shape[:-1], self.num_skus, self.num_edges)
        routes[..., self.action_sku, self.action_edge] = actions
        return routes

    def routes_to_flat(self, routes: Tensor) -> Tensor:
        return routes[..., self.action_sku, self.action_edge]
