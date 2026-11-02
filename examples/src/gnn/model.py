# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Directed, SKU-masked graph actor with the parent's unchanged MLP critic."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.nn import MessagePassing

from common.gated_mlp_policy.model import GatedActorCritic

GRAPH_FEATURE_SCHEMA = "normalized_parent_v1_nodes11_routes7"
SHARED_FEATURE_SCHEMA = "training_feature_type_v1_nodes11_routes7"
SEMANTIC_FEATURE_SCHEMA = "training_semantic_v2_nodes11_routes7"


def shared_feature_statistics(
    mean: Tensor, std: Tensor, block_sizes: Sequence[int]
) -> tuple[Tensor, Tensor]:
    """Pool frozen position statistics within each semantic feature type.

    The parent's constant-column standard deviation of one remains a variance
    floor. This is a specified pooling rule, not a refit on deployment data.
    Centered FP64 arithmetic avoids cancellation for large static costs.
    """
    means, scales = [], []
    for block_mean, block_std in zip(mean.split(block_sizes), std.split(block_sizes)):
        values, deviations = block_mean.double(), block_std.double()
        center = values.mean()
        variance = deviations.square().mean() + (values - center).square().mean()
        means.append(center.expand_as(block_mean).to(mean.dtype))
        scales.append(variance.sqrt().expand_as(block_std).to(std.dtype))
    return torch.cat(means), torch.cat(scales)


def semantic_feature_statistics(
    mean: Tensor, variance: Tensor, block_sizes: Sequence[int]
) -> tuple[Tensor, Tensor]:
    """Pool raw training population moments, retaining priority and binary masks.

    Each continuous semantic field shares one center and scale across physical
    positions. Constant columns contribute their actual zero variance, before
    the MLP's fallback standard deviation of one. A wholly constant field uses
    scale one. Endpoint identifiers are discarded by GraphFeatureView; priority
    remains the native ordinal value and eligibility remains exactly zero/one.
    """
    means, scales = [], []
    for index, (block_mean, block_variance) in enumerate(
        zip(mean.split(block_sizes), variance.split(block_sizes))
    ):
        if index >= 11:
            means.append(torch.zeros_like(block_mean))
            scales.append(torch.ones_like(block_mean))
            continue
        values = block_mean.double()
        center = values.mean()
        pooled_variance = (
            block_variance.double().mean() + (values - center).square().mean()
        )
        scale = pooled_variance.clamp_min(0).sqrt()
        scale = torch.where(scale > 1e-8, scale, torch.ones_like(scale))
        means.append(center.expand_as(block_mean).to(mean.dtype))
        scales.append(scale.expand_as(block_mean).to(mean.dtype))
    return torch.cat(means), torch.cat(scales)


class MeanMessages(MessagePassing):
    """One shared disconnected SKU graph; the leading batch axis stays separate."""

    def __init__(self) -> None:
        """Configure mean aggregation along the graph node axis."""
        super().__init__(aggr="mean", node_dim=-2)

    def forward(
        self, features: Tensor, edge_index: Tensor, edge_weight: Tensor | None = None
    ) -> Tensor:
        """Aggregate directed neighbors, optionally multiplying each edge message."""
        return self.propagate(
            edge_index,
            x=features,
            edge_weight=edge_weight,
            size=(features.size(-2),) * 2,
        )

    def message(self, x_j: Tensor, edge_weight: Tensor | None) -> Tensor:
        """Apply the shared scalar route weight to each source-node message."""
        return x_j if edge_weight is None else x_j * edge_weight


class GraphFeatureView(nn.Module):
    """Reshape frozen parent features, dropping numeric endpoint identifiers.

    Normalization occurs BEFORE this view. Retailer-only forecast and lost-sales
    fields are mapped through native retailer indices. Zeros for missing fields
    are distinguished by explicit masks; roles carry no numeric node identity.
    """

    def __init__(self, graph: Any) -> None:
        """Store native feature block sizes, retailer positions and explicit role masks."""
        super().__init__()
        self.num_nodes = int(graph.num_nodes)
        self.num_edges = int(graph.num_edges)
        self.num_skus = int(graph.num_skus)
        self.num_retailers = int(graph.retailer_indices.numel())
        n, r, e = self.num_nodes, self.num_retailers, self.num_edges
        self.block_sizes = (n, n, r, r, n, r, e, e, e, e, e, e, e, e, e)
        self.register_buffer("retailer_indices", graph.retailer_indices.clone())
        supplier, retailer = graph.supplier_mask.bool(), graph.retailer_mask.bool()
        roles = torch.stack(
            (supplier, retailer, ~supplier & ~retailer, retailer, retailer), dim=-1
        ).float()
        self.register_buffer("roles", roles)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """Return node11 and route7 tensors from normalized per-SKU observations."""
        n = self.num_nodes
        blocks = features.split(self.block_sizes, -1)

        def at_retailers(values: Tensor) -> Tensor:
            """Place retailer-only values at their native node positions."""
            result = values.new_zeros(*values.shape[:-1], n)
            return result.index_copy(-1, self.retailer_indices, values)

        node = torch.stack(
            (
                blocks[0],
                blocks[1],
                at_retailers(blocks[2]),
                at_retailers(blocks[3]),
                blocks[4],
                at_retailers(blocks[5]),
            ),
            dim=-1,
        )
        roles = self.roles.expand(*features.shape[:-1], n, -1)
        route = torch.stack((*blocks[6:11], blocks[13], blocks[14]), dim=-1)
        return torch.cat((node, roles), dim=-1), route


class DirectedLayer(nn.Module):
    """Combine self, upstream and downstream states with separate projections."""

    def __init__(self, input_width: int, output_width: int) -> None:
        """Create the three relation projections at the requested hidden widths."""
        super().__init__()
        self.self_projection = nn.Linear(input_width, output_width)
        self.upstream_projection = nn.Linear(input_width, output_width, bias=False)
        self.downstream_projection = nn.Linear(input_width, output_width, bias=False)

    def forward(self, nodes: Tensor, upstream: Tensor, downstream: Tensor) -> Tensor:
        """Apply directed projections and a shared SiLU activation."""
        return F.silu(
            self.self_projection(nodes)
            + self.upstream_projection(upstream)
            + self.downstream_projection(downstream)
        )


class GraphActor(nn.Module):
    """Two relation means plus self, then a shared decoder for physical routes.

    Reverse messages exchange information only. No reverse shipment or new action
    is introduced. Both backends return zero neighbor aggregates at isolated nodes.
    The PyG index offsets separate SKUs, and its leading tensor axis separates
    environments without rebuilding adjacency during collection or minibatching.
    """

    def __init__(
        self,
        graph: Any,
        hidden_sizes: Sequence[int],
        *,
        backend: str = "pyg",
        message_aggregation: str = "mean",
    ) -> None:
        """Build SKU-isolated graph buffers and newly initialized route-decoder weights."""
        super().__init__()
        if backend not in ("pyg", "reference"):
            raise ValueError("This actor implements the pyg and reference backends")
        if not hidden_sizes or any(width <= 0 for width in hidden_sizes):
            raise ValueError("Graph hidden widths must be positive")
        self.backend = backend
        if message_aggregation not in ("mean", "edge_gated_mean"):
            raise ValueError("Unknown graph message aggregation")
        self.message_aggregation = message_aggregation
        self.num_nodes, self.num_skus = int(graph.num_nodes), int(graph.num_skus)
        self.view = GraphFeatureView(graph)
        self.register_buffer("edge_src", graph.edge_src.clone())
        self.register_buffer("edge_dst", graph.edge_dst.clone())
        self.register_buffer("edge_sku_mask", graph.edge_sku_mask.clone())
        sku, edge = graph.edge_sku_mask.T.nonzero(as_tuple=True)
        source = sku * self.num_nodes + graph.edge_src[edge]
        target = sku * self.num_nodes + graph.edge_dst[edge]
        self.register_buffer("message_edges", torch.stack((source, target)))
        self.register_buffer("reverse_message_edges", torch.stack((target, source)))
        if message_aggregation == "edge_gated_mean":
            self.register_buffer("message_sku", sku)
            self.register_buffer("message_route", edge)
            # A shared semantic edge gate distinguishes each node's neighboring
            # routes. No endpoint identifier or teacher decision enters this gate.
            self.message_gate = nn.Linear(7, 1)
        adjacency = torch.zeros(
            self.num_skus, self.num_nodes, self.num_nodes, device=graph.device
        )
        adjacency.index_put_(
            (sku, graph.edge_dst[edge], graph.edge_src[edge]),
            torch.ones_like(sku, dtype=torch.float32),
            accumulate=True,
        )
        reverse = adjacency.transpose(-1, -2)
        if message_aggregation == "edge_gated_mean":
            self.register_buffer(
                "incoming_degree", adjacency.sum(-1, keepdim=True).clamp_min(1)
            )
            self.register_buffer(
                "outgoing_degree", reverse.sum(-1, keepdim=True).clamp_min(1)
            )
        self.register_buffer(
            "upstream_mean", adjacency / adjacency.sum(-1, keepdim=True).clamp_min(1)
        )
        self.register_buffer(
            "downstream_mean", reverse / reverse.sum(-1, keepdim=True).clamp_min(1)
        )
        self.messages = MeanMessages()
        self.node_projection = nn.Linear(11, hidden_sizes[0])
        self.route_projection = nn.Linear(7, hidden_sizes[-1])
        widths = (hidden_sizes[0], *hidden_sizes)
        self.layers = nn.ModuleList(
            DirectedLayer(before, after) for before, after in zip(widths, widths[1:])
        )
        self.decoder = nn.Sequential(
            nn.Linear(3 * hidden_sizes[-1], hidden_sizes[-1]), nn.SiLU()
        )
        self.gate_head = nn.Linear(hidden_sizes[-1], 1)
        self.quantity_head = nn.Linear(hidden_sizes[-1], 1)
        self.unsupported_quantity_head = nn.Linear(hidden_sizes[-1], 1)
        nn.init.zeros_(self.unsupported_quantity_head.weight)
        nn.init.zeros_(self.unsupported_quantity_head.bias)

    def aggregate(
        self, nodes: Tensor, route_weights: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Return eligible upstream/downstream means for either supported backend."""
        if self.backend == "reference":
            if route_weights is not None:
                values = route_weights.squeeze(-1) * self.edge_sku_mask.T
                adjacency = nodes.new_zeros(*nodes.shape[:-2], self.num_nodes**2)
                positions = self.edge_dst * self.num_nodes + self.edge_src
                adjacency.scatter_add_(-1, positions.expand_as(values), values)
                adjacency = adjacency.unflatten(-1, (self.num_nodes, self.num_nodes))
                return (
                    (adjacency / self.incoming_degree) @ nodes,
                    (adjacency.transpose(-1, -2) / self.outgoing_degree) @ nodes,
                )
            return self.upstream_mean @ nodes, self.downstream_mean @ nodes
        flat = nodes.flatten(-3, -2)
        weights = (
            None
            if route_weights is None
            else route_weights[:, self.message_sku, self.message_route]
        )
        upstream = self.messages(flat, self.message_edges, weights).reshape_as(nodes)
        downstream = self.messages(
            flat, self.reverse_message_edges, weights
        ).reshape_as(nodes)
        return upstream, downstream

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Decode gate and quantity logits for each native route and SKU."""
        if features.ndim != 3 or features.shape[1] != self.num_skus:
            raise ValueError(
                "Graph actor requires [batch, native SKU order, feature] inputs"
            )
        node_features, route_features = self.view(features)
        route_weights = (
            2 * self.message_gate(route_features).sigmoid()
            if self.message_aggregation == "edge_gated_mean"
            else None
        )
        nodes = F.silu(self.node_projection(node_features))
        for layer in self.layers:
            nodes = layer(nodes, *self.aggregate(nodes, route_weights))
        routes = F.silu(self.route_projection(route_features))
        decoded = self.decoder(
            torch.cat(
                (nodes[..., self.edge_src, :], nodes[..., self.edge_dst, :], routes),
                dim=-1,
            )
        )
        return tuple(
            head(decoded).squeeze(-1)
            for head in (
                self.gate_head,
                self.quantity_head,
                self.unsupported_quantity_head,
            )
        )


class GatedGraphActorCritic(GatedActorCritic):
    """Reuse distribution, geometry, feature normalization and the fixed MLP critic."""

    policy_family = "per_sku_gated_gnn"

    def __init__(
        self,
        graph: Any,
        initial_state: Any | None = None,
        *,
        hidden_sizes: Sequence[int] = (128, 128),
        backend: str = "pyg",
        actor_normalization: str = "position",
        message_aggregation: str = "mean",
        **kwargs: Any,
    ) -> None:
        # Construct the parent first so the critic has the parent's initialization
        # under the same model seed. No MLP weights initialize the new graph actor.
        """Initialize a new graph actor while preserving parent critic initialization."""
        super().__init__(graph, initial_state, hidden_sizes=(128, 128), **kwargs)
        self.graph_hidden_sizes = tuple(hidden_sizes)
        if actor_normalization not in ("position", "feature_type", "semantic_v2"):
            raise ValueError("Unknown actor normalization")
        self.actor_normalization = actor_normalization
        self.actor = GraphActor(
            graph,
            hidden_sizes,
            backend=backend,
            message_aggregation=message_aggregation,
        )
        if actor_normalization != "position":
            self.register_buffer(
                "actor_feature_mean", torch.zeros_like(self.encoder.feature_mean)
            )
            self.register_buffer(
                "actor_feature_std", torch.ones_like(self.encoder.feature_std)
            )
        if actor_normalization == "semantic_v2":
            self.register_buffer(
                "actor_feature_population_variance",
                torch.ones_like(self.encoder.feature_std),
            )
        self.to(graph.device)

    def set_normalization(
        self, mean: Tensor, std: Tensor, *, population_variance: Tensor | None = None
    ) -> None:
        """Freeze training statistics under the selected historical or semantic contract."""
        super().set_normalization(mean, std)
        if self.actor_normalization == "feature_type":
            actor_mean, actor_std = shared_feature_statistics(
                mean, std, self.actor.view.block_sizes
            )
            self.actor_feature_mean.copy_(actor_mean)
            self.actor_feature_std.copy_(actor_std)
        elif self.actor_normalization == "semantic_v2":
            variance = (
                std.square() if population_variance is None else population_variance
            )
            if variance.shape != mean.shape or not bool(
                torch.isfinite(variance).all() & (variance >= 0).all()
            ):
                raise ValueError(
                    "Actor population variance must be finite and nonnegative"
                )
            self.actor_feature_population_variance.copy_(variance)
            actor_mean, actor_std = semantic_feature_statistics(
                mean, variance, self.actor.view.block_sizes
            )
            self.actor_feature_mean.copy_(actor_mean)
            self.actor_feature_std.copy_(actor_std)

    def forward(self, raw_features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return route logits and the unchanged MLP critic value from raw features."""
        if self.actor_normalization == "position":
            return super().forward(raw_features)
        gates, supported_quantity, unsupported_residual = self.actor(
            self.actor_features(raw_features)
        )
        quantity = torch.where(
            self.supported_mask,
            supported_quantity,
            self.prior_logits + unsupported_residual,
        )
        value = self.critic(self.encoder(raw_features)).squeeze(-1)
        return gates, quantity, value

    def actor_features(self, raw_features: Tensor) -> Tensor:
        """Apply the actor transform frozen in the portable bundle."""
        if self.actor_normalization == "position":
            return self.encoder(raw_features)
        return (raw_features - self.actor_feature_mean) / self.actor_feature_std
