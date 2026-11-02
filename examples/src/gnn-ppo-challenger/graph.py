# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Information-preserving directed residual actor for arbitrary SKU examples."""

from __future__ import annotations

import copy

import torch
from reference.features import Projection
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import MessagePassing


class SumMessages(MessagePassing):
    """Sum independent graph messages with explicit node count."""

    def __init__(self) -> None:
        """Use an additive PyG backend matching the dense incidence product."""
        super().__init__(aggr="add", node_dim=0)

    def forward(
        self, nodes: torch.Tensor, edges: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """Aggregate weighted source features on a disjoint graph union."""
        return self.propagate(
            edges, x=nodes, weight=weights, size=(len(nodes), len(nodes))
        )

    def message(self, x_j: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Scale a sender's hidden state by its semantic route gate."""
        return x_j * weight[:, None]


class DirectedResidual(nn.Module):
    """Separate directed neighbor projections and a self-state residual."""

    def __init__(self) -> None:
        """Construct the fixed width-64 layer."""
        super().__init__()
        self.self_projection = nn.Linear(64, 64)
        self.upstream = nn.Linear(64, 64, bias=False)
        self.downstream = nn.Linear(64, 64, bias=False)

    def forward(
        self, nodes: torch.Tensor, up: torch.Tensor, down: torch.Tensor
    ) -> torch.Tensor:
        """Preserve self state while incorporating both directed neighborhoods."""
        return nodes + F.silu(
            self.self_projection(nodes) + self.upstream(up) + self.downstream(down)
        )


class GraphActor(nn.Module):
    """Two width-64 layers; every sample is an isolated eight-node canonical graph.

    The target projection has two SKU-local suppliers and six decision locations.
    It exposes no other-SKU state. Duplicate SKUs in arbitrary minibatches remain
    distinct graphs. All 635 projected columns have an explicit semantic location.
    """

    def __init__(self, projection: Projection, backend: str = "dense") -> None:
        """Derive feature maps from the verified projection, preserving all fields."""
        super().__init__()
        if backend not in {"dense", "pyg"}:
            raise ValueError("backend must be dense or pyg")
        self.backend = backend
        self.manifest = copy.deepcopy(projection.manifest)
        node_columns: list[list[int]] = [[] for _ in range(8)]
        edge_columns: list[list[int]] = [[] for _ in range(12)]
        node_semantics: list[str] = []
        edge_semantics: list[str] = []
        retailer_positions = [
            2 + projection.nodes.tolist().index(i)
            for i in projection.graph.retailer_indices.tolist()
        ]
        self.locations: list[dict[str, object]] = []
        for field in self.manifest["fields"]:
            name, start, width = field["name"], field["start"], field["width"]
            if width in {1, 4, 6}:
                slot = len(node_semantics)
                node_semantics.append(name)
                positions = (
                    list(range(8))
                    if width == 1
                    else retailer_positions
                    if width == 4
                    else list(range(2, 8))
                )
                for n in range(8):
                    node_columns[n].append(
                        start + (0 if width == 1 else positions.index(n))
                        if n in positions
                        else -1
                    )
                self.locations.append(
                    {**field, "view": "node", "channel": slot, "positions": positions}
                )
            else:
                if width % 12:
                    raise ValueError(f"Unmapped field {name}: {width}")
                channels = width // 12
                slot = len(edge_semantics)
                edge_semantics.extend([f"{name}:{i}" for i in range(channels)])
                for r in range(12):
                    edge_columns[r].extend(
                        range(start + r * channels, start + (r + 1) * channels)
                    )
                self.locations.append(
                    {
                        **field,
                        "view": "edge",
                        "channel_start": slot,
                        "channels": channels,
                    }
                )
        self.register_buffer("node_columns", torch.tensor(node_columns))
        self.register_buffer("edge_columns", torch.tensor(edge_columns))
        self.register_buffer("center", torch.zeros(635))
        self.register_buffer("scale", torch.ones(635))
        self.source_column = next(
            f["start"]
            for f in self.manifest["fields"]
            if f["name"] == "canonical_source"
        )
        self.eligibility_column = next(
            f["start"] for f in self.manifest["fields"] if f["name"] == "eligibility"
        )
        self.priority_channel = edge_semantics.index("route_rank:0")
        self.register_buffer("destination", torch.arange(6).repeat_interleave(2) + 2)
        self.node_projection = nn.Linear(len(node_semantics) + 3, 64)
        self.edge_projection = nn.Linear(len(edge_semantics), 64)
        self.message_gate = nn.Linear(len(edge_semantics), 1)
        self.layers = nn.ModuleList([DirectedResidual(), DirectedResidual()])
        self.decoder = nn.Sequential(nn.Linear(192, 64), nn.SiLU())
        self.gates = nn.Linear(64, 1)
        self.quantities = nn.Linear(64, 1)
        self.messages = SumMessages()
        with torch.no_grad():
            self.message_gate.weight.zero_()
            self.message_gate.weight[0, self.priority_channel] = -8.0
            self.message_gate.bias.fill_(12.0)
        self.manifest["graph_view_version"] = 1
        self.manifest["column_locations"] = self.locations
        self.manifest["node_semantics"] = node_semantics
        self.manifest["edge_semantics"] = edge_semantics
        self.manifest["added_node_channels"] = [
            "supplier",
            "retailer",
            "canonical_rank_div_7",
        ]
        covered = sorted(
            i
            for f in self.locations
            for i in range(f["start"], f["start"] + f["width"])
        )
        if covered != list(range(635)):
            raise ValueError("Every original field must be mapped exactly once")

    @torch.no_grad()
    def fit_normalization(self, x: torch.Tensor) -> None:
        """Fit shared semantic statistics on training features only, then freeze.

        Indicators, ranks, roles and connectivity keep their original values.
        PMF probabilities and support are not centered. Continuous semantics pool
        samples and positions, retaining within-field route distinctions.
        """
        for field in self.manifest["fields"]:
            name = field["name"]
            if any(
                word in name
                for word in (
                    "finite",
                    "role",
                    "canonical",
                    "rank",
                    "eligibility",
                    "mask",
                    "present",
                    "unlimited",
                    "pmf",
                )
            ):
                continue
            section = slice(field["start"], field["start"] + field["width"])
            values = x[..., section].double()
            self.center[section] = values.mean().float()
            standard_deviation = values.std(unbiased=False).float()
            self.scale[section] = torch.where(
                standard_deviation > 1e-5, standard_deviation, 1.0
            )

    def _view(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return node/edge features, canonical sources, and native eligibility."""
        flat = x.reshape(-1, 635)
        source = (
            (flat[:, self.source_column : self.source_column + 12] * 7).round().long()
        )
        mask = flat[:, self.eligibility_column : self.eligibility_column + 12]
        normalized = (flat - self.center) / self.scale
        nodes = normalized[:, self.node_columns.clamp_min(0)] * (self.node_columns >= 0)
        rank = torch.arange(8, device=x.device)
        roles = torch.stack((rank < 2, rank >= 4, rank / 7), -1).to(x.dtype)
        nodes = torch.cat((nodes, roles[None].expand(len(flat), -1, -1)), -1)
        return nodes, normalized[:, self.edge_columns], source, mask

    def _aggregate(
        self,
        nodes: torch.Tensor,
        source: torch.Tensor,
        weights: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute equal-denominator directed means, with no cross-sample edges."""
        src = F.one_hot(source, 8).to(nodes.dtype)
        dst = F.one_hot(self.destination, 8).to(nodes.dtype).expand(len(nodes), -1, -1)
        incoming = (dst * mask[..., None]).sum(1).clamp_min(1)[..., None]
        outgoing = (src * mask[..., None]).sum(1).clamp_min(1)[..., None]
        if self.backend == "dense":
            adjacency = dst.transpose(1, 2) @ (src * weights[..., None])
            return (adjacency @ nodes) / incoming, (
                adjacency.transpose(1, 2) @ nodes
            ) / outgoing
        offsets = torch.arange(len(nodes), device=nodes.device)[:, None] * 8
        edges = torch.stack(
            ((source + offsets).flatten(), (self.destination + offsets).flatten())
        )
        flat = nodes.flatten(0, 1)
        up = self.messages(flat, edges, weights.flatten()).reshape_as(nodes)
        down = self.messages(flat, edges.flip(0), weights.flatten()).reshape_as(nodes)
        return up / incoming, down / outgoing

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode twelve eligible routes from [...,635], independently per sample."""
        raw_nodes, edges, source, mask = self._view(x)
        nodes = F.silu(self.node_projection(raw_nodes))
        weights = 2 * self.message_gate(edges).sigmoid().squeeze(-1) * mask
        for layer in self.layers:
            nodes = layer(nodes, *self._aggregate(nodes, source, weights, mask))
        sender = nodes.gather(1, source[..., None].expand(-1, -1, 64))
        destination = nodes[:, self.destination]
        decoded = self.decoder(
            torch.cat((sender, destination, F.silu(self.edge_projection(edges))), -1)
        )
        logits = self.gates(decoded).squeeze(-1)
        logits = torch.where(mask.bool(), logits, torch.full_like(logits, -80))
        shape = (*x.shape[:-1], 12)
        return logits.reshape(shape), self.quantities(decoded).squeeze(-1).reshape(
            shape
        )
