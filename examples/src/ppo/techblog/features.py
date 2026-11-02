# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Original 635 features, frozen affine normalization, and imitation actor.

The projection is intentionally restricted to the uploaded ten-node scenario.
Dynamic features expose on-hand and aggregate inbound units for each SKU.
All arithmetic and feature ordering follow the uploaded implementation.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from inventory_lab.config.scenario import ScenarioComponents
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.state import SimState
from torch import nn
from torch.nn import functional as F


def state_for(c: ScenarioComponents, b: int) -> SimState:
    """Create native initial inventory and resolve observable policy inputs."""
    s = SimState.zeros(
        b,
        c.graph,
        c.lead_time_module.L_max,
        c.graph.device,
        initial_inventory_template=c.initial_inventory_template,
    )
    resolve_policy_inputs(
        s, c.graph, c.demand_sampler, c.lead_time_module, c.cost_module
    )
    return s


class Projection(nn.Module):
    """Trusted projection alone sees raw state; downstream actor sees allocated features."""

    def __init__(self, c: ScenarioComponents) -> None:
        """Construct the original fixed 635-feature and 24,000-action geometry."""
        super().__init__()
        g = c.graph
        self.graph = g
        nodes = [i for i in range(g.num_nodes) if not bool(g.supplier_mask[i])]
        nodes.sort(
            key=lambda i: (
                0 if not bool(g.retailer_mask[i]) else 1,
                g.node_idx_to_name[i],
            )
        )
        if not (len(nodes) == 6 and g.num_skus == 2000 and (g.num_actions == 24000)):
            raise RuntimeError(
                "Invariant failed: len(nodes) == 6 and g.num_skus == 2000 and (g.num_actions == 24000)"
            )
        edge = g.action_edge.cpu().tolist()
        sku = g.action_sku.cpu().tolist()
        dst = g.edge_dst.cpu().tolist()
        pri = g.edge_priority.cpu().tolist()
        src = g.edge_src.cpu().tolist()
        mapping = []
        for k in range(g.num_skus):
            a = [i for i in range(g.num_actions) if sku[i] == k]
            a.sort(key=lambda i: (nodes.index(dst[edge[i]]), pri[edge[i]], edge[i]))
            if not (
                len(a) == 12
                and all(
                    (
                        dst[edge[a[2 * j]]] == nodes[j]
                        and dst[edge[a[2 * j + 1]]] == nodes[j]
                        for j in range(6)
                    )
                )
            ):
                raise RuntimeError(
                    "Invariant failed: len(a) == 12 and all((dst[edge[a[2 * j]]] == nodes[j] and dst[edge[a[2 * j + 1]]] == nodes[j] for j in range(6)))"
                )
            mapping.append(a)
        self.register_buffer("nodes", torch.tensor(nodes, device=g.device))
        self.register_buffer("mapping", torch.tensor(mapping, device=g.device))
        self.register_buffer("inverse", torch.argsort(self.mapping.flatten()))
        if not torch.equal(
            self.mapping.flatten().sort().values, torch.arange(24000, device=g.device)
        ):
            raise RuntimeError(
                "Invariant failed: torch.equal(self.mapping.flatten().sort().values, torch.arange(24000, device=g.device))"
            )
        routes = g.action_edge[self.mapping]
        ks = torch.arange(2000, device=g.device)[:, None]
        self.register_buffer("routes", routes)
        mu = c.demand_sampler.mu.T
        sig = c.demand_sampler.sigma.T
        self.register_buffer("q_scale", mu.sum(1).clamp_min(1))
        q = self.q_scale[:, None]
        fields = []
        vals = []

        def add(
            name: str, v: torch.Tensor, unit: str, transform: str = "identity"
        ) -> None:
            """Append one original static feature block and record its exact column offsets."""
            v = v.float().reshape(2000, -1)
            start = 12 + sum((t.shape[1] for t in vals))
            fields.append(
                {
                    "name": name,
                    "start": start,
                    "width": v.shape[1],
                    "units": unit,
                    "transform": transform,
                }
            )
            vals.append(v)

        add("quantity_scale", q.log(), "units", "log(q_scale / 1 unit)")
        add("demand_mean", mu / q, "units/day", "mu/q_scale")
        add("demand_sigma", sig / q, "units/day", "sigma/q_scale")
        add("absolute_demand_mean", mu.log1p(), "units/day", "log1p(mu / 1 unit/day)")
        add("lead_mean", c.lead_time_module.mu_e[routes] / 14, "days", "/14 days")
        add("lead_sigma", c.lead_time_module.sigma_e[routes] / 14, "days", "/14 days")
        cfg = c.scenario.lead_time
        names = {v: k for k, v in g.edge_id_to_idx.items()}
        lanes = ["INBOUND", "DELIVERY", "TRANSFER"]
        pmf = torch.zeros(g.num_edges, 14, device=g.device)
        for e in range(g.num_edges):
            p = cfg.edge_overrides.get(
                names[e], cfg.edge_groups[lanes[int(g.lane_types[e])]]
            ).probabilities
            for day, prob in p.items():
                pmf[e, day - 1] = prob
        add("lead_pmf_days_1_to_14", pmf[routes], "probability")
        add("lead_support_mask_days_1_to_14", pmf[routes] > 0, "boolean")
        costs = c.cost_module.default_parameters
        add(
            "holding",
            costs.holding[self.nodes].T.log1p(),
            "CU/unit/day",
            "log1p(cost / 1 CU/unit/day)",
        )
        add(
            "lost_sales_penalty",
            costs.lost_sales_penalty.T.log1p(),
            "CU/unit",
            "log1p(cost / 1 CU/unit)",
        )
        for name in ["fixed_order", "variable_order", "shipping"]:
            v = getattr(costs, name)
            v = v[routes] if v.ndim == 1 else v[routes, ks]
            add(
                name,
                v.log1p(),
                "CU/order" if name == "fixed_order" else "CU/unit",
                "log1p(cost/reference=1)",
            )
        add(
            "graph_transport",
            g.edge_costs[routes, ks].log1p(),
            "CU/unit",
            "log1p(cost/reference=1)",
        )
        add(
            "graph_fixed_shipping",
            g.edge_fixed_costs[routes].log1p(),
            "CU/shipment",
            "log1p(cost/reference=1)",
        )
        canonical = []
        for k in range(2000):
            suppliers = []
            for a in mapping[k]:
                source = src[edge[a]]
                if source not in nodes and source not in suppliers:
                    suppliers.append(source)
            if not len(suppliers) == 2:
                raise RuntimeError("Invariant failed: len(suppliers) == 2")
            canonical.append(
                [
                    suppliers.index(src[edge[a]])
                    if src[edge[a]] in suppliers
                    else nodes.index(src[edge[a]]) + 2
                    for a in mapping[k]
                ]
            )
        add(
            "canonical_source",
            torch.tensor(canonical, device=g.device) / 7,
            "role index",
            "0,1 suppliers ranked; 2..7 permitted location indices, divided by 7",
        )
        add(
            "canonical_destination",
            torch.arange(6, device=g.device).repeat_interleave(2).expand(2000, -1) / 5,
            "role index",
            "destination index /5",
        )
        add(
            "source_role",
            g.node_types[g.edge_src[routes]] / 3,
            "enum",
            "native node type /3",
        )
        add(
            "destination_role",
            g.node_types[g.edge_dst[routes]] / 3,
            "enum",
            "native node type /3",
        )
        add("route_rank", g.edge_priority[routes], "rank")
        add("lane_role", g.lane_types[routes], "enum")
        add("eligibility", torch.ones_like(routes), "boolean")
        for name, v in [
            ("quantity_min", g.edge_ship_bounds[routes, 0]),
            ("quantity_max", g.edge_ship_bounds[routes, 1]),
            ("supplier_cap", g.supplier_out_cap[g.edge_src[routes]]),
        ]:
            finite = torch.isfinite(v)
            add(
                name,
                torch.where(finite, v, 0) / q,
                "units",
                "finite quantity /q_scale; 0 if unbounded",
            )
            add(name + "_finite", finite, "boolean")
        if not g.capacity_pools.pool_daily_cap.numel() == 0:
            raise RuntimeError(
                "New capacity schedule requires explicit static projection version"
            )
        add(
            "capacity_pool_present",
            g.capacity_pools.edge_pool_idx[routes] >= 0,
            "boolean",
        )
        add("unlimited_supplier", g.supplier_mask[g.edge_src[routes]], "boolean")
        self.register_buffer("static", torch.cat(vals, 1))
        self.manifest = {
            "version": 1,
            "F": 12 + self.static.shape[1],
            "fields": [
                {
                    "name": "on_hand",
                    "start": 0,
                    "width": 6,
                    "units": "units",
                    "transform": "/q_scale",
                    "order": [g.node_idx_to_name[i] for i in nodes],
                },
                {
                    "name": "total_inbound",
                    "start": 6,
                    "width": 6,
                    "units": "units",
                    "transform": "sum ALL buckets then ALL inbound lanes by destination; /q_scale",
                },
            ]
            + fields,
            "route_order": "two routes per location in location order, primary then alternate",
            "pmf_support_days": list(range(1, 15)),
            "pmf_definition": "configured new-shipment distribution, zeros retained, support mask p>0",
            "moment_definition": "Inventory Lab configured float32 categorical actual mean and standard deviation",
            "demand_contract": "configured ForecastMoments(mu,sigma); negative binomial, no other distribution parameters exposed by contract",
            "static_capacity": "no capacity pools; static supplier caps and route bounds included",
            "normalization": "reversible fixed scaling followed by training-only frozen affine mean/std; constant-feature std=1",
            "critic": {
                "status": "absent",
                "interface_version": 1,
                "input": "same projected [B,2000,F]",
                "future_output": "[B]",
                "aggregation": "not selected",
            },
            "forbidden": "no clocks, counters, sampled leads, pipeline buckets/lanes, history, IDs, future draws or other-SKU dynamic information",
        }

    def totals(self, s: SimState) -> torch.Tensor:
        """Sum every inbound pipeline lane and bucket by destination; return [B,N,K]."""
        inbound = torch.zeros_like(s.inventory)
        inbound.scatter_add_(
            1,
            self.graph.edge_dst[None, :, None].expand(s.inventory.shape[0], -1, 2000),
            s.pipeline.sum(-1),
        )
        return inbound

    def dynamic(self, s: SimState) -> torch.Tensor:
        """Return unscaled [B,2000,12] on-hand and aggregate inbound quantities."""
        inbound = self.totals(s)
        return torch.cat(
            [
                s.inventory[:, self.nodes].transpose(1, 2),
                inbound[:, self.nodes].transpose(1, 2),
            ],
            -1,
        ).contiguous()

    def features(
        self, dynamic: torch.Tensor, sku_idx: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Append fixed scenario features to full or independently sampled SKU rows."""
        if sku_idx is None:
            return torch.cat(
                [
                    dynamic / self.q_scale[None, :, None],
                    self.static[None].expand(dynamic.shape[0], -1, -1),
                ],
                -1,
            )
        return torch.cat(
            [dynamic / self.q_scale[sku_idx, None], self.static[sku_idx]], -1
        )

    def forward(self, s: SimState) -> torch.Tensor:
        """Project native state into [B,2000,635] permitted actor/critic inputs."""
        return self.features(self.dynamic(s))

    def native(self, q: torch.Tensor) -> torch.Tensor:
        """Map canonical [B,2000,12] requests bijectively into native actions."""
        return q.flatten(1)[:, self.inverse]

    def canonical(self, a: torch.Tensor) -> torch.Tensor:
        """Map [B,24000] native actions back to canonical per-SKU route order."""
        return a[:, self.mapping]

    def isolated(
        self, s: SimState, rule: Callable[[SimState], torch.Tensor]
    ) -> torch.Tensor:
        """Expose aggregate inbound stock to the original teacher diagnostic."""
        t = state_for_from_graph(s, self.graph)
        t.inventory.copy_(s.inventory)
        totals = self.totals(s)
        for node in self.nodes.tolist():
            e = int(self.graph.inbound_edges[node][0])
            t.pipeline[:, e, :, 0] = totals[:, node]
        t.policy_inputs = s.policy_inputs
        return rule(t)


def state_for_from_graph(s: SimState, g: CompiledGraph) -> SimState:
    """Allocate an empty native state matching an existing state and graph."""
    return SimState.zeros(s.inventory.shape[0], g, s.pipeline.shape[-1], g.device)


class Actor(nn.Module):
    """Original shared per-SKU imitation actor."""

    def __init__(self, f: int, device: str | torch.device = "cpu") -> None:
        """Build the original shared MLP; preserve state dictionary tensor names."""
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(f, 256, device=device),
            nn.SiLU(),
            nn.Linear(256, 256, device=device),
            nn.SiLU(),
        )
        self.gates = nn.Linear(256, 12, device=device)
        self.quantities = nn.Linear(256, 12, device=device)
        self.register_buffer("sigma", torch.tensor(0.1, device=device))
        self.register_buffer("center", torch.zeros(f, device=device))
        self.register_buffer("scale", torch.ones(f, device=device))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return gate logits and log-quantity locations for [...,635] features."""
        h = self.trunk((x - self.center) / self.scale)
        return (self.gates(h), self.quantities(h))

    def decode(
        self, z: torch.Tensor, mu: torch.Tensor, q_scale: torch.Tensor
    ) -> torch.Tensor:
        """Return original deterministic imitation requests in physical units."""
        return torch.where(z >= 0, mu.exp() * q_scale, 0.0)

    def log_prob(
        self,
        z: torch.Tensor,
        mu: torch.Tensor,
        request: torch.Tensor,
        q_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Return per-route gated LogNormal physical-unit density terms."""
        positive = request > 0
        safe = torch.where(positive, request / q_scale, 1.0)
        nll = (
            (safe.log() - mu).square() / (2 * self.sigma.square())
            + safe.log()
            + q_scale.log()
            + self.sigma.log()
            + 0.5 * torch.log(torch.tensor(2 * torch.pi, device=z.device))
        )
        return -F.binary_cross_entropy_with_logits(
            z, positive.float(), reduction="none"
        ) - torch.where(positive, nll, 0.0)


class Policy:
    """Deterministic pristine imitation policy."""

    def __init__(self, p: Projection, a: Actor) -> None:
        """Bind the frozen original imitation projection and actor."""
        self.projection = p
        self.actor = a
        self.graph = p.graph

    @torch.no_grad()
    def __call__(self, s: SimState) -> torch.Tensor:
        """Decode a native state into deterministic eligible shipment requests."""
        x = self.projection(s)
        z, mu = self.actor(x)
        return self.projection.native(
            self.actor.decode(z, mu, self.projection.q_scale[None, :, None])
        )
