# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen retailer thresholds and a portable joint upstream MLP policy."""

from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path

import torch
import yaml
from inventory_lab.config.scenario import ScenarioComponents, scenario_components_digest
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.policies import BaselineSSPolicy
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.state import SimState
from pydantic import BaseModel, ConfigDict, Field
from torch import nn
from torch.nn import functional as F


class Thresholds(BaseModel):
    """Four retailer pairs and optional two DC pairs, ordered by native node name."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    retailer_a: list[float] = Field(min_length=4, max_length=4)
    retailer_b: list[float] = Field(min_length=4, max_length=4)
    dc_a: list[float] = Field(
        default_factory=lambda: [1.0, 1.0], min_length=2, max_length=2
    )
    dc_b: list[float] = Field(
        default_factory=lambda: [1.0, 1.0], min_length=2, max_length=2
    )

    def checked(self) -> Thresholds:
        """Reject out-of-domain multipliers at the serialized boundary."""
        if any(not 0.5 <= x <= 3 for x in self.retailer_a + self.dc_a):
            raise ValueError("Reorder multipliers outside [.5,3]")
        if any(not 0.25 <= x <= 2 for x in self.retailer_b + self.dc_b):
            raise ValueError("Gap multipliers outside [.25,2]")
        return self


def nodes_for(graph: CompiledGraph, retailer: bool) -> list[int]:
    """Order role-selected destinations by public native names."""
    return sorted(
        [
            i
            for i in range(graph.num_nodes)
            if not graph.supplier_mask[i] and bool(graph.retailer_mask[i]) == retailer
        ],
        key=lambda i: graph.node_idx_to_name[i],
    )


class FrozenSS(BaselineSSPolicy):
    """Override only dynamic native thresholds; preserve native routes and ordering."""

    def __init__(self, graph: CompiledGraph, config: Thresholds) -> None:
        """Bind immutable node multipliers to native active lines."""
        super().__init__(graph)
        self.config = config.checked()
        a = torch.ones(graph.num_nodes, device=graph.device)
        b = a.clone()
        for retailer, av, bv in [
            (True, config.retailer_a, config.retailer_b),
            (False, config.dc_a, config.dc_b),
        ]:
            nodes = nodes_for(graph, retailer)
            if len(nodes) != len(av):
                raise ValueError("Unexpected destination role count")
            a[nodes] = torch.tensor(av, device=graph.device)
            b[nodes] = torch.tensor(bv, device=graph.device)
        self.a = a[self.active_node_idx]
        self.b = b[self.active_node_idx]

    def compute_reorder_levels(
        self, state: SimState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply ceil(a*s0), ceil(b*Q0) without changing native zero-demand behavior."""
        q0, alpha, gap, reorder, upper = super().compute_reorder_levels(state)
        gap = torch.ceil(gap * self.b)
        reorder = torch.ceil(reorder * self.a)
        return q0, alpha, gap, reorder, reorder + gap


def initial_state(c: ScenarioComponents, batch: int) -> SimState:
    """Create native initial state and its public decision-time policy inputs."""
    state = SimState.zeros(
        batch,
        c.graph,
        c.lead_time_module.L_max,
        c.graph.device,
        initial_inventory_template=c.initial_inventory_template,
    )
    resolve_policy_inputs(
        state, c.graph, c.demand_sampler, c.lead_time_module, c.cost_module
    )
    return state


class Projection(nn.Module):
    """Six-node observable features and role-derived disjoint action ownership."""

    def __init__(self, c: ScenarioComponents, rule: FrozenSS) -> None:
        """Derive eligible per-SKU routes, public forecasts, costs and fixed units."""
        super().__init__()
        self.graph = g = c.graph
        self.scenario_digest = scenario_components_digest(c)
        self.rule = rule
        nodes = nodes_for(g, False) + nodes_for(g, True)
        self.register_buffer("nodes", torch.tensor(nodes, device=g.device))
        upstream = ~g.retailer_mask[g.edge_dst[g.action_edge]]
        downstream = g.retailer_mask[g.edge_dst[g.action_edge]]
        if (upstream & downstream).any() or not (upstream | downstream).all():
            raise ValueError("Action ownership is not disjoint and complete")
        if (int(upstream.sum()), int(downstream.sum())) != (8000, 16000):
            raise ValueError("Unexpected scenario action ownership")
        self.register_buffer("upstream_mask", upstream)
        self.register_buffer("retailer_mask", downstream)
        # The graph action table defines all reachable routes, including alternatives.
        table = []
        all_table = []
        for sku in range(g.num_skus):
            idx = torch.where((g.action_sku == sku) & upstream)[0].tolist()
            idx.sort(
                key=lambda a: (
                    nodes.index(int(g.edge_dst[g.action_edge[a]])),
                    int(g.edge_priority[g.action_edge[a]]),
                    int(g.action_edge[a]),
                )
            )
            if len(idx) != 4:
                raise ValueError("Require four eligible upstream routes per SKU")
            table.append(idx)
            all_idx = torch.where(g.action_sku == sku)[0].tolist()
            all_idx.sort(
                key=lambda a: (
                    nodes.index(int(g.edge_dst[g.action_edge[a]])),
                    int(g.edge_priority[g.action_edge[a]]),
                    int(g.action_edge[a]),
                )
            )
            all_table.append(all_idx)
        self.register_buffer("mapping", torch.tensor(table, device=g.device))
        state = initial_state(c, 1)
        inputs = state.policy_inputs
        if inputs is None:
            raise ValueError("Missing public policy inputs")
        mu = inputs.demand_forecast.mu[0].T
        sigma = inputs.demand_forecast.sigma[0].T
        self.register_buffer("retailer_mean_demand", mu.clone())
        self.register_buffer("q_scale", mu.sum(-1).clamp_min(1))
        q = self.q_scale[:, None]
        routes = g.action_edge[torch.tensor(all_table, device=g.device)]
        skus = torch.arange(g.num_skus, device=g.device)[:, None]
        costs = inputs.costs
        blocks = [
            q.log(),
            mu / q,
            sigma / q,
            mu.log1p(),
            inputs.lead_time_forecast.mu[0, routes] / 14,
            inputs.lead_time_forecast.sigma[0, routes] / 14,
            costs.holding[self.nodes].T.log1p(),
            costs.lost_sales_penalty.T.log1p(),
        ]
        for name in ("fixed_order", "variable_order", "shipping"):
            value = getattr(costs, name)
            blocks.append(
                (value[routes] if value.ndim == 1 else value[routes, skus]).log1p()
            )
        blocks.extend(
            [
                g.node_types[g.edge_src[routes]].float() / 3,
                g.node_types[g.edge_dst[routes]].float() / 3,
                g.edge_priority[routes].float(),
                torch.ones_like(routes).float(),
            ]
        )
        self.register_buffer("static", torch.cat(blocks, -1))
        self.features_count = 24 + self.static.shape[-1]
        self.retailer_lines = []
        for node in nodes_for(g, True):
            indices = torch.where(rule.active_node_idx == node)[0]
            indices = indices[torch.argsort(rule.active_sku_idx[indices])]
            if indices.numel() != g.num_skus:
                raise ValueError("Missing retailer primary line")
            self.retailer_lines.append(indices)

    def dynamic(self, state: SimState, requests: torch.Tensor) -> torch.Tensor:
        """Return [B,K,24]: stock, aggregate inbound, retailer s/Q/requests only."""
        g = self.graph
        inbound = torch.zeros_like(state.inventory)
        inbound.scatter_add_(
            1,
            g.edge_dst[None, :, None].expand(state.inventory.shape[0], -1, g.num_skus),
            state.pipeline.sum(-1),
        )
        _, _, gap, reorder, _ = self.rule.compute_reorder_levels(state)
        columns = [
            state.inventory[:, self.nodes].transpose(1, 2),
            inbound[:, self.nodes].transpose(1, 2),
        ]
        for values in (reorder, gap):
            columns.append(
                torch.stack([values[:, ix] for ix in self.retailer_lines], -1)
            )
        columns.append(
            torch.stack(
                [
                    requests[:, self.rule.active_action_idx[ix]]
                    for ix in self.retailer_lines
                ],
                -1,
            )
        )
        scaled = torch.cat(columns, -1) / self.q_scale[None, :, None]
        return scaled.sign() * scaled.abs().log1p()

    def features(
        self, dynamic: torch.Tensor, sku: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Append fixed published features to full batches or sampled SKU rows."""
        static = (
            self.static[None].expand(dynamic.shape[0], -1, -1)
            if sku is None
            else self.static[sku]
        )
        return torch.cat([dynamic, static], -1)

    def compose(
        self, retailer_requests: torch.Tensor, upstream: torch.Tensor
    ) -> torch.Tensor:
        """Replace only supplier-to-DC entries in same-state native requests."""
        action = retailer_requests.clone()
        action[:, self.mapping] = upstream
        return action


class Actor(nn.Module):
    """Parameter-shared joint four-route gated LogNormal MLP."""

    def __init__(self, features: int) -> None:
        """Create an unconstrained quantity location and smoothly bounded spread."""
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(features, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU()
        )
        self.gates = nn.Linear(256, 4)
        self.quantities = nn.Linear(256, 4)
        fraction = (math.log(0.1) - math.log(0.05)) / (math.log(0.30) - math.log(0.05))
        self.rho = nn.Parameter(torch.full((4,), math.log(fraction / (1 - fraction))))

    def bind_reference(self, projection: Projection) -> None:
        """Freeze this attempt's native clone and calibrate primary-network priors."""
        self.reference_trunk = copy.deepcopy(self.trunk).requires_grad_(False)
        self.reference_gates = copy.deepcopy(self.gates).requires_grad_(False)
        self.register_buffer("reference_rho", self.rho.detach().clone())
        self.reference_quantities = copy.deepcopy(self.quantities).requires_grad_(False)
        g = projection.graph
        # Forecast columns are the original public retailer demand divided by scale.
        retailer_mu = projection.retailer_mean_demand
        retailers = g.retailer_indices.tolist()
        priors = []
        for node in nodes_for(g, False):
            lines = projection.rule.active_node_idx
            edge = g.action_edge[projection.rule.active_action_idx]
            destinations = sorted(
                set(
                    g.edge_dst[
                        edge[(g.edge_src[edge] == node) & g.retailer_mask[lines]]
                    ].tolist()
                )
            )
            if not destinations:
                raise ValueError("DC has no primary downstream demand")
            demand = retailer_mu[:, [retailers.index(d) for d in destinations]].sum(-1)
            priors.extend([torch.maximum(torch.ones_like(demand), 0.25 * demand)] * 2)
        self.register_buffer("prior", torch.stack(priors, -1))
        self.register_buffer("scale", projection.q_scale[:, None].clone())
        self.register_buffer(
            "alternate", torch.tensor([False, True, False, True], device=g.device)
        )

    def forward(
        self, x: torch.Tensor, sku: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return route logits, normalized log-quantity location and spread."""
        if not torch.isfinite(x).all():
            raise FloatingPointError("Nonfinite policy observation")
        h = self.trunk(x)
        raw = self.quantities(h)
        z = self.gates(h)
        mu = raw
        if hasattr(self, "reference_trunk"):
            with torch.no_grad():
                reference = self.reference_quantities(self.reference_trunk(x))
            prior = self.prior if sku is None else self.prior[sku]
            scale = self.scale if sku is None else self.scale[sku]
            bounded = (prior / scale).log() + math.log(4) * torch.tanh(
                (raw - reference) / math.log(4)
            )
            mu = torch.where(self.alternate, bounded, raw)
        if not all(torch.isfinite(v).all() for v in (z, raw, mu)):
            raise FloatingPointError("Nonfinite raw or effective actor output")
        sigma = (
            math.log(0.05) + (math.log(0.30) - math.log(0.05)) * self.rho.sigmoid()
        ).exp()
        return z, mu, sigma

    @staticmethod
    def likelihood(
        gate: torch.Tensor,
        u: torch.Tensor,
        z: torch.Tensor,
        mu: torch.Tensor,
        sd: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        """Sum four Bernoulli and active physical-unit LogNormal density terms."""
        density = (
            -0.5 * ((u - mu) / sd).square()
            - sd.log()
            - 0.5 * math.log(2 * math.pi)
            - u
            - scale.log()
        )
        return (
            -F.binary_cross_entropy_with_logits(z, gate.float(), reduction="none")
            + torch.where(gate, density, 0.0)
        ).sum(-1)

    def sample(
        self, x: torch.Tensor, scale: torch.Tensor, rng: torch.Generator
    ) -> tuple[torch.Tensor, ...]:
        """Draw gates and latent logs from a learner-owned stream."""
        z, mu, sd = self(x)
        gate = torch.rand(z.shape, device=x.device, generator=rng) < z.sigmoid()
        u = mu + sd * torch.randn(mu.shape, device=x.device, generator=rng)
        request = torch.where(gate, scale * u.exp(), 0.0)
        if not torch.isfinite(request).all():
            raise FloatingPointError(
                f"Nonfinite requested quantity; max log location={float(mu.detach().max())}, max absolute feature={float(x.detach().abs().max())}"
            )
        return (
            request,
            gate,
            u,
            self.likelihood(gate, u, z, mu, sd, scale),
            z,
            mu,
            sd.expand_as(mu),
        )

    def decode(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Deploy gate probability at least one half and conditional median."""
        z, mu, _ = self(x)
        request = torch.where(z >= 0, scale * mu.exp(), 0.0)
        if not torch.isfinite(request).all() or (request < 0).any():
            raise FloatingPointError(
                "Invalid deterministic request before native transition"
            )
        return request


class FixedGateActor(Actor):
    """Learn locations while preserving the complete source gate function."""

    def freeze_gate(self, projection: Projection) -> None:
        """Copy trunk/head and bind the immutable feature normalization identity."""
        self.gate_trunk = copy.deepcopy(self.trunk).requires_grad_(False)
        self.gate_head = copy.deepcopy(self.gates).requires_grad_(False)
        self.gates.requires_grad_(False)
        self.rho.requires_grad_(False)
        self.register_buffer("gate_static", projection.static.detach().clone())
        self.register_buffer("gate_q_scale", projection.q_scale.detach().clone())

    @classmethod
    def from_source(cls, source: Actor, projection: Projection) -> FixedGateActor:
        """Preserve every learned and reference tensor before changing sampling."""
        actor = cls(projection.features_count).to(projection.static.device)
        actor.bind_reference(projection)
        actor.load_state_dict(source.state_dict())
        actor.freeze_gate(projection)
        return actor

    def forward(self, x, sku=None):
        """Use separate frozen source trunk for the deterministic gate logits."""
        _, mu, sd = super().forward(x, sku)
        with torch.no_grad():
            z = self.gate_head(self.gate_trunk(x))
        if not torch.isfinite(z).all():
            raise FloatingPointError("Nonfinite frozen gate output")
        return z, mu, sd

    @staticmethod
    def likelihood(gate, u, z, mu, sd, scale):
        """Conditional physical-unit LogNormal density; no gate probability."""
        density = (
            -0.5 * ((u - mu) / sd).square()
            - sd.log()
            - 0.5 * math.log(2 * math.pi)
            - u
            - scale.log()
        )
        return torch.where(gate, density, 0.0).sum(-1)

    def sample(self, x, scale, rng):
        """Sample quantities exclusively on deterministic active source routes."""
        z, mu, sd = self(x)
        gate = z >= 0
        u = mu.clone()
        noise = torch.randn((int(gate.sum()),), device=x.device, generator=rng)
        u[gate] += sd.expand_as(mu)[gate] * noise
        request = torch.zeros_like(mu)
        request[gate] = scale.expand_as(mu)[gate] * u[gate].exp()
        if not torch.isfinite(request).all():
            raise FloatingPointError("Nonfinite sampled quantity before transition")
        return (
            request,
            gate,
            u,
            self.likelihood(gate, u, z, mu, sd, scale),
            z,
            mu,
            sd.expand_as(mu),
        )


class Critic(nn.Module):
    """Independent MLP with the same permissible observations as the actor."""

    def __init__(self, features: int) -> None:
        """Build a per-SKU value estimator."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(features, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return one finite-horizon value per SKU row."""
        return self.net(x).squeeze(-1)


class Hybrid:
    """Deterministic frozen retailer rules composed with upstream actor requests."""

    def __init__(self, projection: Projection, actor: Actor) -> None:
        """Bind the complete inference boundary independently of a trainer."""
        self.projection = projection
        self.actor = actor.eval()

    @torch.no_grad()
    def __call__(self, state: SimState) -> torch.Tensor:
        """Compute both decision owners from the same pre-transition state."""
        p = self.projection
        requests = p.rule(state)
        x = p.features(p.dynamic(state, requests))
        return p.compose(requests, self.actor.decode(x, p.q_scale[None, :, None]))


def load_thresholds(path: Path) -> Thresholds:
    """Validate a standalone portable threshold YAML."""
    return Thresholds.model_validate(yaml.safe_load(path.read_text())).checked()


def export_bundle(path: Path, hybrid: Hybrid, retailer_path: Path) -> None:
    """Save full inference state and frozen retailer bytes with integrity hashes."""
    path.mkdir(parents=True, exist_ok=False)
    (path / "policy.py").write_bytes(Path(__file__).read_bytes())
    (path / "bundle_reload.py").write_bytes(
        Path(__file__).with_name("bundle_reload.py").read_bytes()
    )
    (path / "source.sha256").write_text(
        hashlib.sha256((path / "policy.py").read_bytes()).hexdigest()
    )
    content = retailer_path.read_bytes()
    (path / "retailers.yaml").write_bytes(content)
    torch.save(
        {
            "schema_version": 5 if isinstance(hybrid.actor, FixedGateActor) else 4,
            "quantity_normalization": "signed_log1p_after_forecast_scaling",
            "scenario_digest": hybrid.projection.scenario_digest,
            "actor": hybrid.actor.state_dict(),
            "projection": hybrid.projection.state_dict(),
            "features": hybrid.projection.features_count,
            "retailer_sha256": hashlib.sha256(content).hexdigest(),
        },
        path / "policy.pt",
    )
    (path / "policy.sha256").write_text(
        hashlib.sha256((path / "policy.pt").read_bytes()).hexdigest()
    )


def load_bundle(path: Path, c: ScenarioComponents) -> Hybrid:
    """Verify hashes and graph/normalization before fresh-process deterministic use."""
    if (
        hashlib.sha256((path / "policy.pt").read_bytes()).hexdigest()
        != (path / "policy.sha256").read_text()
    ):
        raise ValueError("Corrupt policy weights")
    if (
        hashlib.sha256((path / "policy.py").read_bytes()).hexdigest()
        != (path / "source.sha256").read_text()
    ):
        raise ValueError("Corrupt portable inference source")
    data = torch.load(
        path / "policy.pt", map_location=c.graph.device, weights_only=True
    )
    if (
        hashlib.sha256((path / "retailers.yaml").read_bytes()).hexdigest()
        != data["retailer_sha256"]
    ):
        raise ValueError("Frozen retailer hash changed")
    p = Projection(c, FrozenSS(c.graph, load_thresholds(path / "retailers.yaml")))
    schema = data.get("schema_version", 1)
    if (
        schema not in (4, 5)
        or data.get("quantity_normalization") != "signed_log1p_after_forecast_scaling"
    ):
        raise ValueError(
            "This loader requires the signed-log1p hybrid observation contract"
        )
    if data["scenario_digest"] != p.scenario_digest:
        raise ValueError("Native scenario execution identity changed")
    if schema not in (4, 5):
        raise ValueError("Unsupported hybrid bundle schema")
    for name, value in p.state_dict().items():
        tolerance = 1e-6 if value.is_floating_point() else 0
        torch.testing.assert_close(
            value, data["projection"][name], rtol=tolerance, atol=tolerance
        )
    # Saved physical scaling is authoritative after scenario/graph validation.
    p.load_state_dict(data["projection"])
    actor = (FixedGateActor if schema == 5 else Actor)(p.features_count).to(
        c.graph.device
    )
    actor.bind_reference(p)
    if schema == 5:
        actor.freeze_gate(p)
    actor.load_state_dict(data["actor"])
    return Hybrid(p, actor)
