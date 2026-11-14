# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forecast- and cost-aware baseline SS replenishment policy."""

from __future__ import annotations

import torch
from torch import Tensor

from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.policy_inputs import (
    _configured_trusted_source,
    _ConfiguredPolicyInputSource,
)
from inventory_lab.sim.state import SimState


class BaselineSSPolicy:
    """Compute dynamic reorder requests from the current atomic policy inputs."""

    def __init__(self, graph: CompiledGraph) -> None:
        self.graph = graph
        primary_action_idx = _build_all_primary_actions(graph)
        valid_primary = primary_action_idx >= 0
        primary_edge_idx = torch.full_like(primary_action_idx, -1)
        primary_edge_idx[valid_primary] = graph.action_edge[primary_action_idx[valid_primary]]
        retailer_incidence = _build_retailer_incidence(
            graph,
            primary_action_idx,
            primary_edge_idx,
        )
        active_pairs = valid_primary & retailer_incidence.any(dim=1)
        active_node_idx, active_sku_idx = torch.where(active_pairs)

        self._primary_action_idx = primary_action_idx
        self._primary_edge_idx = primary_edge_idx
        self._retailer_incidence = retailer_incidence
        self._active_node_idx = active_node_idx
        self._active_sku_idx = active_sku_idx
        self._active_action_idx = primary_action_idx[active_node_idx, active_sku_idx]
        self._active_edge_idx = primary_edge_idx[active_node_idx, active_sku_idx]
        self._active_retailer_mask = retailer_incidence[
            active_node_idx,
            :,
            active_sku_idx,
        ]
        self._has_active_actions = self._active_action_idx.numel() > 0
        self._ip_buffer: Tensor | None = None
        self._validated_configured_source: _ConfiguredPolicyInputSource | None = None

    def _trusted_configured_source(
        self,
        state: SimState,
    ) -> _ConfiguredPolicyInputSource | None:
        """Return a configured source whose baseline SS contract is established."""
        source = _configured_trusted_source(state)
        validated = self._validated_configured_source
        if source is None or validated is None:
            return None
        if all(current is prior for current, prior in zip(source, validated, strict=True)):
            return source
        return None

    @property
    def primary_action_idx(self) -> Tensor:
        """Primary flat-action index for every node/SKU, or ``-1``."""
        return self._primary_action_idx

    @property
    def primary_edge_idx(self) -> Tensor:
        """Primary inbound edge index for every node/SKU, or ``-1``."""
        return self._primary_edge_idx

    @property
    def active_node_idx(self) -> Tensor:
        """Destination node indices for reachable policy lines."""
        return self._active_node_idx

    @property
    def active_sku_idx(self) -> Tensor:
        """SKU indices for reachable policy lines."""
        return self._active_sku_idx

    @property
    def active_action_idx(self) -> Tensor:
        """Flat action indices for reachable policy lines."""
        return self._active_action_idx

    @property
    def active_edge_idx(self) -> Tensor:
        """Primary inbound edge indices for reachable policy lines."""
        return self._active_edge_idx

    @property
    def active_action_mask(self) -> Tensor:
        """Boolean mask of reachable flat action identities."""
        mask = torch.zeros(
            self.graph.num_actions,
            dtype=torch.bool,
            device=self.graph.device,
        )
        mask[self._active_action_idx] = True
        return mask

    @property
    def active_action_count(self) -> int:
        """Number of reachable primary action lines."""
        return self._active_action_idx.numel()

    def compute_reorder_levels(
        self,
        state: SimState,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return active-line ``q0``, ``alpha``, ``Q``, ``s``, and ``S``."""
        inputs = state.policy_inputs
        if inputs is None:
            raise ValueError("BaselineSSPolicy requires state.policy_inputs")
        trusted_configured = self._trusted_configured_source(state) is not None

        batch_size = state.inventory.shape[0]
        line_count = self._active_action_idx.numel()
        empty = torch.zeros(
            batch_size,
            line_count,
            dtype=torch.float32,
            device=state.inventory.device,
        )
        if not self._has_active_actions:
            return empty, empty, empty, empty, empty

        demand_mu = inputs.demand_forecast.mu[:, :, self._active_sku_idx].permute(0, 2, 1)
        demand_sigma = inputs.demand_forecast.sigma[:, :, self._active_sku_idx].permute(0, 2, 1)
        incidence = self._active_retailer_mask.unsqueeze(0)
        mu_d = (demand_mu * incidence).sum(dim=-1)
        variance_d = (demand_sigma.square() * incidence).sum(dim=-1)
        sigma_d = torch.sqrt(variance_d)

        costs = inputs.costs
        fixed_cost = costs.fixed_order[self._active_edge_idx]
        holding_cost = costs.holding[self._active_node_idx, self._active_sku_idx]
        retailer_penalties = costs.lost_sales_penalty[:, self._active_sku_idx].transpose(0, 1)
        effective_penalty = retailer_penalties.masked_fill(
            ~self._active_retailer_mask,
            float("-inf"),
        ).max(dim=1).values

        positive_demand = mu_d > 0
        if not trusted_configured:
            _require_positive_when_active("K", fixed_cost, positive_demand)
            _require_positive_when_active("h", holding_cost, positive_demand)
            _require_positive_when_active("p", effective_penalty, positive_demand)

        safe_mu = torch.where(positive_demand, mu_d, 1.0)
        safe_fixed = torch.where(positive_demand, fixed_cost.unsqueeze(0), 1.0)
        safe_holding = torch.where(positive_demand, holding_cost.unsqueeze(0), 1.0)
        safe_penalty = torch.where(
            positive_demand,
            effective_penalty.unsqueeze(0),
            1.0,
        )

        q0 = torch.sqrt(2.0 * safe_fixed * safe_mu / safe_holding)
        alpha_raw = (safe_penalty * safe_mu) / (
            safe_penalty * safe_mu + safe_holding * q0
        )
        finfo = torch.finfo(torch.float32)
        alpha = alpha_raw.clamp(min=finfo.tiny, max=1.0 - finfo.eps)
        order_quantity = torch.ceil(q0)
        lead_mu = inputs.lead_time_forecast.mu[:, self._active_edge_idx]
        lead_demand_mean = safe_mu * lead_mu
        lead_demand_std = sigma_d * torch.sqrt(lead_mu)
        reorder_point = torch.ceil(
            lead_demand_mean
            + torch.special.ndtri(alpha) * lead_demand_std
        )
        order_up_to = reorder_point + order_quantity

        zero = torch.zeros_like(q0)
        q0 = torch.where(positive_demand, q0, zero)
        alpha = torch.where(positive_demand, alpha, zero)
        order_quantity = torch.where(positive_demand, order_quantity, zero)
        reorder_point = torch.where(positive_demand, reorder_point, zero)
        order_up_to = torch.where(positive_demand, order_up_to, zero)
        if not trusted_configured:
            _require_finite(
                q0=q0,
                alpha=alpha,
                order_quantity=order_quantity,
                reorder_point=reorder_point,
                order_up_to=order_up_to,
            )
        return q0, alpha, order_quantity, reorder_point, order_up_to

    def __call__(self, state: SimState) -> Tensor:
        """Return dense, nonnegative, unconstrained primary-edge requests."""
        configured_source = _configured_trusted_source(state)
        trusted_configured = self._trusted_configured_source(state) is not None
        if not trusted_configured:
            _validate_state(state, self.graph)
        batch_size = state.inventory.shape[0]
        actions = torch.zeros(
            batch_size,
            self.graph.num_actions,
            dtype=torch.float32,
            device=state.inventory.device,
        )
        _, _, _, reorder_point, order_up_to = self.compute_reorder_levels(state)
        if not self._has_active_actions:
            if configured_source is not None:
                self._validated_configured_source = configured_source
            return actions

        if (
            self._ip_buffer is None
            or self._ip_buffer.shape[0] != batch_size
            or self._ip_buffer.device != state.inventory.device
        ):
            self._ip_buffer = torch.zeros_like(state.inventory)
        inventory_position = _compute_inventory_position(
            state,
            self.graph,
            self._ip_buffer,
        )
        active_ip = inventory_position[:, self._active_node_idx, self._active_sku_idx]
        requests = torch.where(
            active_ip <= reorder_point,
            (order_up_to - active_ip).clamp_min(0.0),
            0.0,
        )
        if not trusted_configured:
            _require_finite(requests=requests)
        actions.scatter_(
            1,
            self._active_action_idx.unsqueeze(0).expand(batch_size, -1),
            requests,
        )
        if configured_source is not None:
            self._validated_configured_source = configured_source
        return actions


def _build_all_primary_actions(graph: CompiledGraph) -> Tensor:
    """Map every serviceable node/SKU to its primary inbound action."""
    # Populate on CPU to avoid a GPU operation for every scalar assignment.
    primary_map = torch.full(
        (graph.num_nodes, graph.num_skus),
        -1,
        dtype=torch.int64,
        device="cpu",
    )
    action_lookup = {
        (edge_idx, sku_idx): action_idx
        for action_idx, (edge_idx, sku_idx) in enumerate(
            zip(
                graph.action_edge.detach().cpu().tolist(),
                graph.action_sku.detach().cpu().tolist(),
                strict=True,
            )
        )
    }
    edge_sku_mask = graph.edge_sku_mask.detach().cpu().tolist()
    edge_priority = graph.edge_priority.detach().cpu().tolist()
    inbound_edges = graph.inbound_edges.detach().cpu().tolist()
    for node_idx, inbound_row in enumerate(inbound_edges):
        valid_inbound = [edge_idx for edge_idx in inbound_row if edge_idx >= 0]
        for sku_idx in range(graph.num_skus):
            candidates = [
                (edge_priority[edge_idx], edge_idx)
                for edge_idx in valid_inbound
                if edge_sku_mask[edge_idx][sku_idx]
            ]
            if candidates:
                primary_edge = min(candidates)[1]
                try:
                    primary_map[node_idx, sku_idx] = action_lookup[
                        (primary_edge, sku_idx)
                    ]
                except KeyError as exc:
                    raise ValueError(
                        "eligible primary edge/SKU is missing from the flat "
                        f"action mapping: node={node_idx}, edge={primary_edge}, "
                        f"sku={sku_idx}"
                    ) from exc
    return primary_map.to(graph.device)


def _build_retailer_incidence(
    graph: CompiledGraph,
    primary_action_idx: Tensor,
    primary_edge_idx: Tensor,
) -> Tensor:
    """Return ``(N, N_ret, K)`` reachability along the primary-supply tree."""
    # Populate on CPU, then transfer the completed topology tensor once.
    incidence = torch.zeros(
        graph.num_nodes,
        graph.retailer_indices.numel(),
        graph.num_skus,
        dtype=torch.bool,
        device="cpu",
    )
    primary_action = primary_action_idx.detach().cpu().tolist()
    primary_edge = primary_edge_idx.detach().cpu().tolist()
    edge_src = graph.edge_src.detach().cpu().tolist()
    retailer_nodes = graph.retailer_indices.detach().cpu().tolist()
    for retailer_pos, retailer_node in enumerate(retailer_nodes):
        for sku_idx in range(graph.num_skus):
            node_idx = retailer_node
            visited: set[int] = set()
            while primary_action[node_idx][sku_idx] >= 0:
                if node_idx in visited:
                    raise ValueError(
                        "cycle detected in primary-supply topology for "
                        f"node={node_idx}, sku={sku_idx}"
                    )
                visited.add(node_idx)
                incidence[node_idx, retailer_pos, sku_idx] = True
                edge_idx = primary_edge[node_idx][sku_idx]
                if edge_idx < 0 or edge_idx >= graph.num_edges:
                    raise ValueError(
                        "primary action resolved to an invalid edge index: "
                        f"node={node_idx}, sku={sku_idx}, edge={edge_idx}"
                    )
                node_idx = edge_src[edge_idx]
    return incidence.to(graph.device)


def _compute_inventory_position(
    state: SimState,
    graph: CompiledGraph,
    buffer: Tensor | None = None,
) -> Tensor:
    """Compute on-hand plus every inbound pipeline bucket."""
    batch_size = state.inventory.shape[0]
    pipeline_total = state.pipeline.sum(dim=-1)
    destinations = graph.edge_dst.view(1, -1, 1).expand(
        batch_size,
        -1,
        graph.num_skus,
    )
    inbound_pipeline = torch.zeros_like(state.inventory) if buffer is None else buffer.zero_()
    inbound_pipeline.scatter_add_(1, destinations, pipeline_total)
    return state.inventory + inbound_pipeline


def _validate_state(state: SimState, graph: CompiledGraph) -> None:
    expected_inventory = (state.inventory.shape[0], graph.num_nodes, graph.num_skus)
    if state.inventory.shape != expected_inventory:
        raise ValueError(
            f"state.inventory must have shape {expected_inventory}, "
            f"got {tuple(state.inventory.shape)}"
        )
    expected_pipeline = (
        state.inventory.shape[0],
        graph.num_edges,
        graph.num_skus,
    )
    if state.pipeline.ndim != 4 or state.pipeline.shape[:3] != expected_pipeline:
        raise ValueError(
            "state.pipeline must have shape (B, E, K, L_max), got "
            f"{tuple(state.pipeline.shape)}"
        )
    if state.inventory.dtype != torch.float32 or state.pipeline.dtype != torch.float32:
        raise ValueError("state inventory and pipeline must have dtype torch.float32")
    if state.inventory.device != graph.device or state.pipeline.device != graph.device:
        raise ValueError(f"state inventory and pipeline must be on {graph.device}")
    if not bool(torch.isfinite(state.inventory).all()) or not bool(
        torch.isfinite(state.pipeline).all()
    ):
        raise ValueError("state inventory and pipeline must contain only finite values")


def _require_positive_when_active(
    name: str,
    values: Tensor,
    positive_demand: Tensor,
) -> None:
    active_lines = positive_demand.any(dim=0)
    invalid = ~torch.isfinite(values) | (values <= 0)
    if bool((invalid & active_lines).any()):
        raise ValueError(
            f"positive-demand active {name} values must be finite and strictly positive"
        )


def _require_finite(**values: Tensor) -> None:
    for name, value in values.items():
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"baseline SS {name} must contain only finite values")


__all__ = ["BaselineSSPolicy"]
