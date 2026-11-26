"""Dual-index upstream replenishment from booked regular and expedited receipts."""

import json
from collections.abc import Mapping
from pathlib import Path

import torch
from inventory_lab.evaluation import PolicyObservation
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.rationing import proportional_rationing
from torch import Tensor

from .pil_parent import load_policy as load_parent


class DualIndexPolicy:
    """Preserve retail control while separately managing regular and fast supply."""

    def __init__(self, directory: Path) -> None:
        """Load the frozen retailer policy and the new upstream index coefficients."""
        self.parent = load_parent(directory)
        self.parameters = json.loads((directory / "dual.json").read_text())

    def reset(self, context: Mapping[str, object]) -> None:
        """Derive upstream action maps from the public topology and reset memory."""
        graph = context["graph"]
        if not isinstance(graph, CompiledGraph):
            raise TypeError("Dual-index control requires a compiled graph")
        self.graph = graph
        self.parent.reset(context)
        controller = self.parent.controller
        self.nodes = controller.nodes
        self.skus = controller.skus
        self.edges = controller.parent.active_edge_idx
        self.group = controller.speed_group_index
        self.upstream = ~graph.retailer_mask[self.nodes]
        self.node_up = self.nodes[self.upstream]
        self.sku_up = self.skus[self.upstream]
        self.group_up = self.group[self.upstream]
        self.edge = graph.action_edge
        self.sku = graph.action_sku
        self.inbound = graph.supplier_mask[graph.edge_src[self.edge]]
        self.primary = graph.edge_priority[self.edge] == 1
        self.destination = controller.dest
        self.day = 0

    def _parameter(self, name: str, default: float) -> Tensor:
        """Broadcast one upstream-cohort vector or a search population matrix."""
        value = torch.as_tensor(
            self.parameters.get(name, default),
            device=self.graph.device,
            dtype=torch.float32,
        )
        if value.ndim == 0:
            return value
        if value.ndim == 1:
            value = value[None]
        return value[:, self.group_up]

    def act(self, observation: PolicyObservation) -> Tensor:
        """Use the full index for cheap supply and a shorter index for fast supply."""
        graph = self.graph
        controller = self.parent.controller
        base = self.parent.act(observation)
        incidence = controller.parent._active_retailer_mask[None]
        forecast = observation.policy_inputs.demand_forecast
        mean = (forecast.mu[:, :, self.skus].permute(0, 2, 1) * incidence).sum(-1)[
            :, self.upstream
        ]
        variance = (
            forecast.sigma[:, :, self.skus].permute(0, 2, 1).square() * incidence
        ).sum(-1)[:, self.upstream]
        q0, _, _, _, _ = controller.parent.compute_reorder_levels(observation)
        q0 = q0[:, self.upstream]
        regular_lead = observation.policy_inputs.lead_time_forecast.mu[
            :, self.edges[self.upstream]
        ]
        regular_pipeline = observation.pipeline[:, graph.edge_priority == 1].sum(-1)
        alternate_pipeline = observation.pipeline[:, graph.edge_priority > 1].sum(-1)
        full_pipeline = torch.zeros_like(observation.inventory)
        full_pipeline.scatter_add_(
            1,
            graph.edge_dst[None, :, None].expand_as(observation.pipeline[..., 0]),
            observation.pipeline.sum(-1),
        )
        position = (
            observation.inventory[:, self.node_up, self.sku_up]
            + full_pipeline[:, self.node_up, self.sku_up]
        )
        regular_trigger = (
            mean * (regular_lead + self._parameter("regular_buffer", 0.0))
            + self._parameter("regular_safety", 1.0) * (variance * regular_lead).sqrt()
        )
        regular_lot = self._parameter("regular_lot", 2.0) * q0
        regular_quantity = torch.where(
            position <= regular_trigger,
            (regular_trigger + regular_lot - position).clamp_min(0),
            0.0,
        )
        regular_quantity = torch.where(
            regular_quantity >= self._parameter("regular_gate", 0.15) * q0,
            regular_quantity,
            0.0,
        )
        horizon = int(self.parameters.get("expedited_horizon", 5))
        near = torch.zeros_like(observation.inventory)
        primary_edges = graph.edge_priority == 1
        near.scatter_add_(
            1,
            graph.edge_dst[None, primary_edges, None].expand_as(regular_pipeline),
            observation.pipeline[:, primary_edges, :, : horizon + 1].sum(-1),
        )
        fast = torch.zeros_like(observation.inventory)
        fast.scatter_add_(
            1,
            graph.edge_dst[None, ~primary_edges, None].expand_as(alternate_pipeline),
            alternate_pipeline,
        )
        expedited_position = (
            observation.inventory[:, self.node_up, self.sku_up]
            + near[:, self.node_up, self.sku_up]
            + fast[:, self.node_up, self.sku_up]
        )
        expedited_target = (
            mean * (horizon + 1 + self._parameter("expedited_buffer", 0.0))
            + self._parameter("expedited_safety", 1.0)
            * (variance * (horizon + 1)).sqrt()
        )
        expedited_quantity = (expedited_target - expedited_position).clamp_min(0)
        expedited_quantity = torch.where(
            expedited_quantity >= self._parameter("expedited_lot", 0.5) * q0,
            expedited_quantity,
            0.0,
        )
        desired_regular = torch.zeros_like(q0).new_zeros(base.shape[0], controller.D)
        desired_regular[:, self.upstream] = regular_quantity
        desired_fast = torch.zeros_like(desired_regular)
        desired_fast[:, self.upstream] = expedited_quantity
        requests = base.clone()
        requests[:, self.inbound] = 0.0
        requests += desired_regular[:, self.destination] * self.inbound * self.primary
        requests += desired_fast[:, self.destination] * self.inbound * ~self.primary
        available = observation.inventory.clone()
        available.scatter_add_(
            1,
            graph.edge_dst[None, :, None].expand_as(observation.pipeline[..., 0]),
            observation.pipeline[..., 0],
        )
        time = torch.full(
            (base.shape[0],), self.day, device=graph.device, dtype=torch.long
        )
        accepted = proportional_rationing(requests, available, graph, time_step=time)[
            :, self.edge, self.sku
        ]
        # This gate is a policy setup-cost choice after a native feasibility
        # projection; dropping a small shipment cannot violate those limits.
        lot_gate = self._parameter("post_gate", 0.0) * q0
        gate = torch.zeros_like(desired_regular)
        gate[:, self.upstream] = lot_gate
        accepted = torch.where(
            self.inbound & (accepted < gate[:, self.destination]), 0.0, accepted
        )
        self.parent.previous_requests = accepted
        self.day += 1
        return accepted


def load_policy(directory: Path) -> DualIndexPolicy:
    """Load both inference layers without the search process or external assets."""
    return DualIndexPolicy(directory)
