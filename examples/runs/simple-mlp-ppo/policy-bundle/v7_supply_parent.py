"""Echelon supplier feedback on the frozen store decision stack.

Forecasts, stock and booked receipts are public inputs. The controller changes
only shipment requests; Inventory Lab owns all physical flows and costs.
"""

import json
import math
from collections.abc import Mapping
from pathlib import Path

import torch
from inventory_lab.evaluation import PolicyObservation
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.rationing import proportional_rationing
from torch import Tensor

from .v5_supply_parent import load_policy as load_parent


def _read_settings(path: Path) -> dict:
    """Reject malformed, nonfinite and operationally invalid coefficients."""
    settings = json.loads(path.read_text())
    if not isinstance(settings, dict):
        raise ValueError("Supplier feedback settings must be an object")
    bounds = {
        "history_alpha": (0.001, 1.0),
        "dispatch_mix": (0.0, 1.0),
        "mean_scale": (0.5, 1.5),
        "reference_days": (0.0, 30.0),
        "echelon_credit": (0.0, 3.0),
        "regular_credit": (0.0, 3.0),
        "regular_delta": (-6.0, 8.0),
        "lot_scale": (0.01, 20.0),
        "fast_delta": (-6.0, 8.0),
    }
    for name, value in settings.items():
        if name in ("center_history", "positive_only"):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be boolean")
            continue
        if name not in bounds:
            raise ValueError(f"Unknown supplier feedback coefficient {name}")
        rows = value if isinstance(value, list) else [value]
        if not rows:
            raise ValueError(f"{name} requires nonempty coefficients")
        if isinstance(rows[0], list):
            if any(not isinstance(row, list) or len(row) not in (1, 9) for row in rows):
                raise ValueError(f"{name} requires one or nine values per row")
            entries = [entry for row in rows for entry in row]
        else:
            entries = rows
            if len(entries) not in (1, 9):
                raise ValueError(f"{name} requires one or nine coefficients")
        lower, upper = bounds[name]
        if any(
            isinstance(entry, bool)
            or not isinstance(entry, (int, float))
            or not math.isfinite(entry)
            or not lower <= entry <= upper
            for entry in entries
        ):
            raise ValueError(
                f"{name} coefficients must be finite in [{lower}, {upper}]"
            )
    return settings


class EchelonSupplier:
    """Center upstream targets on causal downstream stock and dispatch feedback."""

    def __init__(self, directory: Path) -> None:
        """Load the complete parent and coefficient mapping from local assets."""
        self.parent = load_parent(directory)
        self.settings = _read_settings(directory / "v5-supply.json")

    def _parameter(self, name: str, default: float) -> Tensor:
        """Broadcast scalar, nine-cohort, or explicitly batched search values."""
        value = torch.as_tensor(
            self.settings.get(name, default),
            device=self.graph.device,
            dtype=torch.float32,
        )
        if value.ndim == 0:
            return value
        if value.ndim == 1:
            value = value[None]
        if value.shape[-1] == 1:
            return value
        return value[:, self.supplier.group_up]

    def reset(self, context: Mapping[str, object]) -> None:
        """Rebuild public topology maps and clear physical-episode feedback."""
        graph = context["graph"]
        if not isinstance(graph, CompiledGraph):
            raise TypeError("Echelon supplier requires a CompiledGraph")
        self.graph = graph
        self.parent.reset(context)
        child = self.parent
        while not hasattr(child, "node_up"):
            child = child.parent
        self.supplier = child
        edge, sku = graph.action_edge, graph.action_sku
        self.edge, self.sku = edge, sku
        self.inbound = graph.supplier_mask[graph.edge_src[edge]]
        self.primary = graph.edge_priority[edge] == 1
        delivery = graph.retailer_mask[graph.edge_dst] & (graph.edge_priority == 1)
        self.store_edges = torch.where(delivery)[0]
        self.day = 0
        self.dispatch_mean = None
        self.downstream_reference = None

    def act(self, observation: PolicyObservation) -> Tensor:
        """Replace inbound decisions using centered observed echelon imbalance."""
        base = self.parent.act(observation)
        graph, supplier = self.graph, self.supplier
        controller = supplier.parent.controller
        forecast = observation.policy_inputs.demand_forecast
        incidence = controller.parent._active_retailer_mask[None]
        mean = (forecast.mu[:, :, supplier.skus].permute(0, 2, 1) * incidence).sum(-1)[
            :, supplier.upstream
        ]
        variance = (
            forecast.sigma[:, :, supplier.skus].permute(0, 2, 1).square() * incidence
        ).sum(-1)[:, supplier.upstream]
        booked = torch.zeros(
            base.shape[0],
            graph.num_nodes,
            graph.num_skus,
            observation.pipeline.shape[-1],
            device=graph.device,
        )
        booked.scatter_add_(
            1,
            graph.edge_dst[None, :, None, None].expand_as(observation.pipeline),
            observation.pipeline,
        )
        node, sku = supplier.node_up, supplier.sku_up
        receipts = booked[:, node, sku]
        stock = observation.inventory[:, node, sku]
        downstream = torch.zeros_like(observation.inventory)
        stores = graph.edge_dst[self.store_edges]
        origins = graph.edge_src[self.store_edges]
        store_position = observation.inventory[:, stores] + booked[:, stores].sum(-1)
        downstream.scatter_add_(
            1, origins[None, :, None].expand_as(store_position), store_position
        )
        downstream = downstream[:, node, sku]
        dispatch = torch.zeros_like(observation.inventory)
        delivery_actions = ~self.inbound
        flat = (
            graph.edge_src[self.edge[delivery_actions]] * graph.num_skus
            + self.sku[delivery_actions]
        )
        dispatch.view(base.shape[0], -1).scatter_add_(
            1, flat[None].expand(base.shape[0], -1), base[:, delivery_actions]
        )
        dispatch = dispatch[:, node, sku]
        if self.dispatch_mean is None:
            self.dispatch_mean = mean.clone()
            self.downstream_reference = downstream.clone()
        alpha = self._parameter("history_alpha", 0.03)
        self.dispatch_mean = (1 - alpha) * self.dispatch_mean + alpha * dispatch
        self.downstream_reference = 0.99 * self.downstream_reference + 0.01 * downstream
        mix = self._parameter("dispatch_mix", 0.0)
        consumption = mean * (1 - mix) + self.dispatch_mean * mix
        consumption = consumption * self._parameter("mean_scale", 1.0)
        reference_days = self._parameter("reference_days", 4.5)
        reference = mean * reference_days
        if self.settings.get("center_history", False):
            reference = self.downstream_reference
        credit = self._parameter("echelon_credit", 0.0) * (downstream - reference)
        if self.settings.get("positive_only", False):
            credit = credit.clamp_min(0)
        q0, _, _, _, _ = controller.parent.compute_reorder_levels(observation)
        q0 = q0[:, supplier.upstream]
        regular_lead = observation.policy_inputs.lead_time_forecast.mu[
            :, supplier.edges[supplier.upstream]
        ]
        position = (
            stock + receipts.sum(-1) + credit * self._parameter("regular_credit", 1.0)
        )
        trigger = (
            consumption
            * (
                regular_lead
                + supplier._parameter("regular_buffer", 0.0)
                + supplier._setting("regular_buffer_delta", 0.0)
                + self._parameter("regular_delta", 0.0)
            )
            + supplier._parameter("regular_safety", 1.0)
            * (variance * regular_lead).sqrt()
        )
        lot = (
            supplier._parameter("regular_lot", 2.0)
            * q0
            * supplier._setting("regular_lot_scale", 1.0)
            * self._parameter("lot_scale", 1.0)
        )
        quantity = torch.where(
            position <= trigger, (trigger + lot - position).clamp_min(0), 0.0
        )
        quantity = torch.where(
            quantity >= supplier._parameter("regular_gate", 0.15) * q0, quantity, 0.0
        )
        desired_regular = torch.zeros(base.shape[0], controller.D, device=graph.device)
        desired_regular[:, supplier.upstream] = quantity
        requests = base.clone()
        regular_actions = self.inbound & self.primary
        requests[:, regular_actions] = desired_regular[
            :, supplier.destination[regular_actions]
        ]
        priority = torch.full_like(desired_regular, float("inf"))
        priority[:, supplier.upstream] = (
            position / consumption.clamp_min(0.01) - regular_lead
        )
        supplier._allocate_whole(requests, regular_actions, priority)
        horizon = int(supplier.parameters.get("expedited_horizon", 6))
        primary_receipts = torch.zeros_like(booked)
        primary_edges = graph.edge_priority == 1
        primary_receipts.scatter_add_(
            1,
            graph.edge_dst[None, primary_edges, None, None].expand_as(
                observation.pipeline[:, primary_edges]
            ),
            observation.pipeline[:, primary_edges],
        )
        near = primary_receipts[:, node, sku, : horizon + 1].sum(-1)
        near = near + (receipts - primary_receipts[:, node, sku]).sum(-1)
        near_target = (
            consumption
            * (
                horizon
                + 1
                + supplier._parameter("expedited_buffer", 0.0)
                + self._parameter("fast_delta", 0.0)
            )
            + supplier._parameter("expedited_safety", 1.0)
            * (variance * (horizon + 1)).sqrt()
        )
        near_quantity = (near_target - stock - near - credit).clamp_min(0)
        near_quantity = torch.where(
            near_quantity >= supplier._parameter("expedited_lot", 0.5) * q0,
            near_quantity,
            0.0,
        )
        lead_days = torch.tensor([3, 5, 8], device=graph.device)
        lead_weights = torch.tensor([0.20, 0.65, 0.15], device=graph.device)
        projected_target = (
            consumption[..., None]
            * (
                lead_days
                + 1
                + supplier._setting("projection_buffer", 1.0)[..., None]
                + self._parameter("fast_delta", 0.0)[..., None]
            )
            + supplier._setting("projection_safety", 0.4)[..., None]
            * (variance[..., None] * (lead_days + 1)).sqrt()
        )
        projected_quantity = (
            (
                projected_target
                - stock[..., None]
                - receipts.cumsum(-1)[..., lead_days]
                - credit[..., None]
            ).clamp_min(0)
            * lead_weights
        ).sum(-1)
        projected_quantity = torch.where(
            projected_quantity >= supplier._setting("projection_lot", 0.6) * q0,
            projected_quantity,
            0.0,
        )
        blend = supplier._setting("projection_weight", 0.5)
        fast = (1 - blend) * near_quantity + blend * projected_quantity
        desired_fast = torch.zeros_like(desired_regular)
        desired_fast[:, supplier.upstream] = fast
        fast_actions = self.inbound & ~self.primary
        requests[:, fast_actions] = desired_fast[:, supplier.destination[fast_actions]]
        available = observation.inventory + booked[..., 0]
        day = torch.full(
            (base.shape[0],), self.day, device=graph.device, dtype=torch.long
        )
        accepted = proportional_rationing(
            requests.clamp_min(0), available.clamp_min(0), graph, time_step=day
        )[:, self.edge, self.sku].clamp_min(0)
        supplier.parent.previous_requests = accepted
        self.day += 1
        return accepted


def load_policy(directory: Path) -> EchelonSupplier:
    """Reconstruct supplier feedback and its complete frozen parent locally."""
    return EchelonSupplier(directory)
