"""Use a native-model dynamic-programming lookup for store replenishment.

The lookup is an approximate planning model for local deliveries. Upstream
control and unsupported observations retain the frozen parent. All dispatch
projections and actual costs remain owned by Inventory Lab.
"""

import json
from collections.abc import Mapping
from pathlib import Path

import torch
from inventory_lab.evaluation import PolicyObservation
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.policies.baseline_ss import BaselineSSPolicy
from inventory_lab.sim.rationing import proportional_rationing
from torch import Tensor

from .retail_parent import load_policy as load_parent


class DynamicStorePolicy:
    """Look up local order sizes from stock and three booked future receipts."""

    def __init__(self, directory: Path) -> None:
        """Load the parent and an entirely bundled, immutable planning table."""
        self.parent = load_parent(directory)
        self.settings = json.loads((directory / "dp.json").read_text())
        self.asset = torch.load(
            directory / "retail-dp.pt", map_location="cpu", weights_only=True
        )
        if self.asset["schema"] != "retail-dp-v1":
            raise ValueError("Unsupported retail dynamic-programming asset")
        self.alternate_mode = self.settings.get("alternate_mode", "residual")
        if self.alternate_mode not in {"none", "residual"}:
            raise ValueError("Alternate mode must be none or residual")
        if self.settings.get("allocation", "proportional") not in {
            "proportional",
            "pair",
        }:
            raise ValueError("Unknown DP resource allocation method")
        if self.settings.get("allocation") == "pair" and self.alternate_mode != "none":
            raise ValueError("Pair allocation requires primary-only DP replenishment")

    def reset(self, context: Mapping[str, object]) -> None:
        """Create topology-derived action maps and clear physical-episode counters."""
        graph = context["graph"]
        if not isinstance(graph, CompiledGraph):
            raise TypeError("Store lookup requires an Inventory Lab CompiledGraph")
        self.graph = graph
        self.parent.reset(context)
        baseline = BaselineSSPolicy(graph)
        store = graph.retailer_mask[baseline.active_node_idx]
        self.nodes = baseline.active_node_idx[store]
        self.skus = baseline.active_sku_idx[store]
        self.primary_actions = baseline.active_action_idx[store]
        lookup = torch.full(
            (graph.num_nodes, graph.num_skus), -1, device=graph.device, dtype=torch.long
        )
        lookup[self.nodes, self.skus] = torch.arange(
            self.nodes.numel(), device=graph.device
        )
        destination = lookup[graph.edge_dst[graph.action_edge], graph.action_sku]
        alternate = (destination >= 0) & (graph.edge_priority[graph.action_edge] > 1)
        self.alternate_actions = torch.empty_like(self.primary_actions)
        self.alternate_actions[destination[alternate]] = alternate.nonzero().flatten()
        if int(alternate.sum()) != self.nodes.numel():
            raise ValueError("Store lookup expects exactly two sources per item")
        retailer_lookup = torch.full(
            (graph.num_nodes,), -1, device=graph.device, dtype=torch.long
        )
        retailer_lookup[graph.retailer_indices] = torch.arange(
            graph.retailer_indices.numel(), device=graph.device
        )
        self.retailer_rows = retailer_lookup[self.nodes]
        self.quantity = self.asset["quantity_index"].to(graph.device)
        self.weekday_quantity = (
            self.asset["weekday_quantity_index"].to(graph.device)
            if "weekday_quantity_index" in self.asset
            else None
        )
        self.state_lookup = self.asset["state_lookup"].to(graph.device)
        self.model_mean = self.asset["model_mean"].to(graph.device)
        self.model_holding = self.asset["model_holding"].to(graph.device)
        self.model_penalty = self.asset["model_penalty"].to(graph.device)
        self.model_speed = self.asset["model_speed"].to(graph.device)
        costs = torch.as_tensor(self.asset["unit_costs"], dtype=torch.float64)
        requested_cost = float(self.settings.get("unit_cost", 0.8))
        self.cost_index = int((costs - requested_cost).abs().argmin())
        if abs(float(costs[self.cost_index]) - requested_cost) > 1e-5:
            raise ValueError("Requested unit cost is absent from the planning asset")
        if self.quantity.ndim != 3 or self.quantity.shape[1] != self.model_mean.numel():
            raise ValueError("Planning model and quantity-table dimensions disagree")
        self.step_days = float(self.asset["step_days"])
        self.max_total_days = float(self.asset["max_total_days"])
        self.limits = torch.tensor(self.state_lookup.shape, device=graph.device) - 1
        self.day = 0
        self.model_index = None
        self.counts = torch.zeros(7, dtype=torch.float64, device=graph.device)
        self.clipped_units = torch.zeros((), dtype=torch.float64, device=graph.device)
        self.requested_units = torch.zeros_like(self.clipped_units)
        self.allocator = None
        self.advantages = None
        self.weekday_advantages = None
        if self.settings.get("allocation", "proportional") == "pair":
            from .dp_allocation import PairAllocator

            self.allocator = PairAllocator(
                graph,
                self.nodes,
                self.skus,
                self.primary_actions,
                self.alternate_actions,
            )
            self.advantages = self.asset["action_advantage"].to(graph.device)
            if "weekday_action_advantage" in self.asset:
                self.weekday_advantages = self.asset["weekday_action_advantage"].to(
                    graph.device
                )

    def _pair_orders(
        self,
        base: Tensor,
        valid: Tensor,
        index: Tensor,
        scaled: Tensor,
        bounded: Tensor,
        mean: Tensor,
        source_offer: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Choose complete orders from DP action values under shared resources."""
        graph = self.graph
        table = self.advantages[self.cost_index]
        if self.weekday_advantages is not None:
            table = self.weekday_advantages[self.day % 7, self.cost_index]
        values = table[self.model_index, index.clamp_min(0)].float()
        if self.settings.get("interpolate_available", False):
            lower = bounded.clone()
            lower[..., 0] = (
                scaled[..., 0].floor().long().clamp(0, self.state_lookup.shape[0] - 1)
            )
            upper = lower.clone()
            upper[..., 0] = (lower[..., 0] + 1).clamp_max(self.limits[0])
            low_index = self.state_lookup[
                lower[..., 0], lower[..., 1], lower[..., 2], lower[..., 3]
            ].long()
            high_index = self.state_lookup[
                upper[..., 0], upper[..., 1], upper[..., 2], upper[..., 3]
            ].long()
            weight = (scaled[..., 0] - lower[..., 0]).clamp(0, 1)
            weight = torch.where((low_index >= 0) & (high_index >= 0), weight, 0.0)
            low_value = table[self.model_index, low_index.clamp_min(0)].float()
            high_value = table[self.model_index, high_index.clamp_min(0)].float()
            values = (
                low_value * (1 - weight[..., None]) + high_value * weight[..., None]
            )
        choices = values.shape[-1]
        amounts = (
            torch.arange(choices, device=graph.device)[None, None]
            * self.step_days
            * mean[..., None]
        )
        amounts *= float(self.settings.get("quantity_scale", 1.0))
        if self.settings.get("scale_values", False):
            values = values * (mean / self.model_mean[self.model_index])[..., None]
        selected = values.argmin(-1)
        desired = amounts.gather(-1, selected[..., None]).squeeze(-1)
        allocated = self.allocator(base, valid, amounts, values, source_offer, self.day)
        day = torch.full(
            (mean.shape[0],), self.day, device=graph.device, dtype=torch.long
        )
        accepted = proportional_rationing(
            allocated, source_offer, graph, time_step=day
        )[:, graph.action_edge, graph.action_sku].clamp_min(0)
        return accepted, desired

    def _models(self, observation: PolicyObservation) -> None:
        """Match stationary public means and economic classes to model tables."""
        inputs = observation.policy_inputs
        mean = inputs.demand_forecast.mu[:, self.retailer_rows, self.skus]
        base_mean = inputs.demand_forecast.mu.mean(1)[:, self.skus]
        speed = torch.where(base_mean >= 8, 0, torch.where(base_mean >= 2, 1, 2))
        holding = inputs.costs.holding[self.nodes, self.skus]
        penalty = inputs.costs.lost_sales_penalty[self.retailer_rows, self.skus]
        eligible = (
            (speed[..., None] == self.model_speed)
            & ((holding[None, :, None] - self.model_holding).abs() < 1e-5)
            & ((penalty[None, :, None] - self.model_penalty).abs() < 1e-5)
        )
        distance = (mean.clamp_min(1e-6).log()[..., None] - self.model_mean.log()).abs()
        distance = distance.masked_fill(~eligible, float("inf"))
        self.model_index = distance.argmin(-1)
        self.model_supported = eligible.any(-1)

    def act(self, observation: PolicyObservation) -> Tensor:
        """Replace covered retail flows, retaining native resource projections."""
        graph = self.graph
        base = self.parent.act(observation)
        if self.model_index is None:
            self._models(observation)
        mean = observation.policy_inputs.demand_forecast.mu[
            :, self.retailer_rows, self.skus
        ]
        batch, _, skus, periods = observation.pipeline.shape
        booked = torch.zeros(batch, graph.num_nodes, skus, periods, device=graph.device)
        booked.scatter_add_(
            1,
            graph.edge_dst[None, :, None, None].expand_as(observation.pipeline),
            observation.pipeline,
        )
        receipts = booked[:, self.nodes, self.skus]
        available = observation.inventory[:, self.nodes, self.skus] + receipts[..., 0]
        observed_state = torch.cat([available[..., None], receipts[..., 1:4]], -1)
        model_state = observed_state
        if (
            "inventory_bias_days" in self.settings
            or "weekday_inventory_bias" in self.settings
        ):
            bias = float(self.settings.get("inventory_bias_days", 0.0))
            if "weekday_inventory_bias" in self.settings:
                bias += self.settings["weekday_inventory_bias"][self.day % 7]
            model_state = observed_state.clone()
            model_state[..., 0] = (available - bias * mean).clamp_min(0)
        scaled = model_state / (self.step_days * mean.clamp_min(1e-6))[..., None]
        coordinates = scaled.round().long()
        inside = ((coordinates >= 0) & (coordinates <= self.limits)).all(-1)
        within_total = observed_state.sum(-1) <= self.max_total_days * mean + 1e-4
        near_only = receipts[..., 4:].sum(-1) <= 1e-5
        bounded = torch.minimum(coordinates.clamp_min(0), self.limits)
        index = self.state_lookup[
            bounded[..., 0], bounded[..., 1], bounded[..., 2], bounded[..., 3]
        ].long()
        valid = self.model_supported & inside & within_total & near_only & (index >= 0)
        quantity_table = self.quantity[self.cost_index]
        if self.weekday_quantity is not None:
            quantity_table = self.weekday_quantity[self.day % 7, self.cost_index]
        quantity_index = quantity_table[self.model_index, index.clamp_min(0)].float()
        desired = quantity_index * self.step_days * mean
        desired *= float(self.settings.get("quantity_scale", 1.0))
        requests = base.clone()
        requests[:, self.primary_actions] = torch.where(
            valid, desired, base[:, self.primary_actions]
        )
        requests[:, self.alternate_actions] = torch.where(
            valid, 0.0, base[:, self.alternate_actions]
        )
        source_offer = observation.inventory.clone()
        source_offer.scatter_add_(
            1,
            graph.edge_dst[None, :, None].expand_as(observation.pipeline[..., 0]),
            observation.pipeline[..., 0],
        )
        source_offer.clamp_(min=0)
        day = torch.full((batch,), self.day, device=graph.device, dtype=torch.long)
        if self.allocator is not None:
            accepted, desired = self._pair_orders(
                base, valid, index, scaled, bounded, mean, source_offer
            )
        else:
            primary = proportional_rationing(
                requests, source_offer, graph, time_step=day
            )[:, graph.action_edge, graph.action_sku].clamp_min(0)
            if self.alternate_mode == "residual":
                residual = (desired - primary[:, self.primary_actions]).clamp_min(
                    0
                ) * valid
                requests = primary.clone()
                requests[:, self.alternate_actions] += residual
                accepted = proportional_rationing(
                    requests, source_offer, graph, time_step=day
                )[:, graph.action_edge, graph.action_sku].clamp_min(0)
            else:
                accepted = primary
        requested = torch.where(valid, desired, torch.zeros_like(desired))
        delivered = (
            accepted[:, self.primary_actions] + accepted[:, self.alternate_actions]
        )
        self.clipped_units += (
            ((requested - delivered).clamp_min(0) * valid).double().sum()
        )
        self.requested_units += requested.double().sum()
        self.counts += torch.stack(
            [
                torch.ones_like(valid).sum(),
                valid.sum(),
                (~self.model_supported).sum(),
                (~inside | ~within_total).sum(),
                (~near_only).sum(),
                (index < 0).sum(),
                ((bounded == self.limits).any(-1) & valid).sum(),
            ]
        ).double()
        child = self.parent
        while child is not None:
            if hasattr(child, "previous_requests"):
                child.previous_requests = accepted
            child = getattr(child, "parent", None)
        self.day += 1
        return accepted


def load_policy(directory: Path) -> DynamicStorePolicy:
    """Reconstruct a parent plus store lookup from regular bundle files."""
    return DynamicStorePolicy(directory)
