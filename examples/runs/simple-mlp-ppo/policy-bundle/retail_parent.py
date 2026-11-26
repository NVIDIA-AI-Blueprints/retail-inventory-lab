"""Supplier control using booked-receipt projections and whole regular lots."""

import json
from pathlib import Path

import torch
from inventory_lab.evaluation import PolicyObservation
from inventory_lab.sim.rationing import proportional_rationing
from torch import Tensor

from .supply_base import DualIndexPolicy


class ProjectedSupplier(DualIndexPolicy):
    """Retain the frozen stack while replacing upstream shipment requests."""

    def __init__(self, directory: Path) -> None:
        """Read immutable coefficients alongside the retained supplier stack."""
        super().__init__(directory)
        self.settings = json.loads((directory / "supply.json").read_text())

    def _setting(self, name: str, default: float) -> Tensor:
        """Broadcast a scalar, cohort vector, or population matrix to DC items."""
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
        return value[:, self.group_up]

    def _allocate_whole(self, requests: Tensor, mask: Tensor, priority: Tensor) -> None:
        """Pack complete upstream lots by inventory urgency before native validation."""
        pools = self.graph.capacity_pools
        action_pools = pools.edge_pool_idx[self.edge]
        for pool in range(pools.pool_daily_cap.numel()):
            actions = torch.where(mask & (action_pools == pool))[0]
            if not actions.numel():
                continue
            quantity = requests[:, actions]
            score = priority[:, self.destination[actions]]
            score = score.masked_fill(quantity <= 0, float("inf"))
            order = score.argsort(dim=-1, stable=True)
            ranked = quantity.gather(-1, order)
            consumed = ranked.cumsum(-1) - ranked
            capacity = pools.pool_daily_cap[pool]
            packed = torch.minimum(ranked, (capacity - consumed).clamp_min(0))
            result = torch.zeros_like(quantity).scatter_(1, order, packed)
            requests[:, actions] = result

    def act(self, observation: PolicyObservation) -> Tensor:
        """Project booked stocks against stationary demand before fast orders."""
        # Retain the exact parent retail requests and use its regular ordering
        # recipe as the reference for a controlled projected-stock comparison.
        base = super().act(observation)
        graph = self.graph
        controller = self.parent.controller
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
        booked = torch.zeros(
            observation.pipeline.shape[0],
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
        receipts = booked[:, self.node_up, self.sku_up]
        inventory = observation.inventory[:, self.node_up, self.sku_up]
        cumulative = receipts.cumsum(-1)
        lead_days = torch.tensor([3, 5, 8], device=graph.device)
        lead_weights = torch.tensor([0.20, 0.65, 0.15], device=graph.device)
        lead_stock = inventory[..., None] + cumulative[..., lead_days]
        safety = self._setting("projection_safety", 0.8)
        if safety.ndim == 0:
            safety = safety[None, None]
        buffer = self._setting("projection_buffer", 1.0)
        if buffer.ndim == 0:
            buffer = buffer[None, None]
        target = (
            mean[..., None] * (lead_days + 1 + buffer[..., None])
            + safety[..., None] * (variance[..., None] * (lead_days + 1)).sqrt()
        )
        fast_desired = ((target - lead_stock).clamp_min(0) * lead_weights).sum(-1)
        fast_desired = torch.where(
            fast_desired >= self._setting("projection_lot", 0.6) * q0,
            fast_desired,
            0.0,
        )
        requests = base.clone()
        if self.settings.get("regular_mode", "retained") == "whole":
            regular_lead = observation.policy_inputs.lead_time_forecast.mu[
                :, self.edges[self.upstream]
            ]
            position = inventory + receipts.sum(-1)
            trigger = (
                mean
                * (
                    regular_lead
                    + self._parameter("regular_buffer", 0.0)
                    + self._setting("regular_buffer_delta", 0.0)
                )
                + self._parameter("regular_safety", 1.0)
                * (variance * regular_lead).sqrt()
            )
            lot = self._parameter("regular_lot", 2.0) * q0
            lot = lot * self._setting("regular_lot_scale", 1.0)
            quantity = torch.where(
                position <= trigger,
                (trigger + lot - position).clamp_min(0),
                0.0,
            )
            quantity = torch.where(
                quantity >= self._parameter("regular_gate", 0.15) * q0,
                quantity,
                0.0,
            )
            regular = torch.zeros(base.shape[0], controller.D, device=graph.device)
            regular[:, self.upstream] = quantity
            primary_actions = self.inbound & self.primary
            requests[:, primary_actions] = regular[:, self.destination[primary_actions]]
            deficit = position / mean.clamp_min(0.01) - regular_lead
            importance = self._setting("economic_priority", 0.0)
            holding = observation.policy_inputs.costs.holding[self.node_up, self.sku_up]
            deficit = deficit + importance * holding[None] / 0.02
            priority = torch.full_like(regular, float("inf"))
            priority[:, self.upstream] = deficit
            self._allocate_whole(requests, primary_actions, priority)
        if self.settings.get("regular_mode", "retained") == "smooth":
            regular_lead = observation.policy_inputs.lead_time_forecast.mu[
                :, self.edges[self.upstream]
            ]
            full_position = inventory + receipts.sum(-1)
            regular_target = (
                mean * (regular_lead + self._setting("regular_buffer", 5.0))
                + self._setting("regular_safety", 0.5)
                * (variance * regular_lead).sqrt()
            )
            quantity = (regular_target - full_position).clamp_min(0)
            quantity = torch.minimum(quantity, mean * self._setting("regular_cap", 2.0))
            quantity = torch.where(
                quantity >= self._setting("regular_gate", 0.15) * q0,
                quantity,
                0.0,
            )
            regular = torch.zeros(base.shape[0], controller.D, device=graph.device)
            regular[:, self.upstream] = quantity
            primary_actions = self.inbound & self.primary
            requests[:, primary_actions] = regular[:, self.destination[primary_actions]]
        fast_actions = self.inbound & ~self.primary
        desired_fast = torch.zeros(base.shape[0], controller.D, device=graph.device)
        desired_fast[:, self.upstream] = fast_desired
        weight = self._setting("projection_weight", 1.0)
        if weight.ndim == 0:
            weight = weight[None, None]
        full_weight = torch.zeros_like(desired_fast)
        full_weight[:, self.upstream] = weight
        requests[:, fast_actions] = (
            1 - full_weight[:, self.destination[fast_actions]]
        ) * base[:, fast_actions] + full_weight[
            :, self.destination[fast_actions]
        ] * desired_fast[:, self.destination[fast_actions]]
        available = observation.inventory.clone()
        available.scatter_add_(
            1,
            graph.edge_dst[None, :, None].expand_as(observation.pipeline[..., 0]),
            observation.pipeline[..., 0],
        )
        day = torch.full(
            (base.shape[0],), self.day - 1, dtype=torch.long, device=graph.device
        )
        accepted = proportional_rationing(
            requests.clamp_min(0), available.clamp_min(0), graph, time_step=day
        )[:, self.edge, self.sku].clamp_min(0)
        self.parent.previous_requests = accepted
        return accepted


def load_policy(directory: Path) -> ProjectedSupplier:
    """Reconstruct a causal supplier controller using only regular local files."""
    return ProjectedSupplier(directory)
