"""Frozen arrival-date feedback refinement of the retained PPO replenisher.

Only public booked receipts, forecasts, and inventory determine the additional
feedback. Inventory Lab owns actual transitions, accepted flows, and costs.
"""

import json
from collections.abc import Mapping
from pathlib import Path

import torch
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.policies.baseline_ss import _compute_inventory_position
from torch import Tensor

from .allocator import Allocator
from .information import business_view
from .scheduled_base import ScheduledCohortPolicy, ScheduledController


class ArrivalController(ScheduledController):
    """Adjust stable parent orders using four centered booked-receipt features."""

    def __init__(self, graph: CompiledGraph, parameters: dict, lean: dict) -> None:
        """Load the actor and independently selected upstream/store coefficients."""
        super().__init__(graph, parameters)
        self.lean = lean
        self.store = graph.retailer_mask[self.nodes]
        threshold = torch.as_tensor(
            lean.get("root_threshold", [0.0] * 18), device=graph.device
        )
        log_lot = torch.as_tensor(
            lean.get("root_log_lot", [0.0] * 18), device=graph.device
        )
        self.parent.delta = self.parent.delta + threshold[..., self.speed_group_index]
        self.parent.beta = self.parent.beta * log_lot[..., self.speed_group_index].exp()

    def __call__(self, state) -> Tensor:
        """Retain the actor response with the selected upstream value adjustment."""
        if "root_value_bias" not in self.lean:
            return super().__call__(state)
        state = business_view(state)
        with torch.no_grad():
            location, _ = self.actor.module[0].module(self.features(state))
            control = location.tanh().reshape(-1, 18, 3)
            bias = torch.as_tensor(self.lean["root_value_bias"], device=location.device)
            control[..., 2] = (control[..., 2] + bias).clamp(-1, 1)
            self.last_control = control.flatten(1)
            return Allocator.__call__(self, state, self.last_control)

    def _coefficient(self, name: str, default: float) -> Tensor:
        """Broadcast scalar or batched eighteen-cohort coefficients to lines."""
        value = torch.as_tensor(self.lean.get(name, default), device=self.graph.device)
        if value.ndim == 0:
            return value
        if value.ndim == 1:
            value = value[None]
        if value.shape[-1] == 1:
            return value
        return value[:, self.speed_group_index]

    def _weekday_coefficient(self, name: str) -> Tensor:
        """Select one scalar or population-row control for the current weekday."""
        value = torch.as_tensor(self.lean[name], device=self.graph.device)
        if value.ndim == 1:
            return value[self.day % 7]
        if value.ndim == 2:
            return value[:, self.day % 7, None]
        raise ValueError("Weekday coefficients require seven values per policy")

    def fast_allocate(
        self,
        state,
        need: Tensor,
        lot: Tensor,
        marginal: Tensor,
        price: Tensor,
        bucket: int,
    ) -> Tensor:
        """Compute public mean flows and apply the frozen arrival feedback map."""
        incidence = self.parent._active_retailer_mask[None]
        forecast = state.policy_inputs.demand_forecast
        mu = (forecast.mu[:, :, self.skus].permute(0, 2, 1) * incidence).sum(-1)
        return self._affine_allocate(state, need, lot, marginal, price, bucket, mu)

    def _affine_allocate(
        self,
        state,
        need: Tensor,
        lot: Tensor,
        marginal: Tensor,
        price: Tensor,
        bucket: int,
        mu: Tensor,
    ) -> Tensor:
        """Refine requests while capping the full undiscounted stock position."""
        weights = torch.as_tensor(self.lean["eta_weights"], device=mu.device)
        if weights.ndim == 1:
            weights = weights[None, None, :]
        elif weights.ndim == 2:
            weights = weights[:, None, :]
        elif weights.ndim == 3:
            weights = weights[:, self.speed_group_index, :]
        else:
            raise ValueError("Expected global or eighteen-cohort ETA coefficients")
        position = _compute_inventory_position(state, self.graph)[
            :, self.nodes, self.skus
        ]
        adjusted = position.clone()
        for day, survival in enumerate((1.0, 0.85, 0.15, 0.15)):
            arriving = self.grouped_sum(
                self.scheduled_pipeline[:, self.e, self.k, day], self.destination_groups
            )
            adjusted = adjusted + (weights[..., day] - 1) * (arriving - mu * survival)
        q0, _, quantity, trigger, _ = self.parent.compute_reorder_levels(state)
        control = self.last_control.reshape(-1, 18, 3)[:, self.speed_group_index]
        lead = state.policy_inputs.lead_time_forecast.mu[:, self.parent.active_edge_idx]
        weekend = (
            self.parameters["weekend"] * float(self.day % 7 in (3, 4)) * mu * self.store
        )
        trigger = (
            trigger + mu * lead.sqrt() + weekend + (-0.25 + 2 * control[..., 0]) * q0
        )
        trigger = trigger + self._coefficient("offset", 0.0) * q0
        if "phase_offset" in self.lean:
            trigger = trigger + mu * self._weekday_coefficient("phase_offset")
        beta = self._coefficient("beta", 1.0)
        if "phase_log_lot" in self.lean:
            beta = beta * self._weekday_coefficient("phase_log_lot").exp()
        target = trigger + quantity * control[..., 1].exp() * beta
        gain = self._coefficient("gain", 1.0)
        desired = torch.where(
            adjusted <= trigger, (target - adjusted).clamp_min(0) * gain, 0
        )
        full_cap = (
            target + float(self.lean.get("cap_lots", 2.0)) * q0 - position
        ).clamp_min(0)
        desired = torch.minimum(desired, full_cap)
        need = torch.where(self.store, desired, need)
        lot = torch.where(self.store, lot * beta, lot)
        scale = self._coefficient("marginal_scale", 1.0)
        marginal = torch.where(
            self.store[None, None],
            marginal * scale[:, None] if scale.ndim else marginal * scale,
            marginal,
        )
        return super().fast_allocate(state, need, lot, marginal, price, bucket)


class ArrivalPolicy(ScheduledCohortPolicy):
    """Portable retained PPO actor with selected arrival feedback coefficients."""

    def __init__(self, directory: Path) -> None:
        """Load inference assets without any search or training dependencies."""
        super().__init__(directory)
        self.lean = json.loads((directory / "arrival.json").read_text())

    def reset(self, context: Mapping[str, object]) -> None:
        """Reload actor weights and clear history for one physical rollout group."""
        graph = context["graph"]
        if not isinstance(graph, CompiledGraph):
            raise TypeError("Arrival policy requires a CompiledGraph")
        self.graph = graph
        self.controller = ArrivalController(
            graph, dict(self.state["parameters"]), self.lean
        )
        self.controller.actor.load_state_dict(self.state["actor"])
        self.previous_requests: Tensor | None = None


def load_policy(directory: Path) -> ArrivalPolicy:
    """Reconstruct the frozen native policy using only bundled inference files."""
    return ArrivalPolicy(directory)
