"""Interpolate public store state and representative DP action values."""

import itertools
import json
from dataclasses import replace
from pathlib import Path

import torch
from inventory_lab.evaluation.bundle import PolicyObservation
from torch import Tensor

from .v5_store_base import DynamicStorePolicy


class InterpolatedStorePolicy(DynamicStorePolicy):
    """Retain native-model decisions with continuous observed-state interpolation."""

    def __init__(self, directory: Path) -> None:
        """Load parent tables and the declared interpolation settings."""
        super().__init__(directory)
        self.interpolation_settings = json.loads(
            (directory / "interpolation.json").read_text()
        )
        if (directory / "slow-retail-dp.pt").is_file():
            from .dp_parent import load_policy as load_fast

            self.parent = load_fast(directory)
            self.asset = torch.load(
                directory / "slow-retail-dp.pt", map_location="cpu", weights_only=True
            )

    def act(self, observation: PolicyObservation) -> Tensor:
        """Optionally divide orders across independently sampled delivery routes."""
        from inventory_lab.sim import proportional_rationing

        local_observation = observation
        if self.interpolation_settings.get("compress_far", False):
            pipeline = observation.pipeline.clone()
            edges = self.graph.retailer_mask[self.graph.edge_dst]
            pipeline[:, edges, :, 3] += pipeline[:, edges, :, 4:].sum(-1)
            pipeline[:, edges, :, 4:] = 0
            local_observation = replace(observation, pipeline=pipeline)
        requests = super().act(local_observation)
        fraction = float(self.interpolation_settings.get("split_fraction", 0.0))
        emergency_horizon = float(
            self.interpolation_settings.get("emergency_horizon", 0.0)
        )
        if fraction <= 0 and emergency_horizon <= 0:
            return requests
        split = requests[:, self.primary_actions] * fraction
        requests[:, self.primary_actions] -= split
        requests[:, self.alternate_actions] += split
        if emergency_horizon > 0:
            graph = self.graph
            mean = observation.policy_inputs.demand_forecast.mu[
                :, self.retailer_rows, self.skus
            ]
            booked = torch.zeros(
                requests.shape[0],
                graph.num_nodes,
                graph.num_skus,
                observation.pipeline.shape[-1],
                device=requests.device,
            )
            booked.scatter_add_(
                1,
                graph.edge_dst[None, :, None, None].expand_as(observation.pipeline),
                observation.pipeline,
            )
            coverage = observation.inventory[:, self.nodes, self.skus] + booked[
                :, self.nodes, self.skus, : max(1, round(emergency_horizon))
            ].sum(-1)
            urgent = coverage < mean * emergency_horizon
            residual = (
                self.last_desired
                - requests[:, self.primary_actions]
                - requests[:, self.alternate_actions]
            ).clamp_min(0)
            cap = float(self.interpolation_settings.get("emergency_cap", 1.0))
            residual = (
                torch.minimum(residual, mean * cap) * urgent * self.model_supported
            )
            requests[:, self.alternate_actions] += residual
        source_offer = observation.inventory.clone()
        source_offer.scatter_add_(
            1,
            self.graph.edge_dst[None, :, None].expand_as(observation.pipeline[..., 0]),
            observation.pipeline[..., 0],
        )
        day = torch.full(
            (requests.shape[0],), self.day - 1, device=requests.device, dtype=torch.long
        )
        accepted = proportional_rationing(
            requests, source_offer.clamp_min(0), self.graph, time_step=day
        )[:, self.graph.action_edge, self.graph.action_sku].clamp_min(0)
        child = self.parent
        while child is not None:
            if hasattr(child, "previous_requests"):
                child.previous_requests = accepted
            child = getattr(child, "parent", None)
        return accepted

    def _models(self, observation: PolicyObservation) -> None:
        """Match native economic classes and bracket mean representatives."""
        super()._models(observation)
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
        distance = mean[..., None] - self.model_mean
        lower_distance = distance.masked_fill(~eligible | (distance < 0), float("inf"))
        upper_distance = (-distance).masked_fill(
            ~eligible | (distance > 0), float("inf")
        )
        self.lower_model = lower_distance.argmin(-1)
        self.upper_model = upper_distance.argmin(-1)
        self.lower_model = torch.where(
            torch.isfinite(lower_distance.amin(-1)), self.lower_model, self.model_index
        )
        self.upper_model = torch.where(
            torch.isfinite(upper_distance.amin(-1)), self.upper_model, self.model_index
        )
        low_mean = self.model_mean[self.lower_model]
        high_mean = self.model_mean[self.upper_model]
        self.model_fraction = (
            (mean - low_mean) / (high_mean - low_mean).clamp_min(1e-6)
        ).clamp(0, 1)

    def _state_values(
        self, table: Tensor, models: Tensor, scaled: Tensor, bounded: Tensor
    ) -> Tensor:
        """Interpolate the four observable inventory/arrival coordinates."""
        dimensions = 4 if self.interpolation_settings.get("full_state", True) else 1
        lower = bounded.clone()
        lower[..., :dimensions] = scaled[..., :dimensions].floor().long().clamp_min(0)
        lower = torch.minimum(lower, self.limits)
        fraction = (scaled - lower).clamp(0, 1)
        result = torch.zeros(*scaled.shape[:2], table.shape[-1], device=table.device)
        total_weight = torch.zeros_like(scaled[..., 0])
        for corner in itertools.product((0, 1), repeat=dimensions):
            coordinates = lower.clone()
            weight = torch.ones_like(total_weight)
            for axis, upper in enumerate(corner):
                coordinates[..., axis] = (coordinates[..., axis] + upper).clamp_max(
                    self.limits[axis]
                )
                weight *= fraction[..., axis] if upper else 1 - fraction[..., axis]
            index = self.state_lookup[
                coordinates[..., 0],
                coordinates[..., 1],
                coordinates[..., 2],
                coordinates[..., 3],
            ].long()
            weight *= index >= 0
            result += table[models, index.clamp_min(0)].float() * weight[..., None]
            total_weight += weight
        nearest = self.state_lookup[
            bounded[..., 0], bounded[..., 1], bounded[..., 2], bounded[..., 3]
        ].long()
        fallback = table[models, nearest.clamp_min(0)].float()
        return torch.where(
            total_weight[..., None] > 1e-6,
            result / total_weight[..., None].clamp_min(1e-6),
            fallback,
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
        """Allocate interpolated DP action advantages with the inherited allocator."""
        from inventory_lab.sim import proportional_rationing

        graph = self.graph
        table = self.advantages[self.cost_index]
        if self.weekday_advantages is not None:
            table = self.weekday_advantages[self.day % 7, self.cost_index]
        if self.interpolation_settings.get("models", False):
            low_value = self._state_values(table, self.lower_model, scaled, bounded)
            high_value = self._state_values(table, self.upper_model, scaled, bounded)
            fraction = self.model_fraction[..., None]
            values = low_value * (1 - fraction) + high_value * fraction
        else:
            values = self._state_values(table, self.model_index, scaled, bounded)
        choices = values.shape[-1]
        amounts = (
            torch.arange(choices, device=graph.device)[None, None]
            * self.step_days
            * mean[..., None]
        )
        if self.interpolation_settings.get("scale_values", False):
            values *= (mean / self.model_mean[self.model_index])[..., None]
        selected = values.argmin(-1)
        desired = amounts.gather(-1, selected[..., None]).squeeze(-1)
        self.last_desired = desired * valid
        allocated = self.allocator(base, valid, amounts, values, source_offer, self.day)
        day = torch.full(
            (mean.shape[0],), self.day, device=graph.device, dtype=torch.long
        )
        accepted = proportional_rationing(
            allocated, source_offer, graph, time_step=day
        )[:, graph.action_edge, graph.action_sku].clamp_min(0)
        return accepted, desired


def load_policy(directory: Path) -> InterpolatedStorePolicy:
    """Reconstruct the independently reloadable interpolation policy."""
    return InterpolatedStorePolicy(directory)
