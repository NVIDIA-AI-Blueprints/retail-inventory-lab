"""Offer economically screened alternate routes for unfilled retail DP orders.

The retained action advantages are a policy approximation. Inventory Lab owns
the native projection, transitions, stochastic laws, costs and reported KPIs.
"""

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

import torch
from inventory_lab.evaluation import PolicyObservation
from inventory_lab.sim import proportional_rationing
from torch import Tensor

from .v11_retail_parent import load_policy as load_parent


class ResidualRoutePolicy:
    """Screen additional cross-DC shipments using calibrated retained values."""

    def __init__(self, directory: Path) -> None:
        """Load frozen parent assets and a finite residual-order control recipe."""
        self.parent = load_parent(directory)
        settings = json.loads((directory / "v11-retail.json").read_text())
        if not isinstance(settings, dict) or set(settings) != {
            "enabled",
            "horizon",
            "delay_price",
            "compress_far",
            "reserve",
        }:
            raise ValueError("Expected the five residual-routing settings")
        self.enabled = settings["enabled"]
        self.horizon = settings["horizon"]
        self.delay_price = settings["delay_price"]
        self.compress_far = settings["compress_far"]
        self.reserve = settings["reserve"]
        if any(
            type(value) is not bool
            for value in (self.enabled, self.compress_far, self.reserve)
        ):
            raise ValueError("enabled, compress_far and reserve must be boolean")
        if type(self.horizon) is not int or not 0 <= self.horizon <= 13:
            raise ValueError("horizon must be an integer in [0,13]")
        if (
            isinstance(self.delay_price, bool)
            or not isinstance(self.delay_price, (int, float))
            or not math.isfinite(self.delay_price)
            or not 0 <= self.delay_price <= 5
        ):
            raise ValueError("delay_price must be finite in [0,5]")
        self.hooks: list[tuple[object, Callable, Callable]] = []

    def reset(self, context: Mapping[str, object]) -> None:
        """Reset physical history and capture each final calibrated action grid."""
        for wrapper, original, hook in self.hooks:
            if getattr(wrapper, "allocator", None) is hook:
                wrapper.allocator = original
        self.hooks = []
        self.parent.reset(context)
        self.graph = self.parent.parent.graph
        self.captured: list[tuple[object, Tensor, Tensor, Tensor]] = []
        self.statistics = torch.zeros(5, dtype=torch.float64, device=self.graph.device)
        owner = self.parent
        if self.enabled:
            while owner is not None:
                allocator = getattr(owner, "allocator", None)
                if allocator is not None and hasattr(owner, "state_lookup"):
                    if self.compress_far:
                        owner.interpolation_settings = {
                            **owner.interpolation_settings,
                            "compress_far": True,
                        }
                    calibration = getattr(allocator, "original", None)
                    if calibration is None or not hasattr(calibration, "allocator"):
                        raise ValueError("Expected refined then calibrated allocator")
                    original = calibration.allocator
                    hook = self._capture(owner, original)
                    calibration.allocator = hook
                    self.hooks.append((calibration, original, hook))
                owner = getattr(owner, "parent", None)
            if len(self.hooks) != 2:
                raise ValueError("Expected exactly two retail model owners")

    def _capture(self, owner: object, original: Callable) -> Callable:
        """Bind one owner while leaving its ordinary pair allocation intact."""

        def allocate(
            base: Tensor,
            valid: Tensor,
            quantities: Tensor,
            values: Tensor,
            source_offer: Tensor,
            day: int,
        ) -> Tensor:
            """Save the calibrated grid and return the parent's exact allocation."""
            self.captured.append((owner, valid, quantities, values))
            return original(base, valid, quantities, values, source_offer, day)

        return allocate

    def act(self, observation: PolicyObservation) -> Tensor:
        """Add gated residual options, then ask native projection for final flows."""
        self.captured = []
        requests = self.parent.act(observation)
        if not self.enabled:
            return requests
        graph = self.graph
        proposal = requests.clone()
        batch, _, skus, periods = observation.pipeline.shape
        booked = torch.zeros(batch, graph.num_nodes, skus, periods, device=graph.device)
        booked.scatter_add_(
            1,
            graph.edge_dst[None, :, None, None].expand_as(observation.pipeline),
            observation.pipeline,
        )
        for owner, valid, quantities, values in self.captured:
            primary = requests[:, owner.primary_actions]
            alternate = requests[:, owner.alternate_actions]
            current = primary + alternate
            extra = (quantities - current[..., None]).clamp_min(0)
            edges = graph.action_edge[owner.primary_actions]
            alternate_edges = graph.action_edge[owner.alternate_actions]
            costs = observation.policy_inputs.costs
            premium = (
                costs.shipping[alternate_edges, owner.skus]
                - costs.shipping[edges, owner.skus]
            ).clamp_min(0)
            premium = premium + self.delay_price
            score = values + premium[None, :, None] * extra
            new_setup = (
                (extra > 1e-5)
                & (primary[..., None] > 1e-5)
                & (alternate[..., None] <= 1e-5)
            )
            score += costs.fixed_order[alternate_edges][None, :, None] * new_setup
            score = score.masked_fill(
                quantities + 1e-5 < current[..., None], float("inf")
            )
            chosen_index = score.argmin(-1)
            chosen = quantities.gather(-1, chosen_index[..., None]).squeeze(-1)
            # A primary shipment can be rationed between retained quantity knots.
            # Include that continuous current action as an explicit no-extra-flow
            # alternative, rather than forcing an upward snap to a positive knot.
            position = current / quantities[..., 1].clamp_min(1e-6)
            lower = position.floor().long().clamp(0, values.shape[-1] - 1)
            upper = (lower + 1).clamp_max(values.shape[-1] - 1)
            fraction = (position - lower).clamp(0, 1)
            baseline = values.gather(-1, lower[..., None]).squeeze(-1) * (1 - fraction)
            baseline += values.gather(-1, upper[..., None]).squeeze(-1) * fraction
            chosen_score = score.gather(-1, chosen_index[..., None]).squeeze(-1)
            residual = (chosen - current).clamp_min(0) * valid
            residual *= chosen_score < baseline - 1e-6
            if self.horizon:
                mean = observation.policy_inputs.demand_forecast.mu[
                    :, owner.retailer_rows, owner.skus
                ]
                coverage = observation.inventory[:, owner.nodes, owner.skus]
                coverage = coverage + booked[
                    :, owner.nodes, owner.skus, : self.horizon + 1
                ].sum(-1)
                residual *= coverage < mean * (self.horizon + 1)
            proposal[:, owner.alternate_actions] += residual
            self.statistics[0] += residual.double().sum()
            self.statistics[1] += (residual > 1e-5).double().sum()
        available = observation.inventory.clone()
        available.scatter_add_(
            1,
            graph.edge_dst[None, :, None].expand_as(observation.pipeline[..., 0]),
            observation.pipeline[..., 0],
        )
        owner = self.captured[0][0]
        day = torch.full((batch,), owner.day - 1, device=graph.device, dtype=torch.long)
        if self.reserve:
            # Native projection on a private remaining-resource planning graph
            # keeps the retained actions fixed while screening additional flows.
            # The final projection below still uses the unchanged real graph.
            source_labels = (
                graph.edge_src[graph.action_edge] * graph.num_skus + graph.action_sku
            )
            consumption = torch.zeros_like(available).flatten(1)
            consumption.scatter_add_(
                1, source_labels[None].expand_as(requests), requests
            )
            free_stock = (available - consumption.view_as(available)).clamp_min(0)
            pools = graph.capacity_pools
            action_pool = pools.edge_pool_idx[graph.action_edge]
            active_pool = action_pool >= 0
            usage = torch.zeros(
                batch, pools.pool_daily_cap.numel(), device=graph.device
            )
            usage.scatter_add_(
                1,
                action_pool[active_pool][None].expand(batch, -1),
                requests[:, active_pool]
                * pools.pool_edge_coeff[graph.action_edge[active_pool]][None],
            )
            if pools.cycle_length:
                bucket = (
                    torch.searchsorted(
                        pools.bucket_day_boundaries,
                        day % pools.cycle_length,
                        right=True,
                    )
                    - 1
                )
                capacity = pools.pool_bucket_daily_caps[:, bucket].T
            else:
                capacity = pools.pool_daily_cap[None].expand(batch, -1)
            remaining = (capacity - usage).clamp_min(0)
            private_pools = replace(
                pools,
                pool_bucket_daily_caps=remaining.T.contiguous(),
                bucket_day_boundaries=torch.arange(batch + 1, device=graph.device),
                cycle_length=batch,
            )
            private_graph = replace(graph, capacity_pools=private_pools)
            extra = proportional_rationing(
                (proposal - requests).clamp_min(0),
                free_stock,
                private_graph,
                time_step=torch.arange(batch, device=graph.device),
            )[:, graph.action_edge, graph.action_sku].clamp_min(0)
            proposal = requests + extra
        accepted = proportional_rationing(
            proposal, available.clamp_min(0), graph, time_step=day
        )[:, graph.action_edge, graph.action_sku].clamp_min(0)
        self.statistics[2] += (accepted - requests).clamp_min(0).double().sum()
        self.statistics[3] += (requests - accepted).clamp_min(0).double().sum()
        self.statistics[4] += 1
        child = self.parent
        while child is not None:
            if hasattr(child, "previous_requests"):
                child.previous_requests = accepted
            child = getattr(child, "parent", None)
        return accepted


def load_policy(directory: Path) -> ResidualRoutePolicy:
    """Reconstruct this deterministic residual-route policy from regular files."""
    return ResidualRoutePolicy(directory)
