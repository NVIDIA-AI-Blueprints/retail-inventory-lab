"""Rank cheap replenishment lots by urgency and setup amortization.

This is a policy score, not a second simulator cost implementation. Native
Inventory Lab retains every allocation, transition, charge, and KPI.
"""

import json
import math
from collections.abc import Mapping
from pathlib import Path

import torch
from inventory_lab.evaluation import PolicyObservation
from inventory_lab.graph.types import CompiledGraph
from torch import Tensor

from .v9_supply_parent import load_policy as load_parent


class EconomicLotPriority:
    """Prefer economical lots within the existing regular supplier requests."""

    def __init__(self, directory: Path) -> None:
        """Load parent inference assets and two bounded score coefficients."""
        self.parent = load_parent(directory)
        settings = json.loads((directory / "v9-supply.json").read_text())
        if not isinstance(settings, dict) or set(settings) != {
            "holding_weight",
            "setup_weight",
        }:
            raise ValueError("Expected holding_weight and setup_weight only")
        for name, value in settings.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or abs(value) > 100
            ):
                raise ValueError(f"{name} must be finite and within [-100, 100]")
        self.holding_weight = float(settings["holding_weight"])
        self.setup_weight = float(settings["setup_weight"])
        self.observation: PolicyObservation | None = None

    def reset(self, context: Mapping[str, object]) -> None:
        """Reset parent history and hook the already timed regular-lot score."""
        graph = context["graph"]
        if not isinstance(graph, CompiledGraph):
            raise TypeError("Economic lot priority requires CompiledGraph")
        self.graph = graph
        self.parent.reset(context)
        timed = self.parent
        while not hasattr(timed, "original_allocate"):
            timed = timed.parent
        # The outer parent's timed hook persists over repeated resets. Restore
        # its unwrapped base allocator before installing this wrapper again.
        if timed is not getattr(self, "timed", None):
            self.original_allocate = timed.original_allocate
        self.timed = timed
        timed.original_allocate = self._allocate
        self.observation = None

    def _allocate(self, requests: Tensor, mask: Tensor, priority: Tensor) -> None:
        """Add quantity-dependent CU/unit score proxies, then pack native lots."""
        if self.holding_weight == 0 and self.setup_weight == 0:
            self.original_allocate(requests, mask, priority)
            return
        observation = self.observation
        if observation is None:
            raise RuntimeError("Economic packing needs a current observation")
        supplier = self.timed.supplier
        graph = self.graph
        actions = torch.where(mask)[0]
        destination = supplier.destination[actions]
        node = graph.edge_dst[graph.action_edge[actions]]
        sku = graph.action_sku[actions]
        quantity = requests[:, actions]
        controller = supplier.parent.controller
        incidence = controller.parent._active_retailer_mask[None]
        forecast = observation.policy_inputs.demand_forecast
        mean = (forecast.mu[:, :, supplier.skus].permute(0, 2, 1) * incidence).sum(-1)
        mean = mean[:, destination].clamp_min(0.01)
        coverage = priority[:, destination]
        # A positive projected stock position and half of the proposed lot
        # approximate the waiting time of an incremental regular unit. K/q
        # discourages using scarce cheap capacity for tiny activated lots.
        holding = observation.policy_inputs.costs.holding[node, sku][None]
        fixed = observation.policy_inputs.costs.fixed_order[graph.action_edge[actions]][
            None
        ]
        waiting = (coverage + 0.5 * quantity / mean).clamp_min(0)
        holding_proxy = holding * waiting
        setup_proxy = fixed / quantity.clamp_min(0.1)
        adjustment = (
            self.holding_weight * holding_proxy + self.setup_weight * setup_proxy
        )
        adjusted = priority.clone()
        adjusted[:, destination] = coverage + adjustment
        self.original_allocate(requests, mask, adjusted)

    def act(self, observation: PolicyObservation) -> Tensor:
        """Return finite parent requests with economical regular-lot rankings."""
        self.observation = observation
        return self.parent.act(observation)


def load_policy(directory: Path) -> EconomicLotPriority:
    """Reconstruct the complete frozen economical lot-priority policy."""
    return EconomicLotPriority(directory)
