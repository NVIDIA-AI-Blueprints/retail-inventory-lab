"""Bound late regular-lot growth and gate final blended expedited requests.

These are causal shipment heuristics. Inventory Lab alone owns transitions,
resource constraints, inventory accounting, and charged costs.
"""

import json
import math
from collections.abc import Mapping
from pathlib import Path

import torch
from inventory_lab.evaluation import PolicyObservation
from inventory_lab.graph.types import CompiledGraph
from torch import Tensor

from .v10_supply_parent import load_policy as load_parent


class LotShapeSupplier:
    """Prevent wait-for-capacity deficits from enlarging regular shipment lots."""

    def __init__(self, directory: Path) -> None:
        """Read regular EOQ caps and final expedited EOQ thresholds."""
        self.parent = load_parent(directory)
        settings = json.loads((directory / "v10-supply.json").read_text())
        if not isinstance(settings, dict) or set(settings) != {
            "regular_cap",
            "fast_gate",
        }:
            raise ValueError("Expected regular_cap and fast_gate settings")
        for name, value in settings.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be finite and nonnegative")
            if not math.isfinite(value) or not 0 <= value <= 20:
                raise ValueError(f"{name} must be finite in [0,20]")
        self.regular_cap = float(settings["regular_cap"])
        self.fast_gate = float(settings["fast_gate"])
        self.observation: PolicyObservation | None = None

    def reset(self, context: Mapping[str, object]) -> None:
        """Reset the parent once and install a physical-episode lot-size hook."""
        self.parent.reset(context)
        graph = context["graph"]
        if not isinstance(graph, CompiledGraph):
            raise TypeError("Lot shaping requires a CompiledGraph")
        self.graph = graph
        child = self.parent
        while not hasattr(child, "node_up"):
            child = child.parent
        if child is not getattr(self, "supplier", None):
            self.original_allocate = child._allocate_whole
        self.supplier = child
        child._allocate_whole = self._allocate
        self.fast = graph.supplier_mask[graph.edge_src[graph.action_edge]] & (
            graph.edge_priority[graph.action_edge] > 1
        )
        self.observation = None

    def _allocate(self, requests: Tensor, mask: Tensor, priority: Tensor) -> None:
        """Cap a late regular order by a fixed EOQ multiple before retained packing."""
        if self.regular_cap:
            observation = self.observation
            if observation is None:
                raise RuntimeError("Regular lot shaping needs a current observation")
            supplier = self.supplier
            controller = supplier.parent.controller
            eoq, _, _, _, _ = controller.parent.compute_reorder_levels(observation)
            actions = torch.where(mask)[0]
            cap = eoq[:, supplier.destination[actions]] * self.regular_cap
            requests[:, actions] = torch.minimum(requests[:, actions], cap)
        self.original_allocate(requests, mask, priority)

    def act(self, observation: PolicyObservation) -> Tensor:
        """Keep all retained decisions except regular caps and the final fast gate."""
        self.observation = observation
        requests = self.parent.act(observation)
        if not self.fast_gate:
            return requests
        supplier = self.supplier
        controller = supplier.parent.controller
        eoq, _, _, _, _ = controller.parent.compute_reorder_levels(observation)
        threshold = eoq[:, supplier.destination[self.fast]] * self.fast_gate
        quantity = requests[:, self.fast]
        requests = requests.clone()
        requests[:, self.fast] = torch.where(quantity >= threshold, quantity, 0.0)
        child = self.parent
        while child is not None:
            if hasattr(child, "previous_requests"):
                child.previous_requests = requests
            child = getattr(child, "parent", None)
        return requests


def load_policy(directory: Path) -> LotShapeSupplier:
    """Load all deterministic inference assets from the exported directory."""
    return LotShapeSupplier(directory)
