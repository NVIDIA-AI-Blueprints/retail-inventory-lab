"""Rank cheap upstream lots by future booked-stock coverage."""

import json
import math
from collections.abc import Mapping
from pathlib import Path

import torch
from inventory_lab.evaluation import PolicyObservation
from inventory_lab.graph.types import CompiledGraph
from torch import Tensor

from .v7_supply_parent import load_policy as load_parent


class TimedPrioritySupplier:
    """Preserve requests while making primary capacity sensitive to receipt dates."""

    def __init__(self, directory: Path) -> None:
        """Load a complete frozen parent and finite priority mixture."""
        self.parent = load_parent(directory)
        self.settings = json.loads((directory / "v7-supply.json").read_text())
        self.mix = self.settings.get("timing_mix", 0.5)
        if isinstance(self.mix, bool) or not isinstance(self.mix, (int, float)):
            raise ValueError("timing_mix must be a finite number in [0, 2]")
        if not math.isfinite(self.mix) or not 0 <= self.mix <= 2:
            raise ValueError("timing_mix must be a finite number in [0, 2]")
        self.observation: PolicyObservation | None = None

    def reset(self, context: Mapping[str, object]) -> None:
        """Rebuild the native graph maps and attach the priority-only hook."""
        graph = context["graph"]
        if not isinstance(graph, CompiledGraph):
            raise TypeError("Timed supplier requires CompiledGraph")
        self.graph = graph
        self.parent.reset(context)
        feedback = self.parent
        while not hasattr(feedback, "dispatch_mean"):
            feedback = feedback.parent
        self.feedback = feedback
        child = self.parent
        while not hasattr(child, "node_up"):
            child = child.parent
        if child is not getattr(self, "supplier", None):
            self.original_allocate = child._allocate_whole
        self.supplier = child
        child._allocate_whole = self._allocate
        self.observation = None

    def _allocate(self, requests: Tensor, mask: Tensor, priority: Tensor) -> None:
        """Mix full-position urgency with time-resolved projected stock coverage."""
        if self.mix == 0:
            self.original_allocate(requests, mask, priority)
            return
        observation = self.observation
        if observation is None:
            raise RuntimeError("Priority allocation requires a current observation")
        graph, supplier = self.graph, self.supplier
        controller = supplier.parent.controller
        forecast = observation.policy_inputs.demand_forecast
        incidence = controller.parent._active_retailer_mask[None]
        mean = (forecast.mu[:, :, supplier.skus].permute(0, 2, 1) * incidence).sum(-1)
        mean = mean[:, supplier.upstream]
        # The retained outer controller's dispatch EMA is available causally by
        # its second packing call; initialization uses the public demand mean.
        dispatch = self.feedback.dispatch_mean
        if dispatch is not None:
            mix = self.feedback._parameter("dispatch_mix", 0.0)
            mean = (1 - mix) * mean + mix * dispatch
        mean = mean * self.feedback._parameter("mean_scale", 1.0)
        booked = torch.zeros(
            requests.shape[0],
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
        receipts = booked[:, supplier.node_up, supplier.sku_up].cumsum(-1)
        stock = observation.inventory[:, supplier.node_up, supplier.sku_up]
        days = torch.tensor([7, 10, 13], device=graph.device)
        weights = torch.tensor([0.6, 0.3, 0.1], device=graph.device)
        coverage = (
            (stock[..., None] + receipts[..., days]) / mean[..., None].clamp_min(0.01)
            - days
            - 1
        )
        timed = (coverage * weights).sum(-1)
        adjusted = priority.clone()
        current = priority[:, supplier.upstream]
        adjusted[:, supplier.upstream] = current + self.mix * (timed - current)
        self.original_allocate(requests, mask, adjusted)

    def act(self, observation: PolicyObservation) -> Tensor:
        """Return native-feasible parent requests with altered primary priorities."""
        self.observation = observation
        return self.parent.act(observation)


def load_policy(directory: Path) -> TimedPrioritySupplier:
    """Load the priority-only supplier without its search or training context."""
    return TimedPrioritySupplier(directory)
