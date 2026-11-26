"""Portable decision-time adapter for the retained PPO cohort/refill actor."""

from collections.abc import Mapping
from pathlib import Path

import torch
from inventory_lab.evaluation import PolicyObservation
from inventory_lab.graph.types import CompiledGraph
from torch import Tensor

from .cohort_policy import RLPolicy

SOURCE_DIGEST = "f8ff8bb80f8623c290edb328648b1b113cd476ecc978fe523e0f3d0f446ec940"


class CohortPolicy:
    """Run the actor using on-hand stock, aggregate pipeline, and request history."""

    def __init__(self, directory: Path) -> None:
        """Load the sealed tensor-and-configuration checkpoint on CPU."""
        self.state = torch.load(
            directory / "actor.pt", map_location="cpu", weights_only=True
        )

    def reset(self, context: Mapping[str, object]) -> None:
        """Reconstruct the actor and clear shipment memory for one rollout group."""
        graph = context["graph"]
        if not isinstance(graph, CompiledGraph):
            raise TypeError("Cohort refill requires an Inventory Lab CompiledGraph")
        self.graph = graph
        self.controller = RLPolicy(graph, self.state["parameters"])
        self.controller.actor.load_state_dict(self.state["actor"])
        self.previous_requests: Tensor | None = None

    def act(self, observation: PolicyObservation) -> Tensor:
        """Request bounded shipments from the fixed refill allocator.

        The public observation omits accepted shipments. The previous
        capacity-projected requests supply the receipt filter's shipment
        estimate. The filter checks reconciliation with observed pipeline.
        """
        from .information import BusinessState

        business = BusinessState.__new__(BusinessState)
        business.inventory = observation.inventory
        business.pipeline = observation.pipeline.sum(-1, keepdim=True)
        business.policy_inputs = observation.policy_inputs
        business._policy_inputs_origin = None
        business._policy_inputs_origin_snapshot = None
        business._policy_inputs_configured_source = None
        accepted_estimate = torch.zeros_like(business.pipeline[..., 0])
        if self.previous_requests is not None:
            accepted_estimate[:, self.graph.action_edge, self.graph.action_sku] = (
                self.previous_requests
            )
        business.realized_shipments = accepted_estimate
        requests = self.controller(business)
        self.previous_requests = requests
        return requests


def load_policy(directory: Path) -> CohortPolicy:
    """Load the staged policy independently of the training checkout."""
    return CohortPolicy(directory)
