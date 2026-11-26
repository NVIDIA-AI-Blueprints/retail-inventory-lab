"""Let the retained PPO allocator dispatch stock scheduled to arrive today."""

from collections.abc import Mapping
from pathlib import Path

from inventory_lab.evaluation import PolicyObservation
from inventory_lab.graph.types import CompiledGraph
from torch import Tensor

from .aggregate_policy import SOURCE_DIGEST as SOURCE_DIGEST
from .aggregate_policy import CohortPolicy
from .cohort_policy import RLPolicy


class ScheduledController(RLPolicy):
    """Include publicly scheduled current-day receipts in source availability."""

    def available_stock(self, state) -> Tensor:
        """Offer on-hand stock plus receipts preceding native shipment rationing."""
        stock = super().available_stock(state)
        receipts = self.grouped_sum(
            self.scheduled_pipeline[:, self.e, self.k, 0], self.destination_groups
        )
        return stock + receipts


class ScheduledCohortPolicy(CohortPolicy):
    """Keep the frozen actor and receipt memory with the updated dispatch offer."""

    def reset(self, context: Mapping[str, object]) -> None:
        """Reload the frozen network and clear memory for a physical rollout group."""
        graph = context["graph"]
        if not isinstance(graph, CompiledGraph):
            raise TypeError("Scheduled cohort policy requires a CompiledGraph")
        self.graph = graph
        self.controller = ScheduledController(graph, self.state["parameters"])
        self.controller.actor.load_state_dict(self.state["actor"])
        self.previous_requests: Tensor | None = None

    def act(self, observation: PolicyObservation) -> Tensor:
        """Read public current-day receipts, retaining aggregate actor observations."""
        self.controller.scheduled_pipeline = observation.pipeline
        return super().act(observation)


def load_policy(directory: Path) -> ScheduledCohortPolicy:
    """Reconstruct inference from the bundled actor, parameters, and local sources."""
    return ScheduledCohortPolicy(directory)
