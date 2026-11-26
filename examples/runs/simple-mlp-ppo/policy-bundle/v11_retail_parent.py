"""Refine retained retail Bellman actions between coarse quantity-grid knots.

The quadratic action-value interpolant is a policy approximation. The existing
allocator chooses complete physical requests and native Inventory Lab owns all
feasibility, dynamics, sampling, charged costs and reported KPIs.
"""

import json
from collections.abc import Callable, Mapping
from pathlib import Path

import torch
from inventory_lab.evaluation import PolicyObservation
from torch import Tensor

from .v10_retail_parent import load_policy as load_parent


class RefinedAllocator:
    """Offer intermediate order quantities with local positive-action curvature."""

    def __init__(
        self,
        original: Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, int], Tensor],
        degree: int,
    ) -> None:
        """Keep the calibrated whole-pair allocator and interpolation degree."""
        self.original = original
        self.degree = degree
        self.setup: Tensor | None = None

    def __call__(
        self,
        base: Tensor,
        valid: Tensor,
        quantities: Tensor,
        values: Tensor,
        source_offer: Tensor,
        day: int,
    ) -> Tensor:
        """Double action resolution without changing observations or parent grids.

        Choice zero remains exactly zero. Positive actions use the nearest three
        positive knots for quadratic interpolation, including extrapolation to
        the first half-step. This preserves the setup discontinuity instead of
        linearly amortizing its cost toward the zero order.
        """
        if self.degree == 0:
            return self.original(base, valid, quantities, values, source_offer, day)
        choices = quantities.shape[-1]
        if choices < 4:
            raise ValueError("Action refinement requires three positive grid knots")
        position = torch.arange(2 * choices - 1, device=values.device) * 0.5
        lower = position.floor().long()
        upper = position.ceil().long()
        fraction = position - lower
        amounts = quantities[..., lower] * (1 - fraction)
        amounts += quantities[..., upper] * fraction
        refined = values[..., lower] * (1 - fraction)
        refined += values[..., upper] * fraction
        if self.degree in {2, 4}:
            center = position.round().long().clamp(2, choices - 2)
            left, right = center - 1, center + 1
            delta = position - center
            middle_value = values[..., center]
            derivative = 0.5 * (values[..., right] - values[..., left])
            curvature = values[..., right] + values[..., left] - 2 * middle_value
            quadratic = middle_value + delta * derivative
            quadratic += 0.5 * delta.square() * curvature
            # Use the fitted curve only for new half steps; original positive
            # choices remain exact, even at a numerical table irregularity.
            half_step = (position > 0) & (position != position.round())
            if self.degree == 4:
                # Native-model assets encode infeasible choices at +1e6. A
                # polynomial through that sentinel can invent a very negative
                # midpoint. Keep the linear fallback near any such anchor.
                finite_anchors = (
                    (values[..., left].abs() < 1e5)
                    & (values[..., center].abs() < 1e5)
                    & (values[..., right].abs() < 1e5)
                )
                half_step = half_step & finite_anchors
            refined = torch.where(half_step, quadratic, refined)
        if self.degree == 3:
            if self.setup is None:
                raise RuntimeError("Setup-aware refinement requires public order costs")
            refined[..., 1] += 0.5 * self.setup
        refined[..., 0] = 0
        return self.original(base, valid, amounts, refined, source_offer, day)


class RefinedRetailPolicy:
    """Insert intermediate-action choices below the retained upstream feedback."""

    def __init__(self, directory: Path) -> None:
        """Load all frozen parent assets and validate the narrow control recipe."""
        self.parent = load_parent(directory)
        settings = json.loads((directory / "v10-retail.json").read_text())
        if not isinstance(settings, dict) or set(settings) != {"degree", "scope"}:
            raise ValueError("Expected exactly degree and scope")
        self.degree = settings["degree"]
        self.scope = settings["scope"]
        if type(self.degree) is not int or self.degree not in {0, 1, 2, 3, 4}:
            raise ValueError(
                "Refinement degree must be an integer from zero through four"
            )
        if self.scope not in {"all", "fast", "slow"}:
            raise ValueError("Refinement scope must be all, fast, or slow")

    def reset(self, context: Mapping[str, object]) -> None:
        """Reset parent history and wrap each independent retail allocator once."""
        self.parent.reset(context)
        child = self.parent
        count = 0
        self.refinements: list[tuple[RefinedAllocator, Tensor]] = []
        while child is not None:
            allocator = getattr(child, "allocator", None)
            if allocator is not None:
                is_slow = child.step_days > 1
                selected = self.scope == "all" or is_slow == (self.scope == "slow")
                if selected:
                    refined = RefinedAllocator(allocator, self.degree)
                    child.allocator = refined
                    edges = child.graph.action_edge[child.primary_actions]
                    self.refinements.append((refined, edges))
                    count += 1
            child = getattr(child, "parent", None)
        if count == 0:
            raise ValueError("No retained retail allocator matched refinement scope")

    def act(self, observation: PolicyObservation) -> Tensor:
        """Return the parent's final native-projected shipment requests."""
        for refined, edges in self.refinements:
            refined.setup = observation.policy_inputs.costs.fixed_order[edges][None]
        return self.parent.act(observation)


def load_policy(directory: Path) -> RefinedRetailPolicy:
    """Reconstruct the complete independently loadable refined-action policy."""
    return RefinedRetailPolicy(directory)
