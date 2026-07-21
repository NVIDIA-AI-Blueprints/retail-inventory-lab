"""Public protocol for policy-visible lead-time forecast providers."""

from __future__ import annotations

from typing import Protocol

from torch import Tensor

from inventory_lab.sim.state import SimState


class LeadTimeForecaster(Protocol):
    """Produce the current edge-level forecast from simulator state."""

    def forecast(self, state: SimState) -> Tensor: ...


__all__ = ["LeadTimeForecaster"]
