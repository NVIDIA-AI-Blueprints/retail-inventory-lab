"""Policy-visible forecast value objects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from torch import Tensor

if TYPE_CHECKING:
    from inventory_lab.sim.state import SimState


@dataclass(frozen=True)
class ForecastMoments:
    """Configured-scale Normal moments exposed to a policy."""

    mu: Tensor
    sigma: Tensor


class LeadTimeForecaster(Protocol):
    """Legacy point-forecast provider retained until policy replacement."""

    def forecast(self, state: SimState) -> Tensor: ...


__all__ = ["ForecastMoments", "LeadTimeForecaster"]
