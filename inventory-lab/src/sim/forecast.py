"""Policy-visible forecast value objects."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class ForecastMoments:
    """Configured-scale Normal moments exposed to a policy."""

    mu: Tensor
    sigma: Tensor


__all__ = ["ForecastMoments"]
