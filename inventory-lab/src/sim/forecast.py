"""Policy-visible forecast value objects."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class ForecastMoments:
    """Policy-visible moments: Normal parameters or actual new-family moments."""

    mu: Tensor
    sigma: Tensor


__all__ = ["ForecastMoments"]
