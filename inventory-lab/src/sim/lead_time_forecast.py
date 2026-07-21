"""Deterministic lead-time forecast providers."""

from __future__ import annotations

import torch
from torch import Tensor

from inventory_lab.config.lead_time_forecast import (
    LeadTimeEchelon,
    StaticMeanLeadTimeForecastConfig,
)
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.state import SimState

_ECHELON_ORDER: tuple[LeadTimeEchelon, ...] = (
    "supplier_warehouse",
    "warehouse_dc",
    "dc_retailer",
)


class StaticMeanLeadTimeForecaster:
    """Forecast biased configured means, projected onto lead-time support."""

    def __init__(
        self,
        config: StaticMeanLeadTimeForecastConfig,
        lead_time_module: LeadTimeModule,
    ) -> None:
        mean_e = lead_time_module.mu_e
        echelon_indices_e = lead_time_module.echelon_indices_e
        if mean_e.ndim != 1 or echelon_indices_e.shape != mean_e.shape:
            raise ValueError("lead-time edge means and echelon indices must have matching shapes")
        if bool(((echelon_indices_e < 0) | (echelon_indices_e >= len(_ECHELON_ORDER))).any()):
            raise ValueError("every forecast edge must resolve to one semantic echelon")

        fractions = torch.tensor(
            [config.bias_fractions[echelon] for echelon in _ECHELON_ORDER],
            dtype=torch.float64,
            device=mean_e.device,
        )
        edge_fractions = fractions[echelon_indices_e]
        projected = torch.round(mean_e.to(dtype=torch.float64) * (1.0 + edge_fractions))
        self._forecast_e = projected.clamp(
            min=lead_time_module.clamp_min,
            max=lead_time_module.clamp_max,
        ).to(dtype=torch.float32)

    def forecast(self, state: SimState) -> Tensor:
        """Return one deterministic edge forecast for every batch row."""
        batch_size = state.inventory.shape[0]
        return self._forecast_e.unsqueeze(0).expand(batch_size, -1).clone()


__all__ = ["StaticMeanLeadTimeForecaster"]
