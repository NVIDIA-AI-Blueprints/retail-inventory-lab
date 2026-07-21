"""Configuration for deterministic lead-time forecast providers."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

LeadTimeEchelon = Literal["supplier_warehouse", "warehouse_dc", "dc_retailer"]

ECHELON_KEYS = frozenset({"supplier_warehouse", "warehouse_dc", "dc_retailer"})


class StaticMeanLeadTimeForecastConfig(BaseModel):
    """Per-echelon fractional biases for the static-mean forecaster."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["static_mean"]
    bias_fractions: dict[LeadTimeEchelon, float]

    @field_validator("bias_fractions", mode="before")
    @classmethod
    def validate_bias_fractions(cls, value: Any) -> dict[str, float]:
        """Require exactly three finite, non-Boolean numeric fractions."""
        if not isinstance(value, dict):
            raise ValueError("bias_fractions must be a mapping")

        keys = set(value)
        if keys != ECHELON_KEYS:
            missing = sorted(str(key) for key in ECHELON_KEYS - keys)
            extra = sorted(str(key) for key in keys - ECHELON_KEYS)
            raise ValueError(
                "bias_fractions must contain exactly supplier_warehouse, "
                "warehouse_dc, and dc_retailer; "
                f"missing={missing}, extra={extra}"
            )

        validated: dict[str, float] = {}
        for key, raw_fraction in value.items():
            if isinstance(raw_fraction, bool) or not isinstance(raw_fraction, (int, float)):
                raise ValueError(f"bias fraction for {key} must be a number, got {raw_fraction!r}")
            fraction = float(raw_fraction)
            if not math.isfinite(fraction) or fraction <= -1.0:
                raise ValueError(
                    f"bias fraction for {key} must be finite and greater than -1.0, "
                    f"got {raw_fraction!r}"
                )
            validated[key] = fraction
        return validated


__all__ = [
    "ECHELON_KEYS",
    "LeadTimeEchelon",
    "StaticMeanLeadTimeForecastConfig",
]
