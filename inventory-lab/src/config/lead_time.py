"""Lead-time model configuration.

Defines deterministic or stochastic pipeline delays on edges.
Maps to the exogenous information (W) element of the MDP — specifically,
the delay between when a shipment is dispatched and when it arrives.

Scenario lead-time configuration is the sole source of lead-time parameters
at simulation runtime; compiled graph CSVs do not carry lead times.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictInt, field_validator, model_validator

from inventory_lab.config._numeric import validate_finite_float32


class EdgeGroupParams(BaseModel):
    """Lead-time parameters for a lane-type group of edges.

    Normal/deterministic groups use mean (and stochastic Normal uses std).
    Categorical groups supply a complete day-to-probability mapping instead.
    """

    model_config = ConfigDict(extra="forbid")

    mean: float | None = None
    std: float | None = None
    probabilities: dict[StrictInt, float] | None = None

    @field_validator("mean")
    @classmethod
    def mean_must_be_positive(cls, v: float | None) -> float | None:
        if v is None:
            return v
        v = validate_finite_float32(v, "mean", must_remain_positive=True)
        if v <= 0:
            raise ValueError(f"mean must be positive, got {v}")
        return v

    @field_validator("std")
    @classmethod
    def std_must_be_nonnegative(cls, v: float | None) -> float | None:
        if v is not None:
            v = validate_finite_float32(v, "std")
            if v < 0:
                raise ValueError(f"std must be non-negative, got {v}")
        return v


class EdgeOverrideParams(BaseModel):
    """Per-edge lead-time override.

    Normal/deterministic mean/std fields inherit individually from the group.
    A categorical probabilities mapping replaces the complete group mapping.
    """

    model_config = ConfigDict(extra="forbid")

    mean: float | None = None
    std: float | None = None
    probabilities: dict[StrictInt, float] | None = None

    @field_validator("mean")
    @classmethod
    def mean_positive_if_set(cls, v: float | None) -> float | None:
        if v is not None:
            v = validate_finite_float32(v, "mean", must_remain_positive=True)
            if v <= 0:
                raise ValueError(f"mean must be positive, got {v}")
        return v

    @field_validator("std")
    @classmethod
    def std_nonneg_if_set(cls, v: float | None) -> float | None:
        if v is not None:
            v = validate_finite_float32(v, "std")
            if v < 0:
                raise ValueError(f"std must be non-negative, got {v}")
        return v


class ActualLeadTimeConfig(BaseModel):
    """Strict simulator-owned actual lead-time process for a scenario bundle."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["fixed", "stochastic"]
    family: Literal["deterministic", "normal", "categorical"]
    bucket_semantics: Literal["discrete_arrival_buckets"]
    integer_projection: Literal["floor", "round", "ceil"]
    clamp_min: int | None = None
    clamp_max: int | None = None
    sampling_scope: Literal["edge_sku_day", "edge_day"] = "edge_sku_day"
    edge_groups: dict[str, EdgeGroupParams]
    edge_overrides: dict[str, EdgeOverrideParams] = {}

    @field_validator("edge_groups")
    @classmethod
    def edge_group_keys_must_be_canonical(
        cls, value: dict[str, EdgeGroupParams]
    ) -> dict[str, EdgeGroupParams]:
        for group_name in value:
            canonical_name = group_name.strip().upper()
            if group_name != canonical_name:
                raise ValueError(
                    "edge_groups keys must use canonical lane_type spelling; "
                    f"expected '{canonical_name}', got '{group_name}'"
                )
        return value

    @model_validator(mode="after")
    def validate_lead_time(self) -> ActualLeadTimeConfig:
        if not self.edge_groups:
            raise ValueError("edge_groups cannot be empty")
        if self.clamp_min is not None and self.clamp_min < 1:
            raise ValueError("clamp_min must be >= 1")
        effective_min = self.clamp_min if self.clamp_min is not None else 1
        if self.clamp_max is not None and self.clamp_max < effective_min:
            raise ValueError("clamp_max must be greater than or equal to clamp_min")
        if self.mode == "fixed" and self.family != "deterministic":
            raise ValueError("mode='fixed' requires family='deterministic'")
        if self.mode == "stochastic":
            if self.family not in ("normal", "categorical"):
                raise ValueError("mode='stochastic' requires family='normal' or 'categorical'")
            if self.clamp_max is None:
                raise ValueError("mode='stochastic' requires an explicit clamp_max")
            for group_name, group in self.edge_groups.items():
                if self.family == "normal" and group.std is None:
                    raise ValueError(
                        f"Edge group '{group_name}': std is required when mode=stochastic"
                    )
        all_params: list[EdgeGroupParams | EdgeOverrideParams] = [
            *self.edge_groups.values(), *self.edge_overrides.values(),
        ]
        if self.family == "categorical":
            if self.sampling_scope != "edge_day" or self.integer_projection != "round":
                raise ValueError("categorical requires edge_day scope and round projection")
            assert self.clamp_max is not None
            for params in all_params:
                if params.mean is not None or params.std is not None:
                    raise ValueError("categorical supplies probabilities instead of mean/std")
                probabilities = params.probabilities
                if not probabilities:
                    raise ValueError("categorical requires nonempty probabilities")
                for day, probability in probabilities.items():
                    if not effective_min <= day <= self.clamp_max or day >= 2**63:
                        raise ValueError("categorical days must be positive int64 within declared bounds")
                    if not math.isfinite(probability) or probability < 0:
                        raise ValueError("probabilities must be finite and nonnegative")
                    if probability > 1.0 + 1e-6:
                        raise ValueError("probabilities must sum to one within 1e-6")
                if not math.isclose(math.fsum(probabilities.values()), 1.0, rel_tol=0, abs_tol=1e-6):
                    raise ValueError("probabilities must sum to one within 1e-6")
        else:
            for params in all_params:
                if params.probabilities is not None:
                    raise ValueError("probabilities require family='categorical'")
            for group in self.edge_groups.values():
                if group.mean is None:
                    raise ValueError("mean is required for normal/deterministic groups")
        return self


__all__ = [
    "ActualLeadTimeConfig",
    "EdgeGroupParams",
    "EdgeOverrideParams",
]
