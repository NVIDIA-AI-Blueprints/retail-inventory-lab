"""Lead-time model configuration.

Defines deterministic or stochastic pipeline delays on edges.
Maps to the exogenous information (W) element of the MDP — specifically,
the delay between when a shipment is dispatched and when it arrives.

The lead-time YAML is the authoritative source for all lead-time parameters
at simulation runtime. Compiled graph CSVs carry lead_time_days as reference
metadata only.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from inventory_lab.config._numeric import validate_finite_float32


class EdgeGroupParams(BaseModel):
    """Lead-time parameters for a lane-type group of edges.

    mean is required. std is required when mode=stochastic.
    """

    model_config = ConfigDict(extra="forbid")

    mean: float
    std: float | None = None

    @field_validator("mean")
    @classmethod
    def mean_must_be_positive(cls, v: float) -> float:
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

    Both fields are optional — only the fields provided are overridden;
    the rest inherit from the edge's group.
    """

    model_config = ConfigDict(extra="forbid")

    mean: float | None = None
    std: float | None = None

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
    family: Literal["deterministic", "normal"]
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
            if self.family != "normal":
                raise ValueError("mode='stochastic' requires family='normal'")
            if self.clamp_max is None:
                raise ValueError("mode='stochastic' requires an explicit clamp_max")
            for group_name, group in self.edge_groups.items():
                if group.std is None:
                    raise ValueError(
                        f"Edge group '{group_name}': std is required when mode=stochastic"
                    )
        return self


__all__ = [
    "ActualLeadTimeConfig",
    "EdgeGroupParams",
    "EdgeOverrideParams",
]
