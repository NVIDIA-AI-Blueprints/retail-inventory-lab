"""Lead-time model configuration.

Defines deterministic or stochastic pipeline delays on edges.
Maps to the exogenous information (W) element of the MDP — specifically,
the delay between when a shipment is dispatched and when it arrives.

The lead-time YAML is the authoritative source for all lead-time parameters
at simulation runtime. Compiled graph CSVs carry lead_time_days as reference
metadata only.
"""

from __future__ import annotations

import math
import struct
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


def _validate_finite_float32(value: float, field_name: str) -> float:
    """Validate simulator representability without changing config precision."""
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite float32 value, got {value}")
    try:
        narrowed = float(struct.unpack("f", struct.pack("f", value))[0])
    except OverflowError as exc:
        raise ValueError(
            f"{field_name} must be a finite float32 value, got {value}"
        ) from exc
    if not math.isfinite(narrowed) or (value != 0.0 and narrowed == 0.0):
        raise ValueError(f"{field_name} must be a finite float32 value, got {value}")
    return value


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
        v = _validate_finite_float32(v, "mean")
        if v <= 0:
            raise ValueError(f"mean must be positive, got {v}")
        return v

    @field_validator("std")
    @classmethod
    def std_must_be_nonnegative(cls, v: float | None) -> float | None:
        if v is not None:
            v = _validate_finite_float32(v, "std")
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
            v = _validate_finite_float32(v, "mean")
            if v <= 0:
                raise ValueError(f"mean must be positive, got {v}")
        return v

    @field_validator("std")
    @classmethod
    def std_nonneg_if_set(cls, v: float | None) -> float | None:
        if v is not None:
            v = _validate_finite_float32(v, "std")
            if v < 0:
                raise ValueError(f"std must be non-negative, got {v}")
        return v


class LeadTimeSamplingConfig(BaseModel):
    """Device-side sampling settings for stochastic lead times."""

    model_config = ConfigDict(extra="forbid")

    dtype: str = "float32"
    device_source: str = "simulator_device"
    deterministic_replay_supported: bool = True


class LeadTimeConfig(BaseModel):
    """Full lead-time model configuration.

    Supports fixed (deterministic) and stochastic (normal) modes.
    Edge groups are keyed by lane_type from compiled_edges.csv.
    Edge overrides apply per-edge values on top of group defaults.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    mode: Literal["fixed", "stochastic"]
    family: Literal["deterministic", "normal"]
    bucket_semantics: Literal["discrete_arrival_buckets"]
    integer_projection: Literal["floor", "round", "ceil"]
    clamp_min: int | None = None
    clamp_max: int | None = None
    sampling_scope: Literal["edge_sku_day", "edge_day"] = "edge_sku_day"
    on_device_sampling: bool | None = None
    # Note: per_env_stream accepted but not yet implemented; treated as global.
    seed_strategy: Literal["per_env_stream", "global"] | None = None
    edge_groups: dict[str, EdgeGroupParams]
    edge_overrides: dict[str, EdgeOverrideParams] = {}
    sku_broadcast: Literal["uniform"] | None = None  # FUTURE: not yet consumed
    sampling: LeadTimeSamplingConfig | None = None  # FUTURE: not yet consumed
    notes: Any | None = None

    @model_validator(mode="after")
    def validate_lead_time(self) -> LeadTimeConfig:
        # clamp_min >= 1 (pipeline bucket semantics require at least 1 period)
        if self.clamp_min is not None and self.clamp_min < 1:
            raise ValueError(
                f"clamp_min must be >= 1 (pipeline bucket semantics require at least "
                f"1 period lead time), got {self.clamp_min}"
            )

        effective_clamp_min = self.clamp_min if self.clamp_min is not None else 1
        if self.clamp_max is not None and self.clamp_max < effective_clamp_min:
            raise ValueError(
                "clamp_max must be greater than or equal to clamp_min "
                f"({effective_clamp_min}), got {self.clamp_max}"
            )

        if self.mode == "stochastic":
            # std is required in every edge_group for stochastic mode
            for group_name, group in self.edge_groups.items():
                if group.std is None:
                    raise ValueError(
                        f"Edge group '{group_name}': std is required when mode=stochastic"
                    )

            # on_device_sampling and seed_strategy must be set for stochastic mode
            if self.on_device_sampling is None:
                raise ValueError("on_device_sampling must be specified when mode=stochastic")
            if self.seed_strategy is None:
                raise ValueError("seed_strategy must be specified when mode=stochastic")

        # integer_projection must be consistent with mode
        # (floor is typical for fixed, round for stochastic — no hard constraint here)

        return self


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
    "LeadTimeConfig",
    "LeadTimeSamplingConfig",
]
