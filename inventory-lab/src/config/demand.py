"""Demand model configuration.

Defines the exogenous information process for customer demand at retailer nodes.
Maps to the exogenous information (W) element of the MDP.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class DemandSkuParams(BaseModel):
    """Per-SKU demand distribution parameters."""

    model_config = ConfigDict(extra="forbid")

    mean: float
    std: float

    @field_validator("mean")
    @classmethod
    def mean_must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"mean must be positive, got {v}")
        return v

    @field_validator("std")
    @classmethod
    def std_must_be_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"std must be non-negative, got {v}")
        return v


class TargetNodeDemandParams(BaseModel):
    """Per-node demand parameters with optional per-SKU overrides."""

    model_config = ConfigDict(extra="forbid")

    mean: float | None = None
    std: float | None = None
    per_sku: dict[int, DemandSkuParams] | None = None

    @field_validator("mean")
    @classmethod
    def mean_must_be_positive(cls, v: float | None) -> float | None:
        if v is not None and v <= 0:
            raise ValueError(f"mean must be positive, got {v}")
        return v

    @field_validator("std")
    @classmethod
    def std_must_be_nonnegative(cls, v: float | None) -> float | None:
        if v is not None and v < 0:
            raise ValueError(f"std must be non-negative, got {v}")
        return v

    @model_validator(mode="after")
    def validate_shape(self) -> TargetNodeDemandParams:
        has_scalar = self.mean is not None or self.std is not None
        has_per_sku = self.per_sku is not None

        if has_scalar and (self.mean is None or self.std is None):
            raise ValueError("Both scalar mean and std must be provided together.")
        if has_scalar and has_per_sku:
            raise ValueError("Specify either scalar mean/std or per_sku, not both.")
        if not has_scalar and not has_per_sku:
            raise ValueError("Provide scalar mean/std or per_sku demand parameters.")
        if self.per_sku is not None and len(self.per_sku) == 0:
            raise ValueError("per_sku demand parameters cannot be empty.")
        return self


class DemandSamplingConfig(BaseModel):
    """Device-side sampling settings for demand generation."""

    model_config = ConfigDict(extra="forbid")

    dtype: str = "float32"
    device_source: str = "simulator_device"
    deterministic_replay_supported: bool = True


class DemandConfig(BaseModel):
    """Full demand model configuration.

    Specifies distribution family, per-node or per-SKU parameters, projection
    rules, and device-side sampling settings.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    family: Literal["normal"]
    on_device_sampling: bool
    nonnegative_projection: Literal["clamp_zero"]
    integer_projection: Literal["floor", "round", "ceil"]
    # Note: per_env_stream accepted but not yet implemented; treated as global.
    seed_strategy: Literal["per_env_stream", "global"]
    target_nodes: dict[str, TargetNodeDemandParams]
    sku_broadcast: Literal["uniform", "per_sku"] | None = None  # FUTURE: not yet consumed
    sampling: DemandSamplingConfig | None = None  # FUTURE: not yet consumed
    notes: Any | None = None


class ActualDemandConfig(BaseModel):
    """Strict simulator-owned actual-demand process for a scenario bundle."""

    model_config = ConfigDict(extra="forbid")

    family: Literal["normal"]
    nonnegative_projection: Literal["clamp_zero"]
    integer_projection: Literal["floor", "round", "ceil"]
    target_nodes: dict[str, TargetNodeDemandParams]

    @field_validator("target_nodes")
    @classmethod
    def target_nodes_must_not_be_empty(
        cls, value: dict[str, TargetNodeDemandParams]
    ) -> dict[str, TargetNodeDemandParams]:
        if not value:
            raise ValueError("target_nodes cannot be empty")
        return value


__all__ = [
    "ActualDemandConfig",
    "DemandConfig",
    "DemandSamplingConfig",
    "DemandSkuParams",
    "TargetNodeDemandParams",
]
