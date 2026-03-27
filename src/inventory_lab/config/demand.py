"""Demand model configuration.

Defines the exogenous information process for customer demand at retailer nodes.
Maps to the exogenous information (W) element of the MDP.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, field_validator


class TargetNodeDemandParams(BaseModel):
    """Per-node demand distribution parameters."""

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


class DemandSamplingConfig(BaseModel):
    """Device-side sampling settings for demand generation."""

    dtype: str = "float32"
    device_source: str = "simulator_device"
    deterministic_replay_supported: bool = True


class DemandConfig(BaseModel):
    """Full demand model configuration.

    Specifies the distribution family, per-node parameters, projection rules,
    and device-side sampling settings.
    """

    name: str
    family: Literal["normal"]
    on_device_sampling: bool
    nonnegative_projection: Literal["clamp_zero"]
    integer_projection: Literal["floor", "round", "ceil"]
    # Note: per_env_stream accepted but not yet implemented; treated as global.
    seed_strategy: Literal["per_env_stream", "global"]
    target_nodes: dict[str, TargetNodeDemandParams]
    sku_broadcast: Literal["uniform"] | None = None
    sampling: DemandSamplingConfig | None = None
    notes: Any | None = None


__all__ = ["DemandConfig", "DemandSamplingConfig", "TargetNodeDemandParams"]
