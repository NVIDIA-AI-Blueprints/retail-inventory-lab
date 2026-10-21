# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Demand model configuration.

Defines the exogenous information process for customer demand at retailer nodes.
Maps to the exogenous information (W) element of the MDP.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from inventory_lab.config._numeric import validate_finite_float32


class DemandSkuParams(BaseModel):
    """Per-SKU demand distribution parameters."""

    model_config = ConfigDict(extra="forbid")

    mean: float
    std: float

    @field_validator("mean")
    @classmethod
    def mean_must_be_positive(cls, v: float) -> float:
        v = validate_finite_float32(v, "mean", must_remain_positive=True)
        if v <= 0:
            raise ValueError(f"mean must be positive, got {v}")
        return v

    @field_validator("std")
    @classmethod
    def std_must_be_nonnegative(cls, v: float) -> float:
        v = validate_finite_float32(v, "std")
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
        if v is not None:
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


class ActualDemandConfig(BaseModel):
    """Strict simulator-owned actual-demand process for a scenario bundle."""

    model_config = ConfigDict(extra="forbid")

    family: Literal["normal", "negative_binomial"]
    nonnegative_projection: Literal["clamp_zero"]
    integer_projection: Literal["floor", "round", "ceil"]
    target_nodes: dict[str, TargetNodeDemandParams]

    @model_validator(mode="after")
    def validate_family(self) -> ActualDemandConfig:
        if self.family == "negative_binomial":
            if self.integer_projection != "round":
                raise ValueError("negative_binomial requires integer_projection='round'")
            for node in self.target_nodes.values():
                parameters = node.per_sku.values() if node.per_sku is not None else [node]
                for params in parameters:
                    assert params.mean is not None and params.std is not None
                    if params.std**2 <= params.mean:
                        raise ValueError("negative_binomial requires std**2 > mean > 0")
        return self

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
    "DemandSkuParams",
    "TargetNodeDemandParams",
]
