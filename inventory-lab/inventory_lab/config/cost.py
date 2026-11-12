# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cost model configuration.

Defines the objective function decomposition: holding cost, lost-sales penalty,
fixed and variable ordering cost, and shipping cost. Maps to the objective
function (C) element of the MDP.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from inventory_lab.config._numeric import validate_finite_float32


def _validate_nonnegative_cost(value: float, field_name: str) -> float:
    value = validate_finite_float32(value, field_name)
    if value < 0:
        raise ValueError(f"{field_name} must be non-negative, got {value}")
    return value


class VariableOrderCostConfig(BaseModel):
    """Variable per-unit ordering cost."""

    model_config = ConfigDict(extra="forbid")

    default_per_unit: float

    @field_validator("default_per_unit")
    @classmethod
    def must_be_nonneg(cls, v: float) -> float:
        return _validate_nonnegative_cost(v, "default_per_unit")


class ShippingCostConfig(BaseModel):
    """Per-unit shipping cost."""

    model_config = ConfigDict(extra="forbid")

    default_per_unit: float

    @field_validator("default_per_unit")
    @classmethod
    def must_be_nonneg(cls, v: float) -> float:
        return _validate_nonnegative_cost(v, "default_per_unit")


class SkuCostConfig(BaseModel):
    """One node's default rate and explicit SKU overrides."""

    model_config = ConfigDict(extra="forbid")

    default: float
    per_sku: dict[int, float] = Field(default_factory=dict)

    @field_validator("default")
    @classmethod
    def default_must_be_executable(cls, value: float) -> float:
        return _validate_nonnegative_cost(value, "default")

    @field_validator("per_sku")
    @classmethod
    def overrides_must_be_executable(cls, values: dict[int, float]) -> dict[int, float]:
        for sku_id, value in values.items():
            _validate_nonnegative_cost(value, f"per_sku SKU {sku_id}")
        return values


class ObjectiveConfig(BaseModel):
    """Strict simulator-owned business-cost additions for a scenario."""

    model_config = ConfigDict(extra="forbid")

    reward_mode: Literal["negative_total_cost"]
    holding_cost: dict[str, SkuCostConfig]
    lost_sales_penalty: dict[str, SkuCostConfig]
    fixed_order_cost: dict[str, float]
    variable_order_cost: VariableOrderCostConfig
    shipping_cost: ShippingCostConfig

    @field_validator("fixed_order_cost")
    @classmethod
    def cost_maps_must_be_executable(cls, values: dict[str, float], info: ValidationInfo) -> dict[str, float]:
        field_name = info.field_name
        assert field_name is not None
        for node_id, value in values.items():
            _validate_nonnegative_cost(value, f"{field_name} for node '{node_id}'")
        return values


__all__ = [
    "ObjectiveConfig",
    "ShippingCostConfig",
    "SkuCostConfig",
    "VariableOrderCostConfig",
]
