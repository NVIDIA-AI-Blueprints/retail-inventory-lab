# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cost model configuration.

Defines the objective function decomposition: holding cost, lost-sales penalty,
fixed and variable ordering cost, and shipping cost. Maps to the objective
function (C) element of the MDP.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationInfo, field_validator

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


class ObjectiveConfig(BaseModel):
    """Strict simulator-owned business-cost additions for a scenario."""

    model_config = ConfigDict(extra="forbid")

    reward_mode: Literal["negative_total_cost"]
    holding_cost: dict[str, float]
    lost_sales_penalty: dict[str, float]
    fixed_order_cost: dict[str, float]
    variable_order_cost: VariableOrderCostConfig
    shipping_cost: ShippingCostConfig

    @field_validator("holding_cost", "lost_sales_penalty", "fixed_order_cost")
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
    "VariableOrderCostConfig",
]
