# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scenario-owned initial-state and supplier configuration."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictBool, field_validator, model_validator

from inventory_lab.config._numeric import validate_finite_float32


class SupplierModelConfig(BaseModel):
    """Supplier production model settings."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["uncapacitated", "capacitated"]
    infinite_stock: StrictBool
    capacity_per_period: float | None = None

    @model_validator(mode="after")
    def validate_capacity(self) -> SupplierModelConfig:
        if self.infinite_stock is not True:
            raise ValueError("infinite_stock must be the strict Boolean value true")
        if self.mode == "uncapacitated":
            if self.capacity_per_period is not None:
                raise ValueError(
                    "capacity_per_period must be null when mode='uncapacitated'"
                )
            return self

        if self.mode == "capacitated":
            if self.capacity_per_period is None:
                raise ValueError("capacity_per_period is required when mode='capacitated'")
            validate_finite_float32(
                self.capacity_per_period,
                "capacity_per_period",
                must_remain_positive=True,
            )
            if self.capacity_per_period <= 0:
                raise ValueError(
                    "capacity_per_period must be positive, "
                    f"got {self.capacity_per_period}"
                )
        return self


class InitialStateConfig(BaseModel):
    """Strict initial on-hand inventory owned by a scenario bundle."""

    model_config = ConfigDict(extra="forbid")

    inventory: dict[str, float | dict[int, float]]

    @field_validator("inventory")
    @classmethod
    def inventory_values_must_be_finite_and_nonnegative(
        cls, value: dict[str, float | dict[int, float]]
    ) -> dict[str, float | dict[int, float]]:
        for node_name, node_value in value.items():
            quantities = node_value.values() if isinstance(node_value, dict) else (node_value,)
            for quantity in quantities:
                validate_finite_float32(
                    quantity, f"initial inventory for node '{node_name}'"
                )
                if quantity < 0:
                    raise ValueError(
                        f"initial inventory for node '{node_name}' must be finite "
                        f"and non-negative, got {quantity}"
                    )
        return value


__all__ = [
    "InitialStateConfig",
    "SupplierModelConfig",
]
