"""Cost model configuration.

Defines the objective function decomposition: holding cost, lost-sales penalty,
fixed and variable ordering cost, and shipping cost. Maps to the objective
function (C) element of the MDP.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class VariableOrderCostConfig(BaseModel):
    """Variable per-unit ordering cost."""

    model_config = ConfigDict(extra="forbid")

    default_per_unit: float

    @field_validator("default_per_unit")
    @classmethod
    def must_be_nonneg(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"default_per_unit must be non-negative, got {v}")
        return v


class ShippingCostConfig(BaseModel):
    """Per-unit shipping cost."""

    model_config = ConfigDict(extra="forbid")

    default_per_unit: float

    @field_validator("default_per_unit")
    @classmethod
    def must_be_nonneg(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"default_per_unit must be non-negative, got {v}")
        return v


class AccountingConfig(BaseModel):
    """On-device cost accounting settings."""

    model_config = ConfigDict(extra="forbid")

    preserve_cost_decomposition: bool = True
    aggregate_on_device: bool = True


class CostConfig(BaseModel):
    """Full cost model configuration.

    All cost parameters are per-node (or per-edge for shipping/variable costs).
    sku_broadcast='uniform' applies the same scalar cost to every SKU at a node.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    reward_mode: Literal["negative_total_cost"]
    track_risk_metrics: bool = False  # FUTURE: not yet consumed by CostModule
    risk_metrics: list[str] = []  # FUTURE: not yet consumed by CostModule
    sku_broadcast: Literal["uniform"] | None = None  # FUTURE: not yet consumed
    holding_cost: dict[str, float]
    lost_sales_penalty: dict[str, float]
    fixed_order_cost: dict[str, float]
    variable_order_cost: VariableOrderCostConfig
    shipping_cost: ShippingCostConfig
    accounting: AccountingConfig | None = None  # FUTURE: not yet consumed
    notes: Any | None = None

    @model_validator(mode="after")
    def validate_costs(self) -> CostConfig:
        # All holding costs must be non-negative
        for node_id, cost in self.holding_cost.items():
            if cost < 0:
                raise ValueError(
                    f"holding_cost for node '{node_id}' must be non-negative, got {cost}"
                )

        # All lost-sales penalties must be non-negative
        for node_id, cost in self.lost_sales_penalty.items():
            if cost < 0:
                raise ValueError(
                    f"lost_sales_penalty for node '{node_id}' must be non-negative, got {cost}"
                )

        # All fixed ordering costs must be non-negative
        for node_id, cost in self.fixed_order_cost.items():
            if cost < 0:
                raise ValueError(
                    f"fixed_order_cost for node '{node_id}' must be non-negative, got {cost}"
                )

        return self


class ObjectiveConfig(BaseModel):
    """Strict simulator-owned business-cost additions for a scenario."""

    model_config = ConfigDict(extra="forbid")

    reward_mode: Literal["negative_total_cost"]
    holding_cost: dict[str, float]
    lost_sales_penalty: dict[str, float]
    fixed_order_cost: dict[str, float]
    variable_order_cost: VariableOrderCostConfig
    shipping_cost: ShippingCostConfig

    @model_validator(mode="after")
    def validate_costs(self) -> ObjectiveConfig:
        groups = (
            ("holding_cost", self.holding_cost),
            ("lost_sales_penalty", self.lost_sales_penalty),
            ("fixed_order_cost", self.fixed_order_cost),
        )
        for field_name, values in groups:
            for node_id, value in values.items():
                if value < 0:
                    raise ValueError(
                        f"{field_name} for node '{node_id}' must be non-negative, got {value}"
                    )
        return self


__all__ = [
    "AccountingConfig",
    "CostConfig",
    "ObjectiveConfig",
    "ShippingCostConfig",
    "VariableOrderCostConfig",
]
