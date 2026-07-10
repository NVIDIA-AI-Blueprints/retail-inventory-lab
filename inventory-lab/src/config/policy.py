"""Baseline policy configuration.

Defines the (s, S) inventory replenishment policy parameters.
Maps to the decision variable (x) element of the MDP — specifically,
the rule mapping inventory position to reorder decisions.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator


class SSSkuParams(BaseModel):
    """Per-SKU (s, S) thresholds."""

    model_config = ConfigDict(extra="forbid")

    s: float
    S: float

    @model_validator(mode="after")
    def s_must_be_less_than_S(self) -> SSSkuParams:
        if self.s >= self.S:
            raise ValueError(
                f"s must be strictly less than S, got s={self.s}, S={self.S}. "
                f"Order-up-to level S must exceed reorder point s."
            )
        return self


class SSNodeParams(BaseModel):
    """Per-node policy thresholds with optional per-SKU overrides.

    Either:
    - scalar ``s`` and ``S`` (legacy uniform behavior), or
    - ``per_sku`` mapping keyed by SKU id.
    """

    model_config = ConfigDict(extra="forbid")

    s: float | None = None
    S: float | None = None
    per_sku: dict[int, SSSkuParams] | None = None

    @model_validator(mode="after")
    def validate_threshold_shape(self) -> SSNodeParams:
        has_scalar = self.s is not None or self.S is not None
        has_per_sku = self.per_sku is not None

        if has_scalar and (self.s is None or self.S is None):
            raise ValueError("Both scalar s and S must be provided together.")
        if has_scalar and has_per_sku:
            raise ValueError("Specify either scalar s/S or per_sku, not both.")
        if not has_scalar and not has_per_sku:
            raise ValueError("Provide scalar s/S or per_sku thresholds.")

        if has_scalar and self.s is not None and self.S is not None and self.s >= self.S:
            raise ValueError(
                f"s must be strictly less than S, got s={self.s}, S={self.S}. "
                f"Order-up-to level S must exceed reorder point s."
            )
        if self.per_sku is not None and len(self.per_sku) == 0:
            raise ValueError("per_sku thresholds cannot be empty.")
        return self


class SSPolicyConfig(BaseModel):
    """Full (s, S) baseline policy configuration.

    Applies per-node, per-SKU reorder decisions based on inventory position.
    Scalar node-level thresholds are allowed and can be broadcast with
    ``sku_broadcast='uniform'``. SKU-specific thresholds are provided via
    ``per_sku`` entries with ``sku_broadcast='per_sku'``.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    family: Literal["sS"]
    inventory_position_definition: Literal["on_hand_plus_pipeline"]
    action_space: str | None = None  # FUTURE: not yet consumed by SSPolicy
    nonnegative_orders: bool | None = None  # FUTURE: not yet consumed by SSPolicy
    clip_to_capacity: bool | None = None  # FUTURE: not yet consumed by SSPolicy
    edge_selection: str | None = None  # FUTURE: not yet consumed by SSPolicy
    sku_broadcast: Literal["uniform", "per_sku"] | None = None  # FUTURE: not yet consumed
    parameters: dict[str, SSNodeParams]
    notes: Any | None = None


__all__ = ["SSNodeParams", "SSPolicyConfig", "SSSkuParams"]
