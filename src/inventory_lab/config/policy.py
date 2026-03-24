"""Baseline policy configuration.

Defines the (s, S) inventory replenishment policy parameters.
Maps to the decision variable (x) element of the MDP — specifically,
the rule mapping inventory position to reorder decisions.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, model_validator


class SSNodeParams(BaseModel):
    """Per-node (s, S) policy thresholds.

    s: reorder point — order when inventory position drops below this.
    S: order-up-to level — order enough to raise IP to S.

    Invariant: s < S (strictly).
    """

    s: float
    S: float

    @model_validator(mode="after")
    def s_must_be_less_than_S(self) -> SSNodeParams:
        if self.s >= self.S:
            raise ValueError(
                f"s must be strictly less than S, got s={self.s}, S={self.S}. "
                f"Order-up-to level S must exceed reorder point s."
            )
        return self


class SSPolicyConfig(BaseModel):
    """Full (s, S) baseline policy configuration.

    Applies per-node, per-SKU reorder decisions based on inventory position.
    When sku_broadcast='uniform', the same (s, S) thresholds apply to every
    SKU at a node independently.
    """

    name: str
    family: Literal["sS"]
    inventory_position_definition: Literal["on_hand_plus_pipeline"]
    action_space: str | None = None
    nonnegative_orders: bool | None = None
    clip_to_capacity: bool | None = None
    edge_selection: str | None = None
    sku_broadcast: Literal["uniform"] | None = None
    parameters: dict[str, SSNodeParams]
    notes: Any | None = None


__all__ = ["SSNodeParams", "SSPolicyConfig"]
