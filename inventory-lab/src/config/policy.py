"""Strict configuration for the maintained heuristic policy."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    field_validator,
    model_validator,
)

from .training import PolicyArchConfig


class DynamicSSPolicyConfig(BaseModel):
    """Select the graph-only dynamic ``(s, S)`` policy."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["dynamic_ss_policy"]


class ObservationConstructionConfig(BaseModel):
    """Neural-policy-owned observation layout and fixed scaling."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    inventory_scale: PositiveFloat = 1.0
    pipeline_scale: PositiveFloat = 1.0
    lost_sales_scale: PositiveFloat = 1.0
    time_scale_steps: Annotated[int, Field(strict=True, gt=0)]
    mask_infinite_supplier_inventory: bool = True
    normalize: bool = False
    clip: PositiveFloat | None = None

    @model_validator(mode="after")
    def effective_floats_are_finite(self) -> ObservationConstructionConfig:
        for name in (
            "inventory_scale",
            "pipeline_scale",
            "lost_sales_scale",
            "clip",
        ):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        return self


class ActionConfig(BaseModel):
    """Validated action decoding settings for a neural policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["clamp", "softplus", "relu"] = "softplus"
    scale: float = 30.0
    round_to_int: bool = True

    @field_validator("scale")
    @classmethod
    def scale_must_be_positive(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"scale must be finite and positive, got {value}")
        return value


class FreshMLPPolicyConfig(BaseModel):
    """Construction contract for a freshly trained MLP policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["fresh_mlp"] = "fresh_mlp"
    architecture: PolicyArchConfig
    observation: ObservationConstructionConfig
    action_decoder: ActionConfig
    log_std_min: float | None = None
    log_std_max: float | None = None

    @model_validator(mode="after")
    def validate_log_std_bounds(self) -> FreshMLPPolicyConfig:
        for name, value in (
            ("log_std_min", self.log_std_min),
            ("log_std_max", self.log_std_max),
        ):
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.log_std_min is not None and self.log_std_max is not None and self.log_std_min > self.log_std_max:
            raise ValueError("log_std_min must be <= log_std_max")
        return self


class SerializedMLPPolicyConfig(BaseModel):
    """Selection contract whose neural details come only from its bundle."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["serialized_mlp"] = "serialized_mlp"
    bundle_path: str = Field(min_length=1)


__all__ = [
    "ActionConfig",
    "DynamicSSPolicyConfig",
    "FreshMLPPolicyConfig",
    "ObservationConstructionConfig",
    "SerializedMLPPolicyConfig",
]
