# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration for the maintained heuristic policy."""

from __future__ import annotations

import json
import math
import re
from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PositiveFloat,
    field_validator,
    model_validator,
)

from ._numeric import validate_finite_float32
from .training import PolicyArchConfig

_SAFE_ASSET_NAME = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")


def _safe_relative_path(value: str, *, field_name: str) -> str:
    if not value or "\\" in value:
        raise ValueError(f"{field_name} must be a non-empty POSIX-relative path")
    path = PurePosixPath(value)
    if (
        path == PurePosixPath(".")
        or path.is_absolute()
        or ".." in path.parts
        or path.as_posix() != value
    ):
        raise ValueError(f"{field_name} must be a safe POSIX-relative path")
    return value


class BaselineSSPolicyConfig(BaseModel):
    """Select the graph-only baseline SS policy."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["baseline_ss_policy"]


class LocalPythonPolicyConfig(BaseModel):
    """Construction inputs for one trusted local Python policy source file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["local_python_policy"] = "local_python_policy"
    source_path: str
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    asset_paths: dict[str, str] = Field(default_factory=dict)

    @field_validator("source_path")
    @classmethod
    def source_path_is_safe_python(cls, value: str) -> str:
        value = _safe_relative_path(value, field_name="source_path")
        if PurePosixPath(value).suffix != ".py":
            raise ValueError("source_path must name a .py source file")
        return value

    @field_validator("asset_paths")
    @classmethod
    def asset_paths_are_safe_and_unique(
        cls, value: dict[str, str]
    ) -> dict[str, str]:
        validated: dict[str, str] = {}
        for name, path in value.items():
            if not _SAFE_ASSET_NAME.fullmatch(name):
                raise ValueError(
                    "asset names must be safe identifiers containing only "
                    "letters, digits, '.', '_', and '-'"
                )
            validated[name] = _safe_relative_path(
                path, field_name=f"asset_paths.{name}"
            )
        if len(set(validated.values())) != len(validated):
            raise ValueError("asset paths must be unique")
        return validated

    @field_validator("parameters")
    @classmethod
    def parameters_are_finite_canonical_json(
        cls, value: dict[str, JsonValue]
    ) -> dict[str, JsonValue]:
        try:
            json.dumps(
                value,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("parameters must contain finite canonical JSON values") from exc
        return value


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
        return validate_finite_float32(value, "scale", must_remain_positive=True)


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
    "BaselineSSPolicyConfig",
    "FreshMLPPolicyConfig",
    "LocalPythonPolicyConfig",
    "ObservationConstructionConfig",
    "SerializedMLPPolicyConfig",
]
