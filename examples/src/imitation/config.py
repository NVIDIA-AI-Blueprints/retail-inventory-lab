# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validated imitation-only settings absent from Inventory Lab's native schemas."""

from pathlib import Path
from typing import Literal

import yaml
from inventory_lab.config import DEFAULT_SCENARIO_ID, RuntimeConfig
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator


class ModelSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    family: Literal["per_sku_gated_mlp", "per_sku_gated_gnn"] = "per_sku_gated_mlp"
    backend: Literal["pyg", "reference"] | None = None
    message_aggregation: Literal["mean", "edge_gated_mean"] = "mean"
    message_gate_priority_strength: float = Field(
        default=0.0, ge=0, allow_inf_nan=False
    )
    actor_normalization: Literal["position", "feature_type", "semantic_v2"] = "position"
    hidden_sizes: tuple[PositiveInt, ...] = (128, 128)
    quantity_std: float = Field(default=0.1, gt=0, allow_inf_nan=False)
    bound_multiplier: float = Field(default=4.0, gt=1, allow_inf_nan=False)
    unsupported_gate_floor: float = Field(
        default=0.005, ge=0, lt=0.5, allow_inf_nan=False
    )

    @model_validator(mode="after")
    def backend_matches_family(self) -> "ModelSettings":
        if self.family == "per_sku_gated_mlp" and self.backend is not None:
            raise ValueError("MLP models do not have a graph backend")
        if self.family == "per_sku_gated_mlp" and self.message_aggregation != "mean":
            raise ValueError("MLP models do not have graph message aggregation")
        if (
            self.family == "per_sku_gated_mlp"
            and self.actor_normalization != "position"
        ):
            raise ValueError("MLP models retain position normalization")
        if self.family == "per_sku_gated_gnn" and self.backend is None:
            raise ValueError("GNN models require an explicit backend")
        if self.message_gate_priority_strength and not (
            self.family == "per_sku_gated_gnn"
            and self.message_aggregation == "edge_gated_mean"
            and self.actor_normalization == "semantic_v2"
        ):
            raise ValueError(
                "Priority message initialization requires a semantic_v2 edge-gated GNN"
            )
        return self


class ImitationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    train_episodes: PositiveInt = 8
    validation_episodes: PositiveInt = 2
    epochs: PositiveInt = 20
    minibatch_size: PositiveInt = 8000
    lr: float = Field(default=3e-4, gt=0, allow_inf_nan=False)
    weight_decay: float = Field(default=1e-4, ge=0, allow_inf_nan=False)
    validate_every: PositiveInt = 5
    max_grad_norm: float = Field(default=1.0, gt=0, allow_inf_nan=False)


class ImitationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario: str = DEFAULT_SCENARIO_ID
    seed: int = 42
    horizon: PositiveInt
    runtime: RuntimeConfig
    model: ModelSettings = ModelSettings()
    imitation: ImitationSettings = ImitationSettings()

    @classmethod
    def read(cls, path: Path) -> "ImitationConfig":
        return cls.model_validate(yaml.safe_load(path.read_text()))
