# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable graph architecture and distribution settings stored in each bundle."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt


class GraphModelConfig(BaseModel):
    """Validate portable graph architecture, normalization and action parameters."""

    model_config = ConfigDict(extra="forbid")
    hidden_sizes: tuple[PositiveInt, ...] = Field(min_length=1)
    backend: Literal["pyg", "reference"]
    message_aggregation: Literal["mean", "edge_gated_mean"] = "mean"
    actor_normalization: Literal["position", "feature_type", "semantic_v2"] = "position"
    quantity_std: float = Field(gt=0, allow_inf_nan=False)
    exploration_floor: float = Field(ge=0, lt=0.5, allow_inf_nan=False)
    bound_multiplier: float = Field(gt=1, allow_inf_nan=False)
    quantity_scale: float = Field(gt=0, allow_inf_nan=False)
