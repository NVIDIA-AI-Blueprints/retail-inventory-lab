# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experiment tracking configuration.

Defines TensorBoard tracking settings for direct callers and examples.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TensorBoardConfig(BaseModel):
    """TensorBoard backend settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    log_dir: str = "runs"


class TrackingConfig(BaseModel):
    """Unified tracking configuration for direct library callers."""

    model_config = ConfigDict(extra="forbid")

    tensorboard: TensorBoardConfig = TensorBoardConfig()


class TensorBoardTrackingConfig(BaseModel):
    """Explicit caller-owned TensorBoard destination."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["tensorboard"] = "tensorboard"
    log_dir: str = Field(min_length=1)


class TrackingProtocol(BaseModel):
    """Opt-in caller-owned tracking selection with no implicit destination."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    backends: list[TensorBoardTrackingConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def backend_kinds_are_unique(self) -> TrackingProtocol:
        kinds = [backend.kind for backend in self.backends]
        if len(kinds) != len(set(kinds)):
            raise ValueError("tracking backend kinds must be unique")
        return self


__all__ = [
    "TensorBoardConfig",
    "TensorBoardTrackingConfig",
    "TrackingConfig",
    "TrackingProtocol",
]
