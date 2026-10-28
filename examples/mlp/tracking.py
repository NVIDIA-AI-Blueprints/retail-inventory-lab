# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Caller-owned TensorBoard configuration for the MLP training example."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from torchrl.record.loggers import Logger, TensorboardLogger


class TensorBoardTrackingConfig(BaseModel):
    """TensorBoard destination selected by the training caller."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["tensorboard"] = "tensorboard"
    log_dir: str = Field(min_length=1)


class TrackingProtocol(BaseModel):
    """Explicit tracking destinations for the MLP training example."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    backends: list[TensorBoardTrackingConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def backend_kinds_are_unique(self) -> TrackingProtocol:
        """Reject duplicate TensorBoard destinations."""
        kinds = [backend.kind for backend in self.backends]
        if len(kinds) != len(set(kinds)):
            raise ValueError("tracking backend kinds must be unique")
        return self


def create_torchrl_logger(
    *,
    config: TrackingProtocol | None,
    run_name: str,
    rank: int = 0,
) -> Logger | None:
    """Create a TensorBoard logger on rank zero when requested."""
    if rank != 0 or config is None or not config.backends:
        return None

    return TensorboardLogger(
        exp_name=run_name,
        log_dir=config.backends[0].log_dir,
    )
