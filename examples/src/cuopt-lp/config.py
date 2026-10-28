# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validated settings for a causal continuous rolling-horizon LP."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class LPConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    horizon: int = Field(default=28, ge=2, le=448)
    method: Literal["pdlp", "barrier"] = "pdlp"
    time_limit: float = Field(default=30, gt=0)
    tolerance: float = Field(default=1e-6, gt=0, le=1e-3)
    dual_tolerance: float | None = Field(default=None, gt=0, le=1e-3)
    gap_tolerance: float | None = Field(default=None, gt=0, le=1e-3)
    pdlp_mode: Literal["default", "Stable3", "Methodical1", "Fast1"] = "default"
    pdlp_recovery_mode: Literal["Stable3", "Methodical1", "Fast1"] | None = None
    primal_dual_initialization: bool = False
    restart_worker_on_failure: bool = False
    residual_absolute: float = Field(default=1e-4, gt=0)
    residual_relative: float = Field(default=1e-6, gt=0)
    negative_tolerance: float = Field(default=1e-4, gt=0)
    presolve: bool = True
    crossover: bool = True
    cudss_deterministic: bool = False
    barrier_augmented: Literal[-1, 0, 1] = -1
    barrier_iteration_limit: int | None = Field(default=None, ge=1)
    recovery_method: Literal["none", "pdlp"] = "none"
    retailer_safety_z: float = Field(default=0, ge=0, le=6)
    upstream_safety_z: float = Field(default=0, ge=0, le=6)
    safety_penalty: float = Field(default=5, gt=0, le=50)
    safety_window: Literal["daily", "review"] = "daily"
    review_period: int = Field(default=1, ge=1, le=28)
    review_strength: float = Field(default=0, ge=0, le=10)
    review_throughput_floor: float = Field(default=1, gt=0)
    review_alignment: Literal["synchronous", "lead_time"] = "synchronous"
    review_rule: Literal["fixed", "eoq"] = "fixed"
    eoq_scale: float = Field(default=1, gt=0, le=4)
    sku_block_size: int = Field(default=0, ge=0)
    solver_threads: int = Field(default=1, ge=1)
    numerical_zero_tolerance: float = Field(default=0, ge=0, le=1e-6)

    @model_validator(mode="after")
    def validate_recovery(self) -> "LPConfig":
        if self.primal_dual_initialization and self.method != "pdlp":
            raise ValueError("Primal/dual initialization requires primary PDLP")
        if (
            self.restart_worker_on_failure
            and self.recovery_method == "none"
            and self.pdlp_recovery_mode is None
        ):
            raise ValueError("Worker restart requires a configured recovery solve")
        if self.pdlp_recovery_mode is not None and (
            self.method != "pdlp" or self.recovery_method != "none"
        ):
            raise ValueError("Alternate PDLP recovery requires primary PDLP only")
        if self.numerical_zero_tolerance > self.residual_absolute / 10:
            raise ValueError(
                "Numerical zero cleanup must be below the primal acceptance scale"
            )
        if self.method != "barrier" and self.barrier_iteration_limit is not None:
            raise ValueError("barrier_iteration_limit requires primary barrier")
        if self.recovery_method != "none" and (
            self.method != "barrier" or not self.presolve or not self.crossover
        ):
            raise ValueError(
                "PDLP recovery requires primary barrier, presolve and crossover"
            )
        return self

    @classmethod
    def read(cls, path: Path) -> "LPConfig":
        return cls.model_validate(yaml.safe_load(path.read_text()))
