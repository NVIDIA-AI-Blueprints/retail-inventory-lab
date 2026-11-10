# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict stochastic-planning settings; method selection is an explicit gate."""

from pathlib import Path
from typing import Literal

import yaml
from parent_config import LPConfig
from pydantic import BaseModel, ConfigDict, Field


class SolverTolerances(BaseModel):
    """Explicit portable convergence settings, separate from action feasibility."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    absolute_primal_tolerance: float = Field(default=1e-8, gt=0)
    relative_primal_tolerance: float = Field(default=1e-8, gt=0)
    absolute_dual_tolerance: float = Field(default=1e-8, gt=0)
    relative_dual_tolerance: float = Field(default=1e-8, gt=0)
    absolute_gap_tolerance: float = Field(default=1e-8, gt=0)
    relative_gap_tolerance: float = Field(default=1e-8, gt=0)


class StochasticConfig(BaseModel):
    """Keep parent economics separate from the user-directed Barrier settings."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    structure: Literal["O", "R"] = "O"
    scenarios: int = Field(default=8, ge=1)
    planning_seed: int = Field(default=7393001, ge=0)
    method: Literal["barrier"] | None = "barrier"
    recovery_method: Literal["barrier"] | None = None
    solver_tolerances: SolverTolerances = Field(default_factory=SolverTolerances)
    solver_presolve: Literal[0, 1, 2] = 2
    solver_crossover: bool = False
    economics: LPConfig

    @classmethod
    def read(cls, path: Path) -> "StochasticConfig":
        """Reject unknown fields rather than silently changing the experiment."""
        return cls.model_validate(yaml.safe_load(path.read_text()))
