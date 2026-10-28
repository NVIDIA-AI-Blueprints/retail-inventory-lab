# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An interpretable threshold-only extension of the native (s,S) policy."""

from pathlib import Path

import torch
import yaml
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.policies import BaselineSSPolicy
from inventory_lab.sim.state import SimState
from pydantic import BaseModel, ConfigDict, Field


class ThresholdConfig(BaseModel):
    """Positive multipliers for native reorder levels and order gaps."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    reorder_scale: float = Field(ge=1.0, le=3.0)
    gap_scale: float = Field(ge=0.5, le=2.0)


class ScaledSSPolicy(BaselineSSPolicy):
    """Keep native observations, route selection and requests; adjust thresholds."""

    def __init__(self, graph: CompiledGraph, config: ThresholdConfig) -> None:
        """Build the native graph policy with a validated scalar configuration."""
        super().__init__(graph)
        self.config = config

    def compute_reorder_levels(
        self, state: SimState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Scale native active-line s and Q, returning ordered integer thresholds.

        All tensors retain native (batch, active lines), dtype and device.
        Zero-demand lines remain zero. The unit configuration is bitwise native.
        No forecast, physical state, cost, or random generator is modified.
        """
        q0, alpha, gap, reorder, upper = super().compute_reorder_levels(state)
        if self.config.reorder_scale == 1 and self.config.gap_scale == 1:
            return q0, alpha, gap, reorder, upper
        reorder = torch.ceil(reorder * self.config.reorder_scale)
        gap = torch.ceil(gap * self.config.gap_scale)
        return q0, alpha, gap, reorder, reorder + gap


def load_policy(path: Path, graph: CompiledGraph) -> ScaledSSPolicy:
    """Reload the complete portable YAML parameter bundle on the supplied graph."""
    config = ThresholdConfig.model_validate(yaml.safe_load(path.read_text()))
    return ScaledSSPolicy(graph, config)
