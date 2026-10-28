# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact uniform variable/row scaling, with original-array certificate mapping."""

from dataclasses import dataclass

import numpy as np
from parent_formulation import LinearProgram


@dataclass
class UniformScaling:
    """Represent x=s*z, A*z in [l/s,u/s], and objective (s*c)*z."""

    original: LinearProgram
    reduced: LinearProgram
    scale: float

    def lift(self, primal: np.ndarray, dual: np.ndarray):
        """Map x=s*z and y=y_scaled/s, preserving primal/dual objectives."""
        return primal * self.scale, dual / self.scale


def scale_variables(lp: LinearProgram, scale: float) -> UniformScaling:
    """Apply a positive exact algebraic scaling without changing any constraints."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Variable scaling must be finite and positive")
    scaled = LinearProgram(
        lp.matrix,
        lp.objective * scale,
        lp.row_lower / scale,
        lp.row_upper / scale,
        lp.lower / scale,
        lp.upper / scale,
        lp.num_actions,
        lp.observation_roundoff,
    )
    return UniformScaling(lp, scaled, scale)
