# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact elimination of lost-sales variables using their unique balance rows."""

from dataclasses import dataclass

import numpy as np
from formulation import Formulation
from parent_formulation import LinearProgram


@dataclass
class LossElimination:
    """Equivalent ranged-row LP and original primal/dual reconstruction."""

    original: LinearProgram
    reduced: LinearProgram
    columns: np.ndarray
    loss_columns: np.ndarray
    balance_rows: np.ndarray
    loss_costs: np.ndarray
    objective_constant: float

    def lift(self, primal: np.ndarray, dual: np.ndarray):
        """Restore u=A_without_u*x-b and y_balance=y_ranged-c_u."""
        x = np.zeros_like(self.original.objective)
        x[self.columns] = primal
        activity = self.original.matrix @ x
        x[self.loss_columns] = (
            activity[self.balance_rows] - self.original.row_lower[self.balance_rows]
        )
        y = dual.copy()
        y[self.balance_rows] -= self.loss_costs
        return x, y


def loss_columns(model: Formulation) -> np.ndarray:
    """Locate all path-specific original lost-sales columns without resampling."""
    base = model.parent
    config = model.config
    q_count = (
        base.q_count
        if config.structure == "O"
        else base.actions + config.scenarios * (base.horizon - 1) * base.actions
    )
    tail = base.variables - base.q_count
    return np.concatenate(
        [
            q_count
            + scenario * tail
            + np.arange(base.u_offset, base.v_offset)
            - base.q_count
            for scenario in range(config.scenarios)
        ]
    )


def eliminate_losses(lp: LinearProgram, losses: np.ndarray) -> LossElimination:
    """Replace -u+a*x=b, 0<=u<=d by b<=a*x<=b+d exactly.

    The objective becomes c_other*x+c_u*a*x-c_u*b. Keeping the
    constant and subtracting c_u from lifted row multipliers preserves the
    original primal/dual objectives, including upper-bound contributions.
    """
    part = lp.matrix[:, losses].tocsc()
    if not np.all(np.diff(part.indptr) == 1) or not np.all(part.data == -1):
        raise ValueError("Each eliminated loss must have one coefficient, exactly -1")
    rows = part.indices.copy()
    if len(np.unique(rows)) != len(rows):
        raise ValueError("Loss columns share a balance row")
    if not np.array_equal(lp.row_lower[rows], lp.row_upper[rows]):
        raise ValueError("Loss elimination requires equality balance rows")
    if np.any(lp.lower[losses] != 0) or not np.isfinite(lp.upper[losses]).all():
        raise ValueError("Loss bounds must be zero to finite sampled demand")
    keep = np.ones(len(lp.objective), dtype=bool)
    keep[losses] = False
    columns = np.flatnonzero(keep)
    costs = lp.objective[losses]
    weights = np.zeros(len(lp.row_lower))
    weights[rows] = costs
    objective = lp.objective[columns] + (lp.matrix.T @ weights)[columns]
    lower, upper = lp.row_lower.copy(), lp.row_upper.copy()
    upper[rows] += lp.upper[losses]
    reduced = LinearProgram(
        lp.matrix[:, columns].tocsr(),
        objective,
        lower,
        upper,
        lp.lower[columns],
        lp.upper[columns],
        lp.num_actions,
        lp.observation_roundoff,
    )
    return LossElimination(
        lp,
        reduced,
        columns,
        losses,
        rows,
        costs,
        -float(costs @ lp.row_lower[rows]),
    )
