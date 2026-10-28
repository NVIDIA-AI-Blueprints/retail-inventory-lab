# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact elimination of nonnegative variables logically forced to zero.

No economic dominance rule is used. Original constraints are retained through
explicit row/column maps and a constructive dual lift for each implication.
"""

from dataclasses import dataclass

import numpy as np
from parent_formulation import LinearProgram


@dataclass
class ZeroReduction:
    """An equivalent LP plus an auditable original-space primal/dual mapping."""

    original: LinearProgram
    reduced: LinearProgram
    columns: np.ndarray
    rows: np.ndarray
    implications: list[tuple[np.ndarray, np.ndarray, np.ndarray]]

    def lift(self, primal: np.ndarray, dual: np.ndarray):
        """Lift multipliers in reverse implication order, preserving dual value."""
        x = np.zeros_like(self.original.objective)
        x[self.columns] = primal
        y = np.zeros_like(self.original.row_lower)
        y[self.rows] = dual
        reduced_cost = self.original.objective - self.original.matrix.T @ y
        for rows, columns, signs in reversed(self.implications):
            matrix = self.original.matrix[rows]
            new_columns = np.zeros(len(x), dtype=bool)
            new_columns[columns] = True
            relevant = new_columns[matrix.indices]
            row_indices = np.repeat(np.arange(len(rows)), np.diff(matrix.indptr))
            needs = np.zeros(matrix.nnz)
            needs[relevant] = np.maximum(
                0,
                -reduced_cost[matrix.indices[relevant]]
                / (matrix.data[relevant] * signs[row_indices[relevant]]),
            )
            required = np.zeros(len(rows))
            np.maximum.at(required, row_indices, needs)
            correction = -signs * required
            y[rows] += correction
            reduced_cost -= matrix.T @ correction
        return x, y


def eliminate_forced_zeros(lp: LinearProgram) -> ZeroReduction:
    """Propagate only exact zero-bound implications for nonnegative variables.

    A positive-coefficient row with upper bound zero forces all its surviving
    variables to zero. The sign-reversed lower-bound case is identical. Earlier
    fixed variables disappear exactly; no constraint, sampled path or cost is
    approximated. Nonzero lower bounds are deliberately unsupported.
    """
    if np.any(lp.lower != 0):
        raise ValueError("Zero reduction requires original lower bounds exactly zero")
    fixed = lp.upper == 0
    implications = []
    while True:
        columns = np.flatnonzero(~fixed)
        matrix = lp.matrix[:, columns].tocsr()
        populated = np.diff(matrix.indptr) != 0
        starts = matrix.indptr[:-1][populated]
        minimum = np.full(matrix.shape[0], np.inf)
        maximum = np.full(matrix.shape[0], -np.inf)
        if len(starts):
            minimum[populated] = np.minimum.reduceat(matrix.data, starts)
            maximum[populated] = np.maximum.reduceat(matrix.data, starts)
        positive = populated & (minimum > 0) & (lp.row_upper == 0)
        negative = populated & (maximum < 0) & (lp.row_lower == 0)
        rows = np.flatnonzero(positive | negative)
        if not len(rows):
            break
        forced = np.unique(columns[matrix[rows].indices])
        implications.append((rows, forced, np.where(positive[rows], 1.0, -1.0)))
        fixed[forced] = True
    empty = ~populated
    if np.any(lp.row_lower[empty] > 0) or np.any(lp.row_upper[empty] < 0):
        raise ValueError("Exact zero elimination exposes an infeasible empty row")
    rows = np.flatnonzero(populated)
    reduced = LinearProgram(
        matrix[rows].tocsr(),
        lp.objective[columns],
        lp.row_lower[rows],
        lp.row_upper[rows],
        lp.lower[columns],
        lp.upper[columns],
        int(np.count_nonzero(columns < lp.num_actions)),
        lp.observation_roundoff,
    )
    return ZeroReduction(lp, reduced, columns, rows, implications)
