# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact propagation of row faces that force variables to existing bounds."""

from dataclasses import dataclass

import numpy as np
from parent_formulation import LinearProgram


@dataclass
class FixedReduction:
    """Original-space primal/dual lift, including fixed objective contributions."""

    original: LinearProgram
    reduced: LinearProgram
    columns: np.ndarray
    rows: np.ndarray
    fixed_values: np.ndarray
    implications: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    objective_constant: float

    def lift(self, primal: np.ndarray, dual: np.ndarray):
        """Reconstruct original values and complementary bound multipliers."""
        x = self.fixed_values.copy()
        x[self.columns] = primal
        y = np.zeros_like(self.original.row_lower)
        y[self.rows] = dual
        reduced_cost = self.original.objective - self.original.matrix.T @ y
        for rows, columns, senses in reversed(self.implications):
            matrix = self.original.matrix[rows]
            selected = np.zeros(len(x), dtype=bool)
            selected[columns] = True
            relevant = selected[matrix.indices]
            row_ids = np.repeat(np.arange(len(rows)), np.diff(matrix.indptr))
            # Upper face: negative y; lower face: positive y. Their effects
            # on reduced costs point toward each newly forced bound's sign.
            direction = -senses[row_ids] * np.sign(matrix.data)
            needs = np.zeros(matrix.nnz)
            needs[relevant] = np.maximum(
                0,
                -direction[relevant]
                * reduced_cost[matrix.indices[relevant]]
                / np.abs(matrix.data[relevant]),
            )
            required = np.zeros(len(rows))
            np.maximum.at(required, row_ids, needs)
            correction = senses * required
            y[rows] += correction
            reduced_cost -= matrix.T @ correction
        return x, y


def eliminate_forced_bounds(lp: LinearProgram) -> FixedReduction:
    """Eliminate only exact implications, without approximate bound comparisons.

    If a row's upper bound equals its minimum possible activity, every
    participating variable must attain its minimizing bound. The lower/max
    case is symmetric. Repeating this argument preserves the entire feasible
    set, not merely one optimal solution. No objective information is used.
    """
    if np.any(lp.lower != 0):
        raise ValueError("This propagation requires original lower bounds zero")
    fixed = lp.upper == 0
    values = np.zeros_like(lp.objective)
    implications = []
    while True:
        columns = np.flatnonzero(~fixed)
        matrix = lp.matrix[:, columns].tocsr()
        shift = lp.matrix @ values
        lower = lp.row_lower - shift
        upper = lp.row_upper - shift
        populated = np.diff(matrix.indptr) != 0
        starts = matrix.indptr[:-1][populated]
        entry_upper = lp.upper[columns[matrix.indices]]
        minimum_terms = np.zeros(matrix.nnz)
        maximum_terms = np.zeros(matrix.nnz)
        negative = matrix.data < 0
        positive = matrix.data > 0
        minimum_terms[negative] = matrix.data[negative] * entry_upper[negative]
        maximum_terms[positive] = matrix.data[positive] * entry_upper[positive]
        minimum = np.zeros(matrix.shape[0])
        maximum = np.zeros(matrix.shape[0])
        minimum[populated] = np.add.reduceat(minimum_terms, starts)
        maximum[populated] = np.add.reduceat(maximum_terms, starts)
        upper_face = populated & np.isfinite(minimum) & (upper == minimum)
        lower_face = populated & np.isfinite(maximum) & (lower == maximum)
        rows = np.flatnonzero(upper_face | lower_face)
        if not len(rows):
            break
        face = matrix[rows].tocsr()
        senses = np.where(upper_face[rows], -1.0, 1.0)
        row_ids = np.repeat(np.arange(len(rows)), np.diff(face.indptr))
        original_columns = columns[face.indices]
        to_upper = senses[row_ids] * face.data > 0
        targets = np.where(to_upper, lp.upper[original_columns], 0)
        if not np.isfinite(targets).all():
            raise ValueError("An implied bound was infinite")
        new_columns, inverse = np.unique(original_columns, return_inverse=True)
        target_low = np.full(len(new_columns), np.inf)
        target_high = np.full(len(new_columns), -np.inf)
        np.minimum.at(target_low, inverse, targets)
        np.maximum.at(target_high, inverse, targets)
        if not np.array_equal(target_low, target_high):
            raise ValueError("Contradictory exact bound implications")
        values[new_columns] = target_low
        fixed[new_columns] = True
        implications.append((rows, new_columns, senses))
    empty = ~populated
    if np.any(lower[empty] > 0) or np.any(upper[empty] < 0):
        raise ValueError("Fixed-bound propagation exposes infeasibility")
    rows = np.flatnonzero(populated)
    reduced = LinearProgram(
        matrix[rows].tocsr(),
        lp.objective[columns],
        lower[rows],
        upper[rows],
        lp.lower[columns],
        lp.upper[columns],
        int(np.count_nonzero(columns < lp.num_actions)),
        lp.observation_roundoff,
    )
    return FixedReduction(
        lp,
        reduced,
        columns,
        rows,
        values,
        implications,
        float(lp.objective @ values),
    )
