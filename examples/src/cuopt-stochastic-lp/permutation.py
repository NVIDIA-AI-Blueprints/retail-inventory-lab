# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact SKU-contiguous row/column permutation for ordering diagnostics."""

from dataclasses import dataclass

import numpy as np
from parent_formulation import LinearProgram


@dataclass
class SkuPermutation:
    """Retain original identities while presenting contiguous independent blocks."""

    original: LinearProgram
    reduced: LinearProgram
    columns: np.ndarray
    rows: np.ndarray

    def lift(self, primal: np.ndarray, dual: np.ndarray):
        """Invert both permutations without changing objective or dual signs."""
        x = np.empty_like(primal)
        y = np.empty_like(dual)
        x[self.columns] = primal
        y[self.rows] = dual
        return x, y


def group_skus(lp: LinearProgram, skus: np.ndarray) -> SkuPermutation:
    """Prove exact SKU separability and reorder every row and column, dropping none."""
    populated = np.diff(lp.matrix.indptr) != 0
    starts = lp.matrix.indptr[:-1][populated]
    entry_skus = skus[lp.matrix.indices]
    low = np.minimum.reduceat(entry_skus, starts)
    high = np.maximum.reduceat(entry_skus, starts)
    if not np.array_equal(low, high):
        raise ValueError("A constraint couples SKUs; grouping is not independent")
    row_skus = np.full(lp.matrix.shape[0], -1, dtype=np.int64)
    row_skus[populated] = low
    rows = np.argsort(row_skus, kind="stable")
    columns = np.argsort(skus, kind="stable")
    reordered = LinearProgram(
        lp.matrix[rows][:, columns].tocsr(),
        lp.objective[columns],
        lp.row_lower[rows],
        lp.row_upper[rows],
        lp.lower[columns],
        lp.upper[columns],
        lp.num_actions,
        lp.observation_roundoff,
    )
    return SkuPermutation(lp, reordered, columns, rows)
