# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional exact algebraic SKU partition; never partitions native simulation.

This experimental utility is not enabled in the deployed policy. It consumes an
already sampled joint matrix, so every block shares its original scenario bank.
"""

from collections.abc import Iterator

import numpy as np
from formulation import Formulation
from parent_formulation import LinearProgram


def column_skus(formulation: Formulation) -> np.ndarray:
    """Map every shared or path-specific column to its native SKU identity."""
    base = formulation.parent
    config = formulation.config
    shipment_days = (
        base.horizon
        if config.structure == "O"
        else 1 + config.scenarios * (base.horizon - 1)
    )
    tails = config.scenarios * (base.variables - base.q_count)
    return np.concatenate(
        (
            np.tile(base.skus, shipment_days),
            np.tile(np.arange(base.graph.num_skus), tails // base.graph.num_skus),
        )
    )


def partition(
    lp: LinearProgram, skus: np.ndarray, block_size: int
) -> Iterator[tuple[np.ndarray, LinearProgram]]:
    """Prove all row couplings fit blocks, then retain exact sparse subproblems.

    Columns stay in their original order, including root-action order. No row,
    variable bound, objective coefficient or same-SKU route is approximated.
    Cross-block coupling fails closed, including weighted capacity constraints.
    """
    if block_size < 1 or skus.shape != lp.objective.shape or (skus < 0).any():
        raise ValueError("Invalid SKU partition")
    labels = skus // block_size
    populated = np.diff(lp.matrix.indptr) > 0
    starts = lp.matrix.indptr[:-1][populated]
    entries = labels[lp.matrix.indices]
    low = np.minimum.reduceat(entries, starts)
    high = np.maximum.reduceat(entries, starts)
    if not np.array_equal(low, high):
        raise ValueError("A native LP constraint couples different SKU blocks")
    empty = ~populated
    if (lp.row_lower[empty] > 0).any() or (lp.row_upper[empty] < 0).any():
        raise ValueError("Infeasible empty row")
    row_labels = np.full(lp.matrix.shape[0], -1, dtype=np.int64)
    row_labels[populated] = low
    del entries, low, high
    for label in np.unique(labels):
        columns = np.flatnonzero(labels == label)
        rows = np.flatnonzero(row_labels == label)
        yield (
            columns,
            LinearProgram(
                lp.matrix[rows][:, columns].tocsr(),
                lp.objective[columns],
                lp.row_lower[rows],
                lp.row_upper[rows],
                lp.lower[columns],
                lp.upper[columns],
                int(np.count_nonzero(columns < lp.num_actions)),
                lp.observation_roundoff,
            ),
        )


def assemble(
    lp: LinearProgram, pieces: list[tuple[np.ndarray, np.ndarray]]
) -> np.ndarray:
    """Reconstruct original column/action order and reject gaps or duplication."""
    values = np.empty_like(lp.objective)
    covered = np.zeros(len(values), dtype=bool)
    for columns, solution in pieces:
        if covered[columns].any() or solution.shape != columns.shape:
            raise ValueError("Invalid block reconstruction")
        values[columns] = solution
        covered[columns] = True
    if not covered.all():
        raise ValueError("Incomplete block reconstruction")
    return values
