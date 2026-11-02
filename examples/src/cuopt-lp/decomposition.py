# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact SKU partitions of an already constructed, separable planning LP.

The native full-network state and forecasts are never partitioned or simulated
here. Shared capacity rows reject decomposition. Each retained row and column
belongs to exactly one block, with no cross-block nonzero coefficients.
"""

import numpy as np
from formulation import Formulation, LinearProgram
from scipy.sparse import csr_matrix


class SKUBlocks:
    """Cache independent CSR blocks while retaining native first-day action order."""

    def __init__(self, formulation: Formulation, block_size: int):
        """Reject coupling before constructing a complete SKU row/column partition."""
        if block_size < 1:
            raise ValueError("SKU block size must be positive")
        if formulation.capacity_count:
            raise ValueError(
                "SKU decomposition cannot remove shared capacity constraints"
            )
        self.formulation = formulation
        sku_count = formulation.graph.num_skus
        stock_skus = np.tile(
            np.arange(sku_count), formulation.horizon * len(formulation.nodes)
        )
        loss_skus = np.tile(
            np.arange(sku_count), formulation.horizon * len(formulation.retailers)
        )
        self.column_skus = np.concatenate(
            [np.tile(formulation.skus, formulation.horizon), stock_skus, loss_skus]
            + ([stock_skus] if formulation.safety_enabled else [])
        )
        self.row_skus = np.tile(stock_skus, 2 if formulation.safety_enabled else 1)
        self.indices = []
        for start in range(0, sku_count, block_size):
            end = min(start + block_size, sku_count)
            columns = np.flatnonzero(
                (self.column_skus >= start) & (self.column_skus < end)
            )
            rows = np.flatnonzero((self.row_skus >= start) & (self.row_skus < end))
            actions = columns[columns < formulation.actions]
            self.indices.append((rows, columns, actions))
        self._matrix: csr_matrix | None = None
        self._blocks: list[csr_matrix] = []

    def split(self, lp: LinearProgram) -> list[tuple[np.ndarray, LinearProgram]]:
        """Return exact independent LPs and their first-day native action indices."""
        if lp.matrix.shape != (len(self.row_skus), len(self.column_skus)):
            raise ValueError("LP dimensions differ from the validated SKU partition")
        if lp.matrix is not self._matrix:
            row_indices = np.repeat(
                np.arange(lp.matrix.shape[0]), np.diff(lp.matrix.indptr)
            )
            if not np.array_equal(
                self.row_skus[row_indices], self.column_skus[lp.matrix.indices]
            ):
                raise ValueError("LP contains a cross-SKU constraint")
            self._blocks = [
                lp.matrix[rows][:, columns] for rows, columns, _ in self.indices
            ]
            if sum(matrix.nnz for matrix in self._blocks) != lp.matrix.nnz:
                raise ValueError("SKU partition did not preserve every coefficient")
            self._matrix = lp.matrix
        return [
            (
                actions,
                LinearProgram(
                    matrix,
                    lp.objective[columns],
                    lp.row_lower[rows],
                    lp.row_upper[rows],
                    lp.lower[columns],
                    lp.upper[columns],
                    len(actions),
                ),
            )
            for matrix, (rows, columns, actions) in zip(
                self._blocks, self.indices, strict=True
            )
        ]
