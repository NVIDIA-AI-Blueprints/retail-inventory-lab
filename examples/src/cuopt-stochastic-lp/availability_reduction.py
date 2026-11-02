# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Remove only availability rows proved implied by original conservation bounds."""

from dataclasses import dataclass

import numpy as np
from formulation import Formulation
from parent_formulation import LinearProgram


@dataclass
class AvailabilityReduction:
    """Equivalent LP with omitted multipliers restored as exact zeros."""

    original: LinearProgram
    reduced: LinearProgram
    rows: np.ndarray
    removed: np.ndarray

    def lift(self, primal: np.ndarray, dual: np.ndarray):
        """Keep all variables and lift the reduced row multipliers by identity."""
        y = np.zeros_like(self.original.row_lower)
        y[self.rows] = dual
        return primal, y


def eliminate_implied_availability(
    lp: LinearProgram, model: Formulation
) -> AvailabilityReduction:
    """Prove A_balance-A_availability is nonnegative on nonnegative variables.

    For an equality A_balance*x=b and an inequality A_availability*x<=b,
    that identity makes the inequality redundant. Original row validation still
    checks it after every solve. Retailer/outgoing combinations with a loss
    term fail this proof and remain present.
    """
    base = model.parent
    nodes = [
        base.node_position[int(node)]
        for node in np.unique(base.src[base.edges])
        if int(node) in base.node_position
    ]
    k = base.graph.num_skus
    balances = np.array(
        [
            day * base.stock_count + node * k + sku
            for day in range(base.horizon)
            for node in nodes
            for sku in range(k)
        ]
    )
    per_path = lp.matrix.shape[0] // model.config.scenarios
    base_rows = per_path - len(balances)
    removed = []
    for scenario in range(model.config.scenarios):
        eq = scenario * per_path + balances
        avail = scenario * per_path + base_rows + np.arange(len(balances))
        difference = (lp.matrix[eq] - lp.matrix[avail]).tocsr()
        difference.eliminate_zeros()
        if not np.all(lp.row_lower[eq] == lp.row_upper[eq]):
            raise ValueError(
                "Availability proof requires exact conservation equalities"
            )
        positive_difference = np.ones(len(eq), dtype=bool)
        bad_entries = (difference.data < 0) | (lp.lower[difference.indices] < 0)
        row_ids = np.repeat(np.arange(len(eq)), np.diff(difference.indptr))
        positive_difference[np.unique(row_ids[bad_entries])] = False
        proven = (
            positive_difference
            & np.isneginf(lp.row_lower[avail])
            & (lp.row_upper[avail] == lp.row_upper[eq])
        )
        removed.extend(avail[proven].tolist())
    removed = np.asarray(removed, dtype=np.int64)
    keep = np.ones(len(lp.row_lower), dtype=bool)
    keep[removed] = False
    rows = np.flatnonzero(keep)
    reduced = LinearProgram(
        lp.matrix[rows].tocsr(),
        lp.objective,
        lp.row_lower[rows],
        lp.row_upper[rows],
        lp.lower,
        lp.upper,
        lp.num_actions,
        lp.observation_roundoff,
    )
    return AvailabilityReduction(lp, reduced, rows, removed)
