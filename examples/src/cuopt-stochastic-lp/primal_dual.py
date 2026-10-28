# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact primal/dual gap LP with known optimal objective zero.

This is a numerical diagnostic, not a policy family. Both factors are the same
original LP: independent primal and dual feasibility, minimizing their gap.
It avoids scaling a componentwise complementarity threshold by total cost.
"""

from dataclasses import dataclass

import numpy as np
from parent_formulation import LinearProgram
from scipy.sparse import block_diag, coo_matrix, hstack


@dataclass
class PrimalDualLP:
    """Extract the original primal and dual from joint primal decision columns."""

    original: LinearProgram
    reduced: LinearProgram

    def lift(self, primal: np.ndarray, dual: np.ndarray):
        """Return x and the embedded original row multipliers, not joint duals."""
        n = len(self.original.objective)
        m = len(self.original.row_lower)
        return primal[:n].copy(), primal[n : n + m].copy()


def primal_dual_gap(lp: LinearProgram) -> PrimalDualLP:
    """Build min c*x-b*y+u*v subject to original primal and dual feasibility.

    Original variable lower bounds must be zero. Equality rows give free y;
    upper rows give y<=0; lower rows give y>=0. For each finite variable upper
    bound, v>=0 enforces A.T*y-v<=c. Weak duality gives objective>=0 and strong
    duality gives minimum zero. Thus every minimizer supplies an original LP
    optimum, without changing demands, delay draws, routing or root identity.
    """
    if np.any(lp.lower != 0):
        raise ValueError(
            "Gap reformulation requires original zero variable lower bounds"
        )
    lo, hi = np.isfinite(lp.row_lower), np.isfinite(lp.row_upper)
    equality = lo & hi & (lp.row_lower == lp.row_upper)
    if np.any((lo & hi & ~equality) | (~lo & ~hi)):
        raise ValueError("This gap formulation supports equality and one-sided rows")
    rhs = np.where(lo, lp.row_lower, lp.row_upper)
    y_lower = np.where(lo & ~equality, 0.0, -np.inf)
    y_upper = np.where(hi & ~equality, 0.0, np.inf)
    n = len(lp.objective)
    bounded = np.flatnonzero(np.isfinite(lp.upper))
    v_matrix = coo_matrix(
        (-np.ones(len(bounded)), (bounded, np.arange(len(bounded)))),
        shape=(n, len(bounded)),
    ).tocsr()
    dual_matrix = hstack([lp.matrix.T, v_matrix], format="csr")
    joint = LinearProgram(
        block_diag((lp.matrix, dual_matrix), format="csr"),
        np.concatenate([lp.objective, -rhs, lp.upper[bounded]]),
        np.concatenate([lp.row_lower, np.full(n, -np.inf)]),
        np.concatenate([lp.row_upper, lp.objective]),
        np.concatenate([lp.lower, y_lower, np.zeros(len(bounded))]),
        np.concatenate([lp.upper, y_upper, np.full(len(bounded), np.inf)]),
        lp.num_actions,
        lp.observation_roundoff,
    )
    return PrimalDualLP(lp, joint)
