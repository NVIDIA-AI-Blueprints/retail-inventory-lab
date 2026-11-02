# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent analytic checks of finite-bound elimination and dual lifting."""

import argparse
import json
from pathlib import Path

import numpy as np
from config import SolverTolerances
from fixed_reduction import eliminate_forced_bounds
from fixtures import oracle
from parent_formulation import LinearProgram
from scipy.sparse import csr_matrix
from solver import audit_dual


def main() -> None:
    """Exercise nonzero constants, chained implications, both senses and rejection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for sign in (-1.0, 1.0):
        for costs in ([3.0, -4.0, 1.0], [-3.0, 4.0, 1.0]):
            # x0 - x1 <= -5 and 0<=x1<=5 force x0=0,x1=5.
            lp = LinearProgram(
                csr_matrix([[sign, -sign, 0], [0, 0, 1]]),
                np.array(costs),
                np.array([-np.inf if sign > 0 else 5.0, 2.0]),
                np.array([-5.0 if sign > 0 else np.inf, np.inf]),
                np.zeros(3),
                np.array([np.inf, 5.0, np.inf]),
                3,
            )
            reduced = eliminate_forced_bounds(lp)
            assert reduced.columns.tolist() == [2]
            x, y = reduced.lift(np.array([2.0]), np.array([1.0]))
            np.testing.assert_allclose(x, oracle(lp), rtol=0, atol=1e-12)
            tolerances = SolverTolerances(
                **{k: 1e-10 for k in SolverTolerances.model_fields}
            )
            certificate = audit_dual(lp, x, y, tolerances)
            assert certificate["passed"]
            assert lp.objective @ x == reduced.objective_constant + 2
            records.append(
                {"sign": sign, "costs": costs, "dual": y.tolist(), **certificate}
            )
    # Exactly equal comparisons must not collapse even a very narrow feasible interval.
    lp.row_lower[0] = -np.inf
    lp.row_upper[0] = -5 + 1e-10
    assert len(eliminate_forced_bounds(lp).columns) == 3
    args.output.write_text(
        json.dumps({"passed": True, "records": records}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
