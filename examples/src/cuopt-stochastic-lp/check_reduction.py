# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Analytic primal/dual proofs for exact zero propagation and lifting."""

import argparse
import json
from pathlib import Path

import numpy as np
from fixtures import oracle
from parent_formulation import LinearProgram
from reduction import eliminate_forced_zeros
from scipy.sparse import csr_matrix
from solver import audit_dual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = []
    for sign in (1.0, -1.0):
        for costs in ([-3.0, 4.0, 1.0], [-10.0, -10.0, 1.0]):
            lp = LinearProgram(
                csr_matrix([[0.0, sign, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 1.0]]),
                np.array(costs),
                np.array([-np.inf if sign > 0 else 0.0, -np.inf, 2.0]),
                np.array([0.0 if sign > 0 else np.inf, 0.0, np.inf]),
                np.zeros(3),
                np.full(3, np.inf),
                3,
            )
            reduction = eliminate_forced_zeros(lp)
            assert reduction.columns.tolist() == [2]
            x, y = reduction.lift(np.array([2.0]), np.array([1.0]))
            assert audit_dual(lp, x, y)["passed"]
            np.testing.assert_allclose(x, oracle(lp), atol=1e-10)
            assert lp.objective @ x == 2.0
            checks.append(
                {
                    "forcing_row_sign": sign,
                    "costs": costs,
                    "dual": y.tolist(),
                    "objective": 2.0,
                }
            )
    # A nonzero source allowance cannot justify fixing shipments to zero.
    lp.row_upper[1] = 1.0
    reduction = eliminate_forced_zeros(lp)
    assert 0 in reduction.columns
    args.output.write_text(
        json.dumps(
            {"passed": True, "checks": checks, "nonzero_bound_not_eliminated": True},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
