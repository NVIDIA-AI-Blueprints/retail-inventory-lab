# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent analytic checks for exact permutation, scaling and implied rows."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from availability_reduction import eliminate_implied_availability
from parent_formulation import LinearProgram
from permutation import group_skus
from scaling import scale_variables
from scipy.sparse import csr_matrix
from solver import audit_dual


def main() -> None:
    """Check dual/value identity and reject omitted coupling or lost-sales funding."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lp = LinearProgram(
        csr_matrix([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]),
        np.ones(3),
        np.array([2.0, 4.0]),
        np.array([2.0, 4.0]),
        np.zeros(3),
        np.full(3, np.inf),
        3,
    )
    x, y = np.array([1.0, 2.0, 3.0]), np.ones(2)
    grouped = group_skus(lp, np.array([0, 1, 0]))
    lifted = grouped.lift(x[grouped.columns], y[grouped.rows])
    np.testing.assert_array_equal(lifted[0], x)
    np.testing.assert_array_equal(lifted[1], y)
    assert audit_dual(lp, *lifted)["passed"]
    for scale in (0.01, 100.0):
        transformed = scale_variables(lp, scale)
        lifted = transformed.lift(x / scale, y * scale)
        np.testing.assert_allclose(lifted[0], x, rtol=0, atol=1e-12)
        assert audit_dual(lp, *lifted)["passed"]
    try:
        group_skus(lp, np.array([0, 1, 1]))
    except ValueError:
        pass
    else:
        raise AssertionError("Cross-SKU coupling accepted")
    model = SimpleNamespace(
        parent=SimpleNamespace(
            node_position={0: 0},
            src=np.array([0]),
            edges=np.array([0]),
            graph=SimpleNamespace(num_skus=1),
            horizon=1,
            stock_count=1,
        ),
        config=SimpleNamespace(scenarios=1),
    )
    warehouse = LinearProgram(
        csr_matrix([[1.0, 1.0], [0.0, 1.0]]),
        np.ones(2),
        np.array([2.0, -np.inf]),
        np.array([2.0, 2.0]),
        np.zeros(2),
        np.full(2, np.inf),
        2,
    )
    reduced = eliminate_implied_availability(warehouse, model)
    assert reduced.removed.tolist() == [1]
    assert audit_dual(warehouse, *reduced.lift(np.array([0.0, 2.0]), np.array([1.0])))[
        "passed"
    ]
    retailer = LinearProgram(
        csr_matrix([[1.0, 1.0, -1.0], [0.0, 1.0, 0.0]]),
        np.ones(3),
        warehouse.row_lower,
        warehouse.row_upper,
        np.zeros(3),
        np.full(3, np.inf),
        3,
    )
    assert len(eliminate_implied_availability(retailer, model).removed) == 0
    args.output.write_text(
        json.dumps(
            {
                "passed": True,
                "checks": [
                    "permutation primal/dual/root identity",
                    "scaling primal/dual objective identity",
                    "cross-SKU coupling rejected",
                    "warehouse implied row proof",
                    "retailer lost-sales source row retained",
                ],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
