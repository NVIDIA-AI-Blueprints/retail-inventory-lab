# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Analytic original-array primal/dual proof for lost-sales substitution."""

import argparse
import json
from pathlib import Path

import numpy as np
from config import SolverTolerances
from fixtures import oracle
from loss_elimination import eliminate_losses
from parent_formulation import LinearProgram
from scipy.sparse import csr_matrix
from solver import audit_dual


def main() -> None:
    """Check interior/lower/upper loss bounds and negative retained costs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for rhs in (-3.0, 2.0):
        for inventory_cost in (1.0, -8.0):
            lp = LinearProgram(
                csr_matrix([[1.0, -1.0]]),
                np.array([inventory_cost, 5.0]),
                np.array([rhs]),
                np.array([rhs]),
                np.zeros(2),
                np.array([np.inf, 4.0]),
                1,
            )
            transformed = eliminate_losses(lp, np.array([1]))
            primal = oracle(transformed.reduced)
            row_dual = np.array([inventory_cost + 5 if primal[0] > 0 else 0.0])
            x, y = transformed.lift(primal, row_dual)
            np.testing.assert_allclose(x, oracle(lp), atol=1e-12, rtol=0)
            tolerances = SolverTolerances(
                **{k: 1e-10 for k in SolverTolerances.model_fields}
            )
            certificate = audit_dual(lp, x, y, tolerances)
            assert certificate["passed"]
            np.testing.assert_allclose(
                lp.objective @ x,
                transformed.reduced.objective @ primal + transformed.objective_constant,
                atol=1e-12,
                rtol=0,
            )
            records.append(
                {"rhs": rhs, "inventory_cost": inventory_cost, **certificate}
            )
    args.output.write_text(
        json.dumps({"passed": True, "records": records}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
