# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent exact-gap formulation proof on signed costs and row senses."""

import argparse
import json
from pathlib import Path

import numpy as np
from config import SolverTolerances
from fixtures import oracle
from parent_formulation import LinearProgram
from primal_dual import primal_dual_gap
from scipy.sparse import csr_matrix
from solver import audit_dual


def main() -> None:
    """Compare the joint gap LP with independent original-LP optimum."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for c in ([1.0, -2.0, 3.0], [-1.0, 2.0, -3.0]):
        lp = LinearProgram(
            csr_matrix(np.eye(3)),
            np.array(c),
            np.array([2.0, -np.inf, 4.0]),
            np.array([np.inf, 3.0, 4.0]),
            np.zeros(3),
            np.array([6.0, 5.0, np.inf]),
            3,
        )
        transformed = primal_dual_gap(lp)
        joint = oracle(transformed.reduced)
        x, y = transformed.lift(joint, np.empty(0))
        np.testing.assert_allclose(
            lp.objective @ x, lp.objective @ oracle(lp), atol=1e-10, rtol=0
        )
        np.testing.assert_allclose(
            transformed.reduced.objective @ joint, 0, atol=1e-10, rtol=0
        )
        tolerance = SolverTolerances(
            **{k: 1e-10 for k in SolverTolerances.model_fields}
        )
        certificate = audit_dual(lp, x, y, tolerance)
        assert certificate["passed"]
        records.append(certificate)
    args.output.write_text(
        json.dumps({"passed": True, "records": records}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
