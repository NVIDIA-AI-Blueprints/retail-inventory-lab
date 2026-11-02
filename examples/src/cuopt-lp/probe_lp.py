# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Diagnose a saved rejected LP with an independent oracle and cuOpt settings."""

import argparse
from pathlib import Path

import numpy as np
from check import oracle
from config import LPConfig
from formulation import LinearProgram
from scipy.sparse import csr_matrix
from solver import CuOptSolver

from common.evaluation import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem", type=Path)
    parser.add_argument("--solver-python", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stability", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    data = dict(np.load(args.problem))
    lp = LinearProgram(
        matrix=csr_matrix(
            (data["data"], data["indices"], data["indptr"]), shape=tuple(data["shape"])
        ),
        num_actions=int(data["num_actions"]),
        **{
            name: data[name]
            for name in ("objective", "row_lower", "row_upper", "lower", "upper")
        },
    )
    optimum = oracle(lp)
    reference = float(lp.objective @ optimum)
    outcomes = []
    configurations = [
        LPConfig(method=method, tolerance=tolerance, presolve=presolve)
        for method in ("barrier", "pdlp")
        for tolerance in (1e-6, 1e-7, 1e-8, 1e-9)
        for presolve in (True, False)
    ] + [
        LPConfig(
            method="barrier",
            tolerance=tolerance,
            cudss_deterministic=True,
            barrier_augmented=augmented,
        )
        for tolerance in (1e-6, 1e-9)
        for augmented in (-1, 1)
    ]
    trials = [(config, {}) for config in configurations]
    if args.stability:
        trials = [
            (
                LPConfig(
                    method="barrier",
                    tolerance=1e-6,
                    cudss_deterministic=True,
                    barrier_augmented=augmented,
                    presolve=presolve,
                    time_limit=5,
                ),
                extra,
            )
            for augmented, presolve, extra in (
                (-1, True, {}),
                (1, True, {}),
                (-1, True, {"barrier_iterative_refinement": 1}),
                (1, True, {"barrier_iterative_refinement": 1}),
                (
                    -1,
                    True,
                    {"barrier_iterative_refinement": 1, "barrier_step_scale": 0.9},
                ),
                (
                    1,
                    True,
                    {"barrier_iterative_refinement": 1, "barrier_step_scale": 0.9},
                ),
                (-1, False, {}),
                (1, True, {"folding": 0, "dualize": 0}),
            )
        ] + [
            (LPConfig(method="pdlp", tolerance=1e-6, time_limit=5), extra)
            for extra in ({}, {"per_constraint_residual": True})
        ]
    for config, extra in trials:
        solver = CuOptSolver(config, args.solver_python)
        solver.parameters.update(extra)
        try:
            for repeat in range(3):
                record = {
                    **config.model_dump(),
                    "extra_settings": extra,
                    "repeat": repeat,
                }
                try:
                    action, diagnostic = solver.solve(lp)
                    record.update(
                        diagnostic,
                        action=action.tolist(),
                        oracle_objective_difference=diagnostic["planning_objective"]
                        - reference,
                    )
                except Exception as exc:
                    record.update(error=repr(exc), solver_attempt=solver.last_attempt)
                outcomes.append(record)
                write_json(
                    args.output,
                    {
                        "oracle": "CPU HiGHS, validation only",
                        "oracle_objective": reference,
                        "oracle_primal_residual": lp.residuals(optimum),
                        "outcomes": outcomes,
                    },
                )
        finally:
            solver.close()


if __name__ == "__main__":
    main()
