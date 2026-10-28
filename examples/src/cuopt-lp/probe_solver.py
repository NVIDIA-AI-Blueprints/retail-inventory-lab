# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test exact cuOpt numerical settings on an immutable retained LP failure."""

import argparse
import time
from pathlib import Path

from config import LPConfig
from formulation import LinearProgram
from solver import CuOptSolver

from common.evaluation import write_json


def main() -> None:
    """Keep failures and accepted solves under the same primal acceptance contract."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem", type=Path)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--solver-python", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force-recovery", action="store_true")
    parser.add_argument("--force-worker-exit", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    config = LPConfig.read(args.policy)
    problem = LinearProgram.from_npz(args.problem)
    solver = CuOptSolver(config, args.solver_python)
    primary_parameters = solver.parameters.copy()
    if args.force_recovery:
        if solver.recovery_parameters is None:
            raise ValueError("A configured recovery solver is required")
        solver.parameters["iteration_limit"] = 1
    if args.force_worker_exit:
        if not config.restart_worker_on_failure:
            raise ValueError("A configured worker recovery is required")
        solver.process.kill()
        solver.process.wait()
    report = {
        "forced_worker_exit": args.force_worker_exit,
        "forced_iteration_limit": args.force_recovery,
        "config": config.model_dump(),
        "runtime": solver.runtime,
        "parameters": solver.parameters,
        "recovery_parameters": solver.recovery_parameters,
    }
    started = time.perf_counter()
    try:
        action, diagnostic = solver.solve(problem)
        if args.force_recovery and len(diagnostic["solver_attempts"]) < 2:
            raise AssertionError("The forced recovery did not execute")
        if args.force_worker_exit and not diagnostic["solver_attempts"][0].get(
            "worker_restarted", False
        ):
            raise AssertionError("The forced worker failure did not recover")
        report.update(diagnostic, positive_lines=int((action > 0).sum()))
        if args.force_recovery or args.force_worker_exit:
            solver.parameters = primary_parameters
            _, primary = solver.solve(problem)
            if len(primary["solver_attempts"]) != 1:
                raise AssertionError("Primary solve did not recover its own settings")
            report["post_recovery_primary"] = {
                key: primary[key]
                for key in ("status", "primal_absolute", "solver_attempts")
            }
    except Exception as exc:
        report.update(error=repr(exc), last_attempt=solver.last_attempt)
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        write_json(args.output, report)
        solver.close()


if __name__ == "__main__":
    main()
