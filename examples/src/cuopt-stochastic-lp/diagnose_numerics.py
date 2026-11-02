# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Discriminating Barrier/certificate diagnostics; never supplies policy actions."""

import argparse
import datetime
import hashlib
import json
import pickle
import signal
import time
from pathlib import Path

import numpy as np
import torch
from availability_reduction import eliminate_implied_availability
from benchmark import _cancel, _write
from blocking import column_skus, partition
from config import SolverTolerances, StochasticConfig
from fixed_reduction import eliminate_forced_bounds
from formulation import Formulation
from inventory_lab.config import load_scenario_components
from loss_elimination import eliminate_losses, loss_columns
from parent_config import LPConfig
from parent_formulation import LinearProgram
from permutation import group_skus
from primal_dual import primal_dual_gap
from reduction import eliminate_forced_zeros
from scaling import scale_variables
from scipy.sparse import csr_matrix
from solver import CuOptSolver, accept_solution, audit_dual


def raw_solve(worker, lp, parameters, offset=0.0, reduction=None):
    """Return full public certificates for independent diagnostics, not deployment."""
    started = time.perf_counter()
    submitted = reduction.reduced if reduction is not None else lp
    pickle.dump(
        {
            "parameters": parameters,
            "matrix": (
                submitted.matrix.data,
                submitted.matrix.indices,
                submitted.matrix.indptr,
            ),
            "objective": submitted.objective,
            "lower": submitted.lower,
            "upper": submitted.upper,
            "row_lower": submitted.row_lower,
            "row_upper": submitted.row_upper,
            "return_dual": True,
            "return_reduced_costs": True,
            "objective_offset": offset + getattr(reduction, "objective_constant", 0.0),
        },
        worker.writer,
        protocol=5,
    )
    worker.writer.flush()
    response = pickle.load(worker.reader)
    if "error" in response:
        raise RuntimeError(response["error"])
    x = response.pop("values")
    y = response.pop("dual_values")
    z = response.pop("reduced_costs")
    mapping_error = z - (submitted.objective - submitted.matrix.T @ y)
    submitted_primal_residuals = submitted.residuals(x)
    submitted_objective = float(submitted.objective @ x)
    if reduction is not None:
        x, y = reduction.lift(x, y)
    response.update(
        objective_offset=offset,
        submitted_objective=submitted_objective,
        submitted_primal_residuals=submitted_primal_residuals,
        original_objective=float(lp.objective @ x),
        elapsed_seconds=time.perf_counter() - started,
        reduced_cost_mapping_max_error=float(np.max(np.abs(mapping_error))),
        returned_stationarity_l2=float(np.linalg.norm(mapping_error)),
    )
    validation_started = time.perf_counter()
    response["audits"] = {
        str(t): audit_dual(
            lp, x, y, SolverTolerances(**{k: t for k in SolverTolerances.model_fields})
        )
        for t in (1e-4, 1e-7, 1e-8)
    }
    try:
        cleaned, checks = accept_solution(lp, x, response["status"])
        response["primal_checks"] = checks
        response["postcleanup_audit_1e7"] = audit_dual(
            lp,
            cleaned,
            y,
            SolverTolerances(**{k: 1e-7 for k in SolverTolerances.model_fields}),
        )
    except ValueError as exc:
        response["primal_error"] = str(exc)
    response["validation_seconds"] = time.perf_counter() - validation_started
    response["validated_elapsed_seconds"] = time.perf_counter() - started
    return x, y, z, response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--case-index", type=int, default=0)
    parser.add_argument("--block-size", type=int, default=0)
    parser.add_argument("--augmented", type=int, choices=[-1, 0, 1], default=0)
    parser.add_argument("--ordering", type=int, choices=[-1, 0, 1], default=1)
    parser.add_argument("--reduce-zero", action="store_true")
    parser.add_argument("--reduce-fixed", action="store_true")
    parser.add_argument("--variable-scale", type=float, default=1.0)
    parser.add_argument("--eliminate-losses", action="store_true")
    parser.add_argument("--implied-availability", action="store_true")
    parser.add_argument("--primal-dual-gap", action="store_true")
    parser.add_argument("--group-skus", action="store_true")
    parser.add_argument("--dualize", type=int, choices=[-1, 0, 1], default=0)
    parser.add_argument("--presolve", type=int, choices=[0, 1, 2], default=0)
    parser.add_argument("--center", action="store_true")
    parser.add_argument("--offset-from")
    parser.add_argument("--crossover", action="store_true")
    parser.add_argument("--midpoint", action="store_true")
    parser.add_argument("--adaptive-regularization", type=int, default=-1)
    parser.add_argument("--recovery-dual-tolerance", type=float, default=1e-8)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--step-scale", type=float, default=0.9)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--solver-python", required=True)
    parser.add_argument("--deadline-utc", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    remaining = (
        datetime.datetime.fromisoformat(args.deadline_utc).timestamp() - time.time()
    )
    if remaining <= 0:
        raise TimeoutError("Campaign ended")
    signal.signal(signal.SIGALRM, _cancel)
    signal.signal(signal.SIGTERM, _cancel)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "hypothesis": vars(args)
        | {
            "output": str(args.output),
            "matrices": str(args.matrices),
            "provenance": str(args.provenance),
        },
        "attempts": [],
    }
    if args.tiny:
        # All row senses, finite variable bounds, free variables, and nonzero lower bounds.
        lp = LinearProgram(
            csr_matrix(np.eye(5)[:4]),
            np.array([1.0, -2.0, 3.0, 4.0, -5.0]),
            np.array([2.0, -np.inf, 4.0, -3.0]),
            np.array([np.inf, 3.0, 4.0, 2.0]),
            np.array([0.0, 0.0, -np.inf, -np.inf, 1.0]),
            np.array([np.inf, np.inf, np.inf, np.inf, 6.0]),
            2,
        )
        report["analytic_objective"] = -34.0
    else:
        case = json.loads(args.provenance.read_text())["cases"][args.case_index]
        path = args.matrices / (case["name"] + ".npz")
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        assert digest == case["model_sha256"]
        lp = LinearProgram.from_npz(path)
        report.update(
            case=case["name"], model_sha256=digest, bank_identity=case["bank_identity"]
        )
        if (
            args.block_size
            or args.group_skus
            or args.eliminate_losses
            or args.implied_availability
        ):
            c = dict(case["config"])
            c["economics"] = {
                k: v for k, v in c["economics"].items() if k in LPConfig.model_fields
            }
            config = StochasticConfig.model_validate(c)
            components = load_scenario_components(
                "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
            )
            model = Formulation(components.graph, config)
            skus = column_skus(model)
            losses = loss_columns(model)
            if args.block_size:
                columns, lp = next(partition(lp, skus, args.block_size))
                skus = skus[columns]
                losses = np.flatnonzero(np.isin(columns, losses))
                report["first_block_columns_sha256"] = hashlib.sha256(
                    columns.tobytes()
                ).hexdigest()
    parameters = {
        "method": 3,
        "time_limit": float("inf"),
        "presolve": args.presolve,
        "crossover": args.crossover,
        "barrier_step_scale": args.step_scale,
        "barrier_adaptive_regularization": args.adaptive_regularization,
        "augmented": args.augmented,
        "ordering": args.ordering,
        "dualize": args.dualize,
        "num_cpu_threads": args.cpu_threads,
        "cudss_deterministic": True,
        "log_to_console": True,
    }
    parameters.update({k: 1e-8 for k in SolverTolerances.model_fields})
    parameters["relative_dual_tolerance"] = args.recovery_dual_tolerance
    worker = None
    reduction = None
    if args.reduce_zero or args.reduce_fixed:
        started = time.perf_counter()
        reduction = (
            eliminate_forced_bounds if args.reduce_fixed else eliminate_forced_zeros
        )(lp)
        report["zero_reduction"] = {
            "seconds": time.perf_counter() - started,
            "original_shape": lp.matrix.shape,
            "reduced_shape": reduction.reduced.matrix.shape,
            "rounds": len(reduction.implications),
            "objective_constant": getattr(reduction, "objective_constant", 0.0),
        }
    if args.group_skus:
        if args.reduce_zero or args.reduce_fixed or args.tiny:
            raise ValueError(
                "Isolate permutation from zero reduction in this diagnostic"
            )
        started = time.perf_counter()
        reduction = group_skus(lp, skus)
        report["sku_permutation_seconds"] = time.perf_counter() - started
    if args.variable_scale != 1:
        if reduction is not None:
            raise ValueError("Isolate scaling in this diagnostic")
        reduction = scale_variables(lp, args.variable_scale)
    if args.eliminate_losses:
        if reduction is not None:
            raise ValueError("Isolate loss elimination in this diagnostic")
        started = time.perf_counter()
        reduction = eliminate_losses(lp, losses)
        report["loss_elimination"] = {
            "seconds": time.perf_counter() - started,
            "original_shape": lp.matrix.shape,
            "reduced_shape": reduction.reduced.matrix.shape,
            "objective_constant": reduction.objective_constant,
        }
    if args.implied_availability:
        if reduction is not None or args.block_size:
            raise ValueError(
                "Availability identity proof uses the complete original LP"
            )
        started = time.perf_counter()
        reduction = eliminate_implied_availability(lp, model)
        report["availability_reduction"] = {
            "seconds": time.perf_counter() - started,
            "original_shape": lp.matrix.shape,
            "reduced_shape": reduction.reduced.matrix.shape,
            "removed_rows": len(reduction.removed),
        }
    if args.primal_dual_gap:
        if reduction is not None or args.center:
            raise ValueError("Gap formulation has a known zero optimum; isolate it")
        started = time.perf_counter()
        reduction = primal_dual_gap(lp)
        report["primal_dual_reformulation"] = {
            "seconds": time.perf_counter() - started,
            "original_shape": lp.matrix.shape,
            "reformulated_shape": reduction.reduced.matrix.shape,
            "optimal_gap_objective": 0,
        }
    try:
        worker = CuOptSolver(args.solver_python)
        report["runtime"] = worker.runtime
        offset = 0.0
        if args.offset_from:
            prior = json.loads(Path(args.offset_from).read_text())
            if (
                prior["model_sha256"] != report["model_sha256"]
                or prior["bank_identity"] != report["bank_identity"]
            ):
                raise ValueError("Recovery objective center has mismatched LP identity")
            prior_attempt = prior["attempts"][-1]
            certificate = prior_attempt["audits"]["1e-07"]
            if prior_attempt["status"] != "Optimal" or "primal_error" in prior_attempt:
                raise ValueError(
                    "Recovery center requires a finite primal-feasible first attempt"
                )
            offset = -0.5 * (
                certificate["reconstructed_primal"] + certificate["reconstructed_dual"]
            )
            report["same_model_recovery"] = {
                "source": args.offset_from,
                "constant_objective_offset": offset,
            }
        for iteration in range(2 if args.center else 1):
            x, y, z, record = raw_solve(worker, lp, parameters, offset, reduction)
            report["attempts"].append(record)
            if args.tiny:
                record.update(
                    primal=x.tolist(), dual=y.tolist(), reduced_costs=z.tolist()
                )
            np.save(args.output / f"root-{iteration}.npy", x[: lp.num_actions])
            _write(args.output / "diagnostic.json", report)
            if record["status"] != "Optimal":
                break
            offset = -float(lp.objective @ x)
            if args.midpoint:
                certificate = record["audits"]["1e-07"]
                if certificate["maximum_unbounded_dual_violation"] > 1e-12:
                    raise ValueError("Cannot center a non-dual-feasible interval")
                offset = -0.5 * (
                    certificate["reconstructed_primal"]
                    + certificate["reconstructed_dual"]
                )
    except Exception as exc:
        report["error"] = repr(exc)
    finally:
        if worker:
            worker.close()
        report["ended_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
        _write(args.output / "diagnostic.json", report)


if __name__ == "__main__":
    main()
