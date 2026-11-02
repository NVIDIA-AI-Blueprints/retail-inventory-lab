# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Uncapped user-directed Barrier qualification on immutable stochastic LPs."""

import argparse
import datetime
import hashlib
import json
import resource
import signal
import time
from pathlib import Path

import numpy as np
import torch
from config import StochasticConfig
from inventory_lab.sim.costs import CostParameters
from inventory_lab.sim.forecast import ForecastMoments
from inventory_lab.sim.policy_inputs import PolicyInputs
from inventory_lab.sim.state import SimState
from parent_formulation import LinearProgram
from solver import CuOptSolver


def _write(path: Path, value: object) -> None:
    """Persist strict JSON atomically so killed attempts remain distinguishable."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _restore(snapshot: dict[str, object], components: object) -> SimState:
    """Restore only retained policy-visible causal state and forecast costs."""
    state = SimState.zeros(
        len(snapshot["inventory"]),
        components.graph,
        snapshot["pipeline"].shape[-1],
        "cpu",
    )
    for field in ("inventory", "pipeline", "time_step"):
        setattr(state, field, snapshot[field].clone())
    state.policy_inputs = PolicyInputs(
        ForecastMoments(snapshot["demand_mu"], snapshot["demand_sigma"]),
        ForecastMoments(snapshot["lead_mu"], snapshot["lead_sigma"]),
        CostParameters(**snapshot["costs"]),
    )
    return state


def _save_lp(path: Path, lp: LinearProgram) -> str:
    """Retain the exact sparse arrays supplied unchanged to every method."""
    np.savez(
        path,
        data=lp.matrix.data,
        indices=lp.matrix.indices,
        indptr=lp.matrix.indptr,
        shape=np.array(lp.matrix.shape),
        num_actions=np.array(lp.num_actions),
        **{
            name: getattr(lp, name)
            for name in ("objective", "row_lower", "row_upper", "lower", "upper")
        },
    )
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _case_specs() -> list[dict[str, object]]:
    """Predeclare six full 2,000-SKU cases; no selection on solver success."""
    return [
        {
            "name": "Oplus-startup-h28-n8",
            "structure": "O",
            "day": 0,
            "horizon": 28,
            "scenarios": 8,
            "buffer": True,
        },
        {
            "name": "Rplus-pipeline-h28-n8",
            "structure": "R",
            "day": 7,
            "horizon": 28,
            "scenarios": 8,
            "buffer": True,
        },
        {
            "name": "Oplus-normal-h28-n8",
            "structure": "O",
            "day": 60,
            "horizon": 28,
            "scenarios": 8,
            "buffer": True,
        },
        {
            "name": "Rplus-normal-h28-n8",
            "structure": "R",
            "day": 180,
            "horizon": 28,
            "scenarios": 8,
            "buffer": True,
        },
        {
            "name": "Ozero-horizon-h56-n8",
            "structure": "O",
            "day": 90,
            "horizon": 56,
            "scenarios": 8,
            "buffer": False,
        },
        {
            "name": "Rzero-scenarios-h28-n16",
            "structure": "R",
            "day": 300,
            "horizon": 28,
            "scenarios": 16,
            "buffer": False,
        },
    ]


def _cancel(signum: int, frame: object) -> None:
    """Cancel only at the campaign deadline or on an explicit termination."""
    raise TimeoutError("Campaign deadline or explicit cancellation")


def main() -> None:
    """Run an independently schedulable qualification cell without solve caps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", required=True, type=Path)
    parser.add_argument("--provenance", required=True, type=Path)
    parser.add_argument("--case-index", required=True, type=int, choices=range(6))
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--solver-python", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--deadline-utc", required=True)
    args = parser.parse_args()
    config = StochasticConfig.read(args.policy)
    if config.method != "barrier":
        raise ValueError("This qualification requires user-selected Barrier")
    deadline = datetime.datetime.fromisoformat(args.deadline_utc).timestamp()
    if deadline <= time.time():
        raise TimeoutError("Campaign already ended")
    signal.signal(signal.SIGALRM, _cancel)
    signal.signal(signal.SIGTERM, _cancel)
    signal.setitimer(signal.ITIMER_REAL, deadline - time.time())
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    historical = json.loads(args.provenance.read_text())
    case = historical["cases"][args.case_index]
    path = args.matrices / (case["name"] + ".npz")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != case["model_sha256"]:
        raise ValueError("Immutable benchmark matrix hash mismatch")
    report = {
        "case": case,
        "method": config.method,
        "deadline_utc": args.deadline_utc,
        "solver_time_limit": "infinity",
        "per_attempt_watchdog": None,
        "historical_attempts_excluded": True,
        "selection_basis": "user-directed",
        "effective_configuration": config.model_dump(),
        "attempts": [],
    }
    repeats = [-1, 0, 1] if args.case_index == 0 else [0, 1]
    for repeat in repeats:
        record = {
            "case": case["name"],
            "method": config.method,
            "repeat": repeat,
            "warmup": repeat == -1,
            "accepted": False,
            "completion": "running",
            "model_sha256": digest,
            "started_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        }
        report["attempts"].append(record)
        _write(args.output / "solver-benchmark.json", report)
        solver = None
        started = time.perf_counter()
        try:
            loaded = time.perf_counter()
            lp = LinearProgram.from_npz(path)
            record["immutable_load_seconds"] = time.perf_counter() - loaded
            solver = CuOptSolver(
                args.solver_python,
                tolerances=config.solver_tolerances,
                presolve=config.solver_presolve,
                crossover=config.solver_crossover,
            )
            record["runtime"] = solver.runtime
            solution, diagnostics = solver.solve(lp, config.method)
            record.update(diagnostics)
            root = solution[: lp.num_actions].astype(np.float32)
            np.save(args.output / f"root-{repeat}.npy", root)
            record["root_sha256"] = hashlib.sha256(root.tobytes()).hexdigest()
            record["completion"] = "completed"
            del solution, lp
        except (ValueError, RuntimeError, EOFError, OSError) as exc:
            if solver is not None:
                record.update(solver.last_attempt)
            record.update(accepted=False, error=repr(exc))
            record["completion"] = (
                "censored" if isinstance(exc, TimeoutError) else "failed"
            )
            if isinstance(exc, TimeoutError):
                raise
        finally:
            if solver is not None:
                solver.close()
            elapsed = time.perf_counter() - started
            record["process_end_to_end_seconds"] = elapsed
            # Charge identical original sampling/build time to every method;
            # additionally include immutable load, startup, IPC and validation.
            record["total_end_to_end_seconds"] = elapsed + case["build_seconds"]
            record["host_peak_rss_kib"] = resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss
            record["ended_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
            _write(args.output / "solver-benchmark.json", report)
            print(json.dumps(record, allow_nan=False), flush=True)
    signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    main()
