# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-target numerical diagnostic for exact blocking and external dual gaps."""

import argparse
import datetime
import hashlib
import json
import signal
import time
from pathlib import Path

import numpy as np
import torch
from benchmark import _cancel, _restore, _write
from blocking import assemble, column_skus, partition
from config import StochasticConfig
from formulation import Formulation
from inventory_lab.config import load_scenario_components
from inventory_lab.sim.transition import step
from parent_config import LPConfig
from parent_formulation import LinearProgram
from solver import CuOptSolver, accept_solution


def main() -> None:
    """Audit unchanged target matrices before considering any deployment change."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", required=True, type=Path)
    parser.add_argument("--provenance", required=True, type=Path)
    parser.add_argument("--states", required=True, type=Path)
    parser.add_argument("--case-index", type=int, required=True)
    parser.add_argument("--block-size", type=int, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--solver-python", required=True)
    parser.add_argument("--deadline-utc", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crossover", action="store_true")
    parser.add_argument("--presolve", type=int, choices=[0, 1, 2], default=2)
    args = parser.parse_args()
    numerical_config = StochasticConfig.read(args.policy)
    if numerical_config.method != "barrier":
        raise ValueError("This diagnostic requires user-directed Barrier")
    remaining = (
        datetime.datetime.fromisoformat(args.deadline_utc).timestamp() - time.time()
    )
    if remaining <= 0:
        raise TimeoutError("Campaign ended")
    signal.signal(signal.SIGALRM, _cancel)
    signal.signal(signal.SIGTERM, _cancel)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    torch.set_num_threads(1)
    args.output.mkdir(exist_ok=False, parents=True)
    case = json.loads(args.provenance.read_text())["cases"][args.case_index]
    historical_config = dict(case["config"])
    # Immutable provenance includes historical solver fields. Only economics
    # define these arrays; numerical settings come from the explicit new policy.
    historical_config["economics"] = {
        key: value
        for key, value in historical_config["economics"].items()
        if key in LPConfig.model_fields
    }
    config = StochasticConfig.model_validate(historical_config)
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    model = Formulation(components.graph, config)
    path = args.matrices / (case["name"] + ".npz")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert digest == case["model_sha256"]
    lp = LinearProgram.from_npz(path)
    report = {
        "case": case["name"],
        "model_sha256": digest,
        "bank_identity": case["bank_identity"],
        "bank_resampled": False,
        "method": numerical_config.method,
        "numerical_configuration": numerical_config.model_dump(),
        "block_size": args.block_size,
        "blocks": [],
        "completed": False,
        "deployable": False,
    }
    _write(args.output / "diagnostic.json", report)
    solver = None
    started = time.perf_counter()
    try:
        solver = CuOptSolver(
            args.solver_python,
            crossover=args.crossover,
            presolve=args.presolve,
            tolerances=numerical_config.solver_tolerances,
        )
        pieces = []
        for columns, block in partition(lp, column_skus(model), args.block_size):
            try:
                values, diagnostics = solver.solve(block, numerical_config.method)
            except (ValueError, RuntimeError, EOFError, OSError):
                report["blocks"].append(solver.last_attempt)
                raise
            report["blocks"].append(diagnostics)
            pieces.append((columns, values))
            _write(args.output / "diagnostic.json", report)
        values = assemble(lp, pieces)
        cleaned, checks = accept_solution(lp, values, "Optimal")
        report["whole_lp_checks"] = checks
        root = cleaned[: lp.num_actions].astype(np.float32)
        np.save(args.output / "root.npy", root)
        report["root_sha256"] = hashlib.sha256(root.tobytes()).hexdigest()
        snapshots = torch.load(args.states, weights_only=True)
        state = _restore(snapshots[case["day"]], components)
        # This is a new isolated native transition, not an evaluator future draw.
        action = torch.from_numpy(root).repeat(2, 1)
        step(
            state,
            action,
            components.graph,
            components.demand_sampler,
            components.lead_time_module,
            episode_length=425,
            cost_module=components.cost_module,
            generator=torch.Generator().manual_seed(7394990),
        )
        torch.save(
            {
                name: getattr(state, name)
                for name in (
                    "inventory",
                    "pipeline",
                    "demand",
                    "lost_sales",
                    "costs",
                    "realized_shipments",
                )
            },
            args.output / "native-transition.pt",
        )
        report["completed"] = True
    except (ValueError, RuntimeError, EOFError, OSError) as exc:
        report["error"] = repr(exc)
    finally:
        if solver is not None:
            solver.close()
        report["total_seconds"] = time.perf_counter() - started
        report["ended_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
        _write(args.output / "diagnostic.json", report)
    signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    main()
