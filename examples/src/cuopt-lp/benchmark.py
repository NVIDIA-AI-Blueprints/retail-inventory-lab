# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure solver settings on identical saved causal decision states."""

import argparse
from pathlib import Path

import numpy as np
import torch
from config import LPConfig
from formulation import Formulation
from inventory_lab.config import DEFAULT_SCENARIO_ID, load_scenario_components
from inventory_lab.sim.costs import CostParameters
from inventory_lab.sim.forecast import ForecastMoments
from inventory_lab.sim.policy_inputs import PolicyInputs
from inventory_lab.sim.state import SimState
from solver import CuOptSolver

from common.evaluation import write_json


def restore(snapshot: dict, components) -> SimState:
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


def benchmark_configs(base: LPConfig, *, robustness: bool = False) -> list[LPConfig]:
    """Validate the full sweep; compare cold solves without recovery fallbacks."""
    settings = [
        {"method": method, "presolve": presolve}
        for method in ("pdlp", "barrier")
        for presolve in (True, False)
    ]
    if robustness:
        settings = [
            {
                "method": "barrier",
                "tolerance": tolerance,
                "cudss_deterministic": deterministic,
                "barrier_augmented": augmented,
            }
            for tolerance, deterministic, augmented in (
                (1e-6, False, -1),
                (1e-6, True, -1),
                (1e-9, True, -1),
                (1e-6, True, 1),
                (1e-9, True, 1),
            )
        ] + [{"method": "pdlp", "tolerance": 1e-6}]
    candidates = []
    for overrides in settings:
        candidate = {
            **base.model_dump(),
            "primal_dual_initialization": False,
            "recovery_method": "none",
            "pdlp_recovery_mode": None,
            "restart_worker_on_failure": False,
            **overrides,
        }
        if candidate["method"] == "pdlp":
            candidate["barrier_iteration_limit"] = None
        else:
            candidate["pdlp_mode"] = "default"
        candidates.append(LPConfig.model_validate(candidate))
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--solver-python", required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--robustness", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    components = load_scenario_components(DEFAULT_SCENARIO_ID, device="cpu")
    states = torch.load(args.states, weights_only=True)
    results = []
    base = LPConfig.read(args.policy) if args.policy else LPConfig()
    candidates = benchmark_configs(base, robustness=args.robustness)
    for index, config in enumerate(candidates):
        solver = CuOptSolver(config, args.solver_python)
        formulation = Formulation(components.graph, config)
        measurements = []
        for day, snapshot in states.items():
            state = restore(snapshot, components)
            lp = formulation.build(state, 0)
            for repeat in range(3):
                try:
                    action, diagnostics = solver.solve(lp)
                    measurements.append(
                        {
                            "day": day,
                            "repeat": repeat,
                            "action": action.tolist(),
                            **diagnostics,
                        }
                    )
                except Exception as exc:
                    measurements.append({"day": day, "error": repr(exc)})
                    break
        solver.close()
        results.append({"config": config.model_dump(), "measurements": measurements})
        write_json(args.output / f"settings-{index}.json", results[-1])
        valid = [r["solve_seconds"] for r in measurements if "error" not in r]
        print(
            config.model_dump(),
            "median_s",
            float(np.median(valid)) if valid else None,
            flush=True,
        )
    write_json(args.output / "results.json", results)


if __name__ == "__main__":
    main()
