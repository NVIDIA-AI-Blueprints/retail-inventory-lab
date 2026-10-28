# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cross-check actual GPU cuOpt solves against analytic and CPU LP references."""

import argparse
from pathlib import Path

import numpy as np
from check import fixture, oracle
from config import LPConfig
from formulation import Formulation
from inventory_lab.config import load_scenario_components
from inventory_lab.sim.policy_inputs import configured_policy_inputs
from inventory_lab.sim.state import SimState
from solver import CuOptSolver

from common.evaluation import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver-python", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--require-recovery", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    config = LPConfig.read(args.policy) if args.policy else LPConfig()
    solver = CuOptSolver(config, args.solver_python)
    graph, state = fixture()
    tiny = Formulation(graph, LPConfig(horizon=3)).build(state, 0)
    rows = []
    for _ in range(3):
        action, diagnostic = solver.solve(tiny)
        np.testing.assert_allclose(action, [5], rtol=1e-4, atol=1e-4)
        assert abs(diagnostic["planning_objective"] - 130) < 0.01
        rows.append(diagnostic)
    components = load_scenario_components(
        "baseline", catalog_root="configs/scenarios", device="cpu"
    )
    state = SimState.zeros(
        2,
        components.graph,
        components.lead_time_module.L_max,
        "cpu",
        components.initial_inventory_template,
    )
    state.policy_inputs = configured_policy_inputs(
        state,
        components.demand_sampler,
        components.lead_time_module,
        components.cost_module,
    )
    lp = Formulation(components.graph, config).build(state, 0)
    expected = oracle(lp)
    actions = []
    for _ in range(3):
        action, diagnostic = solver.solve(lp)
        assert abs(
            diagnostic["planning_objective"] - lp.objective @ expected
        ) < 1e-4 * max(1, abs(lp.objective @ expected))
        actions.append(action)
        rows.append(diagnostic)
    np.testing.assert_allclose(actions[0], actions[1], rtol=1e-4, atol=1e-3)
    # The policy formulation never reads realized costs/demand/losses or done flags.
    state.demand.fill_(float("nan"))
    state.lost_sales.fill_(float("nan"))
    state.costs.fill_(float("nan"))
    state.done.fill_(True)
    unchanged = Formulation(components.graph, config).build(state, 0)
    np.testing.assert_array_equal(lp.objective, unchanged.objective)
    np.testing.assert_array_equal(lp.row_upper, unchanged.row_upper)
    if args.require_recovery and not any(
        len(row["solver_attempts"]) > 1 for row in rows
    ):
        raise AssertionError("The requested GPU recovery path was not exercised")
    write_json(
        args.output,
        {
            "runtime": solver.runtime,
            "settings": solver.parameters,
            "recovery_settings": solver.recovery_parameters,
            "dimensions": list(lp.matrix.shape),
            "nonzeros": lp.matrix.nnz,
            "baseline_highs_objective": float(lp.objective @ expected),
            "baseline_first_action": actions[0].tolist(),
            "repeated_action_max_difference": float(
                np.max(np.abs(actions[0] - actions[1]))
            ),
            "causal_field_exclusion": True,
            "solves": rows,
        },
    )
    solver.close()
    print("GPU numerical checks passed", flush=True)


if __name__ == "__main__":
    main()
