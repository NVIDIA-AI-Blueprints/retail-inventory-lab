# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused mathematical and public-native sampler checks before GPU benchmarking."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from config import SolverTolerances, StochasticConfig
from fixtures import fixture, oracle
from formulation import Formulation
from inventory_lab.config import load_scenario_components
from inventory_lab.sim.policy_inputs import configured_policy_inputs
from inventory_lab.sim.state import SimState
from parent_config import LPConfig
from parent_formulation import Formulation as ParentFormulation
from parent_formulation import LinearProgram
from planning import PlanningSampler, ScenarioBank
from scipy.sparse import csr_matrix
from solver import accept_solution, audit_dual

from policy import StochasticLPPolicy


def _bank(
    demand: np.ndarray, delays: np.ndarray, probabilities: np.ndarray | None = None
) -> ScenarioBank:
    """Construct fixed paths for analytic tests, independent of native execution."""
    if probabilities is None:
        probabilities = np.full(len(demand), 1 / len(demand))
    return ScenarioBank(demand, delays, probabilities, "analytic-fixture")


def run_checks() -> dict[str, object]:
    """Exercise accepted mathematics plus substantive malformed-input rejections."""
    torch.set_num_threads(1)
    graph, state = fixture()
    economics = LPConfig(horizon=3)
    deterministic = ParentFormulation(graph, economics).build(state, 0)
    reference = oracle(deterministic)
    bank = _bank(np.full((2, 3, 1, 1), 5.0), np.ones((2, 3, 1), dtype=np.int64))
    checks = []
    certificate_fixture = LinearProgram(
        csr_matrix([[1.0]]),
        np.array([1.0]),
        np.array([1.0]),
        np.array([np.inf]),
        np.array([0.0]),
        np.array([np.inf]),
        1,
    )
    assert audit_dual(certificate_fixture, np.array([1.0]), np.array([1.0]))["passed"]
    assert not audit_dual(certificate_fixture, np.array([2.0]), np.array([1.0]))[
        "passed"
    ]
    assert not audit_dual(certificate_fixture, np.array([1.0]), np.array([-1.0]))[
        "passed"
    ]
    # Explicit accuracy configurations must affect validation; the default is
    # deliberately strict and must not silently restore the old 1e-4 contract.
    near = np.array([1.000001])
    configured = SolverTolerances(
        absolute_gap_tolerance=1e-6, relative_gap_tolerance=1e-6
    )
    assert audit_dual(certificate_fixture, near, np.array([1.0]), configured)["passed"]
    assert not audit_dual(certificate_fixture, near, np.array([1.0]))["passed"]
    checks.append(
        "independent dual audit rejects feasible but suboptimal and wrong-sign certificates"
    )
    for structure in ("O", "R"):
        config = StochasticConfig(structure=structure, economics=economics)
        problem = Formulation(graph, config).build(state, 0, bank)
        values = oracle(problem)
        np.testing.assert_allclose(
            problem.objective @ values, deterministic.objective @ reference, atol=1e-8
        )
        np.testing.assert_allclose(values[0], 5, atol=1e-8)
        accept_solution(problem, values, "Optimal")
        checks.append(
            f"{structure}: zero uncertainty collapses to parent, root cost counted once, lead-one arrival"
        )
    # Conflicting demand: holding=1, procurement=3, lost penalty=20.
    # Two equiprobable day-one demands 0 and 10 make the root uniquely 10.
    conflict = _bank(
        np.array([[[[0.0]], [[0.0]], [[0.0]]], [[[0.0]], [[10.0]], [[0.0]]]]),
        bank.delays,
    )
    objectives = {}
    for structure in ("O", "R"):
        config = StochasticConfig(structure=structure, economics=economics)
        problem = Formulation(graph, config).build(state, 0, conflict)
        solution = oracle(problem)
        np.testing.assert_allclose(solution[0], 10, atol=1e-8)
        objectives[structure] = float(problem.objective @ solution)
        duplicate = _bank(
            np.repeat(conflict.demand, 2, axis=0), np.repeat(conflict.delays, 2, axis=0)
        )
        duplicated = Formulation(graph, config).build(state, 0, duplicate)
        np.testing.assert_allclose(
            duplicated.objective @ oracle(duplicated), objectives[structure], atol=1e-8
        )
        permuted = _bank(conflict.demand[::-1], conflict.delays[::-1])
        permutation = Formulation(graph, config).build(state, 0, permuted)
        np.testing.assert_allclose(oracle(permutation)[0], solution[0], atol=1e-8)
    wait_and_see = 0.0
    for scenario in range(2):
        single = _bank(
            conflict.demand[scenario : scenario + 1],
            conflict.delays[scenario : scenario + 1],
        )
        problem = Formulation(graph, StochasticConfig(economics=economics)).build(
            state, 0, single
        )
        wait_and_see += float(problem.objective @ oracle(problem)) / 2
    assert wait_and_see <= objectives["R"] + 1e-8 <= objectives["O"] + 2e-8
    checks.append(
        "conflicting scenarios share one root; duplicate/permutation invariance; wait-and-see <= R <= O"
    )
    # Unequal weights must change the root to zero when shortage is sufficiently rare.
    rare = _bank(conflict.demand, conflict.delays, np.array([0.99, 0.01]))
    problem = Formulation(graph, StochasticConfig(economics=economics)).build(
        state, 0, rare
    )
    np.testing.assert_allclose(oracle(problem)[0], 0, atol=1e-8)
    checks.append("unequal probability weighting changes the analytic newsvendor root")
    for status in ("TimeLimit", "PrimalFeasible"):
        try:
            accept_solution(deterministic, reference, status)
        except ValueError:
            pass
        else:
            raise AssertionError("Nonoptimal action accepted")
    bad = reference.copy()
    bad[0] = np.nan
    try:
        accept_solution(deterministic, bad, "Optimal")
    except ValueError:
        pass
    else:
        raise AssertionError("Nonfinite action accepted")
    checks.append("nonoptimal and nonfinite solution rejection")
    components = load_scenario_components(
        "constrained_economic_sku_classes", device="cpu"
    )
    sampler = PlanningSampler(components)
    initial = SimState.zeros(
        2,
        components.graph,
        components.lead_time_module.L_max,
        "cpu",
        components.initial_inventory_template,
    )
    initial.policy_inputs = configured_policy_inputs(
        initial,
        components.demand_sampler,
        components.lead_time_module,
        components.cost_module,
    )
    sampler.validate_forecasts(initial, 0)
    global_rng = torch.random.get_rng_state().clone()
    first = sampler.sample(7393001, 0, 0, 4, 3)
    nested = sampler.sample(7393001, 0, 0, 8, 5)
    np.testing.assert_array_equal(first.demand, nested.demand[:4, :3])
    np.testing.assert_array_equal(first.delays, nested.delays[:4, :3])
    assert torch.equal(global_rng, torch.random.get_rng_state())
    repeated = PlanningSampler(components).sample(7393001, 0, 0, 4, 3)
    assert first.identity == repeated.identity
    different = sampler.sample(7393002, 0, 0, 4, 3)
    assert first.identity != different.identity
    original_forecast = initial.policy_inputs.demand_forecast.mu[0, 0, 0].clone()
    initial.policy_inputs.demand_forecast.mu[0, 0, 0] += 1
    try:
        sampler.validate_forecasts(initial, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("Changed forecast law accepted")
    finally:
        initial.policy_inputs.demand_forecast.mu[0, 0, 0] = original_forecast
    checks.append(
        "native independent planning RNG, nested N/H prefixes, reproducible bank, changed-forecast rejection"
    )
    # Keep native inputs and planning banks; stub only the GPU solver to check
    # batching and planning ordinals independently of numerical convergence.
    small = StochasticConfig(scenarios=2, economics=LPConfig(horizon=2))
    graph = components.graph
    for batch in (1, 2):
        state = SimState.zeros(
            batch,
            graph,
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
        with patch("policy.CuOptSolver") as factory:
            factory.return_value.solve.side_effect = lambda lp, method: (
                np.zeros(len(lp.objective)),
                {},
            )
            policy = StochasticLPPolicy(components, small, "unused")
            for day in (0, 1, 0):
                state.time_step.fill_(day)
                action = policy(state)
                assert action.shape == (batch, graph.num_actions)
                assert action.dtype == torch.float32
            assert [row["episode_ordinal"] for row in policy.records] == (
                list(range(batch)) * 2 + list(range(batch, 2 * batch))
            )
            assert (
                policy.records[0]["bank_identity"]
                != policy.records[-batch]["bank_identity"]
            )
            policy.close()
    checks.append(
        "one/two-environment batches with two planning paths and advancing episode ordinals"
    )
    constraints = {
        "capacity_pool_count": len(graph.capacity_pools.pool_daily_cap),
        "finite_supplier_caps": int(torch.isfinite(graph.supplier_out_cap).sum()),
        "positive_lane_minima": int((graph.edge_ship_bounds[:, 0] > 0).sum()),
        "finite_lane_maxima": int(torch.isfinite(graph.edge_ship_bounds[:, 1]).sum()),
        "supplier_infinite_stock": components.scenario.supplier.infinite_stock,
    }
    return {
        "passed": True,
        "checks": checks,
        "surrogate_information_bounds": {"wait_and_see": wait_and_see, **objectives},
        "planning_bank_identity": first.identity,
        "target_constraints": constraints,
        "distribution": sampler.distribution,
        "scope": "Focused CPU correctness; no native policy performance or cuOpt method selection",
    }


def main() -> None:
    """Write focused-check evidence to a new caller-selected output file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = run_checks()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps({k: v for k, v in result.items() if k != "distribution"}, indent=2)
    )


if __name__ == "__main__":
    main()
