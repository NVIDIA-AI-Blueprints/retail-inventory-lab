# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Analytic LP checks with SciPy as a validation oracle, plus native timing checks."""

import argparse
import copy
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from benchmark import benchmark_configs
from config import LPConfig
from formulation import Formulation, LinearProgram
from inventory_lab.config import DEFAULT_SCENARIO_ID, load_scenario_components
from inventory_lab.graph.types import CapacityPools
from inventory_lab.sim.costs import CostParameters
from inventory_lab.sim.forecast import ForecastMoments
from inventory_lab.sim.policy_inputs import PolicyInputs, configured_policy_inputs
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack
from solver import CuOptSolver, accept_solution

from common.evaluation import write_json
from policy import RollingLPPolicy, export_bundle


def fixture(destinations: int = 1, skus: int = 1):
    """Tiny graph fixture, with native graph/state types and infinite supplier."""
    components = load_scenario_components(DEFAULT_SCENARIO_ID, device="cpu")
    graph = copy.deepcopy(components.graph)
    graph.num_nodes = destinations + 1
    graph.num_edges = destinations
    graph.num_skus = skus
    graph.num_actions = destinations * skus
    graph.supplier_mask = torch.tensor([True] + [False] * destinations)
    graph.retailer_mask = ~graph.supplier_mask
    graph.retailer_indices = torch.arange(1, destinations + 1)
    graph.edge_src = torch.zeros(destinations, dtype=torch.int64)
    graph.edge_dst = torch.arange(1, destinations + 1)
    graph.action_edge = torch.arange(destinations).repeat_interleave(skus)
    graph.action_sku = torch.arange(skus).repeat(destinations)
    graph.edge_sku_mask = torch.ones(destinations, skus, dtype=torch.bool)
    graph.edge_sku_mask_f32 = graph.edge_sku_mask.float()
    graph.edge_ship_bounds = torch.tensor([[0.0, float("inf")]] * destinations)
    graph.supplier_out_cap = torch.full((destinations + 1,), float("inf"))
    graph.has_finite_supplier_cap = False
    graph.capacity_pools = CapacityPools(
        edge_pool_idx=torch.full((destinations,), -1, dtype=torch.int64),
        pool_daily_cap=torch.empty(0),
        pool_bucket_daily_caps=torch.empty(0, 0),
        bucket_day_boundaries=torch.empty(0, dtype=torch.int64),
        pool_edge_coeff=torch.zeros(destinations),
        cycle_length=0,
    )
    state = SimState.zeros(1, graph, 4, "cpu")
    state.inventory[:, 0] = 1e9
    state.policy_inputs = PolicyInputs(
        demand_forecast=ForecastMoments(
            torch.full((1, destinations, skus), 5.0), torch.zeros(1, destinations, skus)
        ),
        lead_time_forecast=ForecastMoments(
            torch.ones(1, destinations), torch.zeros(1, destinations)
        ),
        costs=CostParameters(
            holding=torch.full((destinations + 1, skus), 1.0),
            lost_sales_penalty=torch.full((destinations, skus), 20.0),
            fixed_order=torch.full((destinations,), 100.0),
            variable_order=torch.full((destinations, skus), 2.0),
            shipping=torch.full((destinations, skus), 1.0),
        ),
    )
    return graph, state


def oracle(lp: LinearProgram) -> np.ndarray:
    equal = lp.row_lower == lp.row_upper
    upper = (~equal) & np.isfinite(lp.row_upper)
    lower = (~equal) & np.isfinite(lp.row_lower)
    result = linprog(
        lp.objective,
        A_eq=lp.matrix[equal],
        b_eq=lp.row_upper[equal],
        A_ub=vstack((lp.matrix[upper], -lp.matrix[lower])),
        b_ub=np.concatenate((lp.row_upper[upper], -lp.row_lower[lower])),
        bounds=np.column_stack((lp.lower, lp.upper)),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)
    assert lp.residuals(result.x)[0] < 1e-7
    return result.x


def check_initialization() -> None:
    """Initialization must respect environment, day and acceptance boundaries."""
    graph, state = fixture()
    config = LPConfig(
        horizon=3, primal_dual_initialization=True, pdlp_recovery_mode="Fast1"
    )
    problem = Formulation(graph, config).build(state, 0)
    values = oracle(problem)

    class RecordedSolver(CuOptSolver):
        def __init__(self):
            self.config = config
            self.initial_solutions = {}
            self.parameters = {"method": 1}
            self.recovery_parameters = {"method": 1}
            self.received = []
            self.statuses = []
            self.bad_dual = False
            self.restarts = 0
            self.process = SimpleNamespace(wait=lambda timeout: -9, poll=lambda: -9)

        def _restart_worker(self):
            self.restarts += 1

        def request(self, lp, parameters, initial_solution=None):
            self.received.append(initial_solution)
            status = self.statuses.pop(0) if self.statuses else "Optimal"
            if isinstance(status, Exception):
                raise status
            dual = np.zeros(len(lp.row_lower))
            if self.bad_dual:
                dual[0] = np.nan
            return {
                "values": values.copy(),
                "dual_values": dual,
                "status": status,
                "initialization_used": initial_solution is not None,
                **{
                    field: 0.0
                    for field in (
                        "adapter_input_seconds",
                        "solve_seconds",
                        "adapter_output_seconds",
                        "ipc_seconds",
                    )
                },
            }

    solver = RecordedSolver()
    for key in (0, 1):
        solver.solve(problem, state_key=key, day=0)
        assert solver.received[-1] is None
    own_primal = solver.initial_solutions[0][1]
    other_primal = solver.initial_solutions[1][1]
    solver.solve(problem, state_key=0, day=1)
    assert solver.received[-1][0] is own_primal
    assert solver.initial_solutions[1][1] is other_primal
    for day in (1, 3):
        solver.solve(problem, state_key=0, day=day)
        assert solver.received[-1] is None  # Repeated/reset or skipped day.
    solver.statuses = ["TimeLimit", "Optimal"]
    solver.solve(problem, state_key=0, day=4)
    assert solver.received[-2] is not None and solver.received[-1] is None
    solver.statuses = ["TimeLimit", "TimeLimit"]
    try:
        solver.solve(problem, state_key=0, day=5)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Two rejected attempts produced an action")
    assert 0 not in solver.initial_solutions
    solver.bad_dual = True
    solver.solve(problem, state_key=0, day=6)
    assert 0 not in solver.initial_solutions
    solver.bad_dual = False
    solver.initial_solutions[0] = (6, values.copy(), np.zeros(1))
    solver.solve(problem, state_key=0, day=7)
    assert solver.received[-1] is None  # Changed row dimensions cannot reuse a seed.
    solver.config = config.model_copy(update={"restart_worker_on_failure": True})
    solver.statuses = [EOFError("injected worker loss"), "Optimal"]
    _, result = solver.solve(problem, state_key=0, day=8)
    assert solver.restarts == 1 and solver.received[-1] is None
    assert result["solver_attempts"][0]["worker_restarted"]
    solver.statuses = [EOFError("first"), EOFError("second")]
    try:
        solver.solve(problem, state_key=0, day=9)
    except EOFError:
        pass
    else:
        raise AssertionError("Repeated worker failures produced an action")
    assert solver.restarts == 2 and len(solver.last_attempt["attempts"]) == 2
    assert 0 not in solver.initial_solutions


def run_checks() -> dict:
    config = LPConfig(horizon=3)
    checks = []
    for policy_name in ("cuopt_lp.yaml", "cuopt_lp_barrier.yaml"):
        base = LPConfig.read(
            Path(__file__).resolve().parents[2] / "configs/policies" / policy_name
        )
        for robustness, expected_count in ((False, 4), (True, 6)):
            candidates = benchmark_configs(base, robustness=robustness)
            assert len(candidates) == expected_count
            assert {candidate.method for candidate in candidates} == {"pdlp", "barrier"}
            for candidate in candidates:
                assert candidate.horizon == base.horizon
                assert candidate.review_rule == base.review_rule
                assert not candidate.primal_dual_initialization
                assert candidate.recovery_method == "none"
                assert candidate.pdlp_recovery_mode is None
                assert not candidate.restart_worker_on_failure
    checks.append(
        "both packaged policies produce valid cold-solve benchmark and robustness sweeps"
    )

    check_initialization()
    checks.append(
        "primal/dual initialization isolates environment state, resets across discontinuous days, discards rejected/nonfinite seeds, and uses cold recovery"
    )
    checks.append(
        "worker transport recovery is bounded to one configured cold retry, retains rejected attempts, and fails closed on a second worker failure"
    )
    graph, state = fixture()
    state.policy_inputs.demand_forecast.mu.zero_()
    lp = Formulation(graph, config).build(state, 0)
    solution = oracle(lp)
    assert np.array_equal(solution, np.zeros_like(solution))
    checks.append("zero demand: zero orders, inventory, losses and objective")

    graph, state = fixture()
    formulation = Formulation(graph, config)
    reference = formulation.build(state, 0)
    state.inventory[0, 1, 0] = -(2**-19)
    state.pipeline[0, 0, 0, 0] = -(2**-18)
    inventory_before = state.inventory.clone()
    pipeline_before = state.pipeline.clone()
    corrected = formulation.build(state, 0)
    np.testing.assert_array_equal(corrected.row_lower, reference.row_lower)
    np.testing.assert_array_equal(corrected.row_upper, reference.row_upper)
    np.testing.assert_array_equal(oracle(corrected), oracle(reference))
    assert corrected.observation_roundoff["inventory"]["maximum"] == 2**-19
    assert corrected.observation_roundoff["pipeline"]["maximum"] == 2**-18
    assert torch.equal(state.inventory, inventory_before)
    assert torch.equal(state.pipeline, pipeline_before)
    for field in ("inventory", "pipeline"):
        bad = copy.deepcopy(state)
        getattr(bad, field).fill_(-2 * config.negative_tolerance)
        try:
            formulation.build(bad, 0)
        except ValueError:
            pass
        else:
            raise AssertionError("Materially negative observed resources accepted")
    checks.append(
        "tolerated negative float32 stock/pipeline noise yields the zero-resource LP without mutating native state; material negatives remain rejected"
    )

    graph, state = fixture()
    formulation = Formulation(graph, config)
    lp = formulation.build(state, 0)
    solution = oracle(lp)
    np.testing.assert_allclose(solution[:3], [5, 5, 0])
    np.testing.assert_allclose(solution[formulation.u_offset :], [5, 0, 0])
    assert abs(lp.objective @ solution - 130) < 1e-7
    assert np.all(lp.objective[:3] == 3)  # Fixed activation charge is excluded.
    checks.append(
        "delayed replenishment: day-zero demand lost, unique first-day request 5, objective 130"
    )
    safety_graph, safety_state = fixture()
    safety_state.policy_inputs.lead_time_forecast.sigma.fill_(1)
    safety = Formulation(safety_graph, LPConfig(horizon=3, retailer_safety_z=1))
    safe_solution = oracle(safety.build(safety_state, 0))
    np.testing.assert_allclose(safe_solution[:3], [10, 5, 0])
    np.testing.assert_allclose(
        safe_solution[safety.i_offset : safety.u_offset], [0, 5, 5]
    )
    np.testing.assert_allclose(safe_solution[safety.v_offset :], [5, 0, 0])
    checks.append(
        "soft forecast safety target is linear, feasible at startup, and adds stock through LP shipments"
    )
    review_graph, review_state = fixture()
    review = Formulation(
        review_graph, LPConfig(horizon=4, review_period=3, review_strength=1)
    )
    reviewed = oracle(review.build(review_state, 0))
    np.testing.assert_allclose(reviewed[:4], [15, 0, 0, 0])
    review_state.time_step.fill_(1)
    review_state.policy_inputs.costs.lost_sales_penalty.fill_(50)
    urgent = oracle(review.build(review_state, 0))
    assert urgent[0] > 0
    checks.append(
        "linear calendar surcharge induces planned consolidation while still allowing urgent off-cycle orders"
    )
    rare_graph, rare_state = fixture()
    rare_state.policy_inputs.demand_forecast.mu.fill_(0.1)
    rare_state.policy_inputs.costs.fixed_order.fill_(0.4)
    rare_state.policy_inputs.costs.holding.fill_(0.6)
    rare_config = LPConfig(horizon=4, review_period=3, review_strength=1)
    default_rare = Formulation(rare_graph, rare_config).build(rare_state, 0)
    priced_rare = Formulation(
        rare_graph, rare_config.model_copy(update={"review_throughput_floor": 0.1})
    ).build(rare_state, 0)
    # The default linear price is too small to pay for one extra day of holding.
    # Pricing against 0.1 units/day makes a continuous 0.3-unit batch preferable.
    np.testing.assert_allclose(oracle(default_rare)[:4], [0.1, 0.1, 0.1, 0])
    np.testing.assert_allclose(oracle(priced_rare)[:4], [0.3, 0, 0, 0])
    np.testing.assert_array_equal(default_rare.row_lower, priced_rare.row_lower)
    np.testing.assert_array_equal(default_rare.row_upper, priced_rare.row_upper)
    assert (default_rare.matrix != priced_rare.matrix).nnz == 0
    rare_state.policy_inputs.demand_forecast.mu.zero_()
    empty_rare = Formulation(
        rare_graph, rare_config.model_copy(update={"review_throughput_floor": 0.1})
    ).build(rare_state, 0)
    assert np.isfinite(empty_rare.objective).all()
    assert not oracle(empty_rare).any()
    for invalid_floor in (0, -0.1):
        try:
            LPConfig(review_throughput_floor=invalid_floor)
        except ValueError:
            pass
        else:
            raise AssertionError("Nonpositive review throughput floor accepted")
    checks.append(
        "low-throughput review pricing changes only the linear objective, induces a continuous 0.3-unit batch instead of daily 0.1-unit orders, and remains finite at zero demand"
    )
    eoq_graph, eoq_state = fixture()
    eoq = Formulation(
        eoq_graph,
        LPConfig(horizon=8, review_period=8, review_strength=1, review_rule="eoq"),
    )
    eoq_solution = oracle(eoq.build(eoq_state, 0))
    np.testing.assert_allclose(eoq_solution[[0, 6]], [30, 5])
    checks.append(
        "forecast/cost-derived EOQ review period is six days in the analytic case; shipment decisions remain continuous LP variables"
    )
    window_graph, window_state = fixture()
    window_state.policy_inputs.demand_forecast.sigma.fill_(2)
    window = Formulation(
        window_graph,
        LPConfig(
            horizon=4,
            retailer_safety_z=1,
            safety_penalty=10,
            safety_window="review",
            review_period=3,
            review_strength=1,
        ),
    )
    window_lp = window.build(window_state, 0)
    # One lead day plus three review days: sqrt((1+3)*2**2) = 4.
    np.testing.assert_allclose(window_lp.row_lower[window.capacity_end :], 4)
    np.testing.assert_allclose(oracle(window_lp)[:4], [19, 0, 0, 0])
    checks.append(
        "review-aware risk window uses causal per-line periods and preserves the analytic consolidated shipment of 19"
    )
    state.pipeline[0, 0, 0, 0] = 5
    solution = oracle(formulation.build(state, 0))
    assert solution[formulation.u_offset] == 0
    checks.append("imminent pipeline arrives once before current demand")
    state.policy_inputs.lead_time_forecast.mu.fill_(1.5)
    lp = formulation.build(state, 0)
    solution = oracle(lp)
    np.testing.assert_allclose(solution[formulation.u_offset :], [0, 5, 0])
    checks.append("lead-time half ties round upward and cannot satisfy same-day demand")

    graph, state = fixture(destinations=2)
    graph.supplier_out_cap[0] = 5
    state.policy_inputs.costs.lost_sales_penalty[1] = 40
    lp = Formulation(graph, LPConfig(horizon=2)).build(state, 0)
    solution = oracle(lp)
    np.testing.assert_allclose(solution[:2], [0, 5])
    checks.append(
        "joint competing destinations choose higher avoided shortage cost under supplier cap"
    )

    graph, _ = fixture(destinations=2)
    graph.edge_src[1] = 1
    graph.retailer_mask = torch.tensor([False, False, True])
    graph.retailer_indices = torch.tensor([2])
    state = SimState.zeros(1, graph, 4, "cpu")
    state.inventory[0, 0] = 1e9
    state.inventory[0, 1] = 2
    _, template = fixture()
    state.policy_inputs = PolicyInputs(
        template.policy_inputs.demand_forecast,
        ForecastMoments(torch.ones(1, 2), torch.zeros(1, 2)),
        CostParameters(
            holding=torch.ones(3, 1),
            lost_sales_penalty=torch.full((1, 1), 20.0),
            fixed_order=torch.full((2,), 100.0),
            variable_order=torch.full((2, 1), 2.0),
            shipping=torch.ones(2, 1),
        ),
    )
    formulation = Formulation(graph, config)
    solution = oracle(formulation.build(state, 0))
    np.testing.assert_allclose(solution[:4], [5, 2, 0, 5])
    checks.append(
        "two-echelon conservation: downstream first-day shipment limited to current stock 2; new upstream order cannot be used early"
    )
    aligned = Formulation(
        graph,
        LPConfig(
            horizon=8, review_period=5, review_strength=1, review_alignment="lead_time"
        ),
    )
    np.testing.assert_array_equal(aligned.review_phases(np.array([2, 1])), [2, 4])
    # Upstream departure at 2 arrives at 4, just before downstream departure.
    state.policy_inputs.lead_time_forecast.mu[0, 0] = 2
    aligned_lp = aligned.build(state, 0)
    oracle(aligned_lp)
    assert aligned_lp.objective[2 * graph.num_actions] == 3
    assert aligned_lp.objective[4 * graph.num_actions + 1] == 3
    checks.append(
        "lead-aligned linear review prices preserve conservation and precede downstream departures on a two-echelon DAG"
    )

    graph, state = fixture(skus=2)
    graph.capacity_pools = CapacityPools(
        edge_pool_idx=torch.tensor([0]),
        pool_daily_cap=torch.tensor([6.0]),
        pool_bucket_daily_caps=torch.tensor([[8.0, 4.0]]),
        bucket_day_boundaries=torch.tensor([0, 2, 4]),
        pool_edge_coeff=torch.tensor([1.0]),
        cycle_length=4,
    )
    state.time_step.fill_(3)
    state.policy_inputs.costs.lost_sales_penalty[0, 1] = 40
    graph.edge_ship_bounds[0, 1] = 3
    formulation = Formulation(graph, config)
    lp = formulation.build(state, 0)
    solution = oracle(lp)
    np.testing.assert_allclose(solution[:2], [1, 3])
    np.testing.assert_allclose(lp.row_upper[formulation.balance_rows :], [4, 8, 8])
    checks.append(
        "shared pool couples SKUs, finite per-line max, native calendar rollover at day 4"
    )
    # Exercise the policy boundary as well as the formulation: the shared pool
    # must reach the solver intact, with its unequal SKU penalties and native
    # action order. The CPU oracle replaces only the external solver process.
    components = SimpleNamespace(
        graph=graph,
        scenario=SimpleNamespace(supplier=SimpleNamespace(infinite_stock=True)),
    )
    with patch("policy.CuOptSolver") as solver_factory:
        solver_factory.return_value.solve.side_effect = lambda problem, **kwargs: (
            accept_solution(problem, oracle(problem), "Optimal", config)
        )
        policy = RollingLPPolicy(components, config)
        np.testing.assert_allclose(policy(state).numpy(), [[1, 3]])
        assert policy.solver.solve.call_count == 1
        assert policy.solver.solve.call_args.kwargs == {"state_key": 0, "day": 3}
        policy.solver.solve.side_effect = RuntimeError("injected solve failure")
        try:
            policy(state)
        except RuntimeError as error:
            assert str(error) == "injected solve failure"
        else:
            raise AssertionError("A failed solve produced policy requests")
        assert policy.failed_problem is not None and len(policy.failures) == 1
    checks.append(
        "complete-policy solve preserves shared capacity, native action order, warm-start key and failed-problem retention"
    )
    for status in ("TimeLimit", "PrimalInfeasible", "PrimalFeasible"):
        try:
            accept_solution(lp, solution, status, config)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Non-optimal result was accepted")
    bad = solution.copy()
    bad[0] = np.nan
    try:
        accept_solution(lp, bad, "Optimal", config)
    except ValueError:
        pass
    else:
        raise AssertionError("Nonfinite solution accepted")
    bad = solution.copy()
    bad[0] += 1
    try:
        accept_solution(lp, bad, "Optimal", config)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Infeasible solution accepted")
    checks.append(
        "timeouts, infeasibility, mere primal feasibility, nonfinite values and residual violations rejected"
    )
    cleanup_config = LPConfig(numerical_zero_tolerance=1e-6)
    cleanup_lp = LinearProgram(
        csr_matrix([[1.0, 1.0]]),
        np.ones(2),
        np.array([1.0]),
        np.array([1.0]),
        np.zeros(2),
        np.full(2, np.inf),
        2,
    )
    original = np.array([1e-8, 1 - 1e-8])
    action, diagnostic = accept_solution(
        cleanup_lp, original, "Optimal", cleanup_config
    )
    assert action[0] == 0 and original[0] == 1e-8
    assert diagnostic["numerical_cleanup"]["first_day_original_values"] == [1e-8]
    assert diagnostic["primal_absolute"] < 1e-7
    dangerous = copy.deepcopy(cleanup_lp)
    dangerous.matrix = csr_matrix([[1e8, 0.0]])
    try:
        accept_solution(dangerous, original, "Optimal", cleanup_config)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Cleanup bypassed whole-LP primal validation")
    expensive = copy.deepcopy(cleanup_lp)
    expensive.objective[0] = 1e12
    try:
        accept_solution(expensive, original, "Optimal", cleanup_config)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Cleanup materially perturbed the LP objective")
    checks.append(
        "bounded numerical cleanup preserves original values and rejects material objective or full-LP primal changes"
    )
    state.policy_inputs = None
    try:
        formulation.validate_state(state)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing policy inputs accepted")
    try:
        LPConfig.model_validate({"horizon": 0, "unknown": True})
    except ValueError:
        pass
    else:
        raise AssertionError("Malformed config accepted")
    checks.append("missing forecasts and malformed configuration rejected")

    for settings in (
        {"method": "pdlp", "barrier_iteration_limit": 100},
        {"method": "pdlp", "recovery_method": "pdlp"},
        {"method": "barrier", "recovery_method": "pdlp", "presolve": False},
        {"method": "barrier", "primal_dual_initialization": True},
        {"restart_worker_on_failure": True},
    ):
        try:
            LPConfig.model_validate(settings)
        except ValueError:
            pass
        else:
            raise AssertionError("Unsupported solver recovery configuration accepted")

    for field in ("tolerance", "residual_absolute", "retailer_safety_z"):
        try:
            LPConfig.model_validate({field: float("nan")})
        except ValueError:
            pass
        else:
            raise AssertionError("Nonfinite configuration accepted")

    components = load_scenario_components(DEFAULT_SCENARIO_ID, device="cpu")
    with tempfile.TemporaryDirectory() as directory:
        bundle_path = Path(directory) / "policy.json"
        export_bundle(bundle_path, config, components)
        exported = json.loads(bundle_path.read_text())
        mutations = (
            {"schema_version": 2},
            {"cuopt_version": "unvalidated"},
            {"compatibility": {}},
            {"lead_time_rounding": "floor"},
            {"unknown": True},
            {"config": {"horizon": 0}},
        )
        for mutation in mutations:
            bundle_path.write_text(json.dumps(dict(exported, **mutation)))
            try:
                RollingLPPolicy.load(bundle_path, components, "must-not-launch")
            except ValueError:
                pass
            else:
                raise AssertionError("Incompatible bundle accepted")
    checks.append(
        "nonfinite settings and incompatible schema, version, topology, rounding and config rejected before starting a solver"
    )
    graph = components.graph
    state = SimState.zeros(1, graph, components.lead_time_module.L_max, "cpu")
    state.inventory[:, graph.supplier_mask] = 1e9
    state.policy_inputs = configured_policy_inputs(
        state,
        components.demand_sampler,
        components.lead_time_module,
        components.cost_module,
    )
    edge = 0
    sku = int(graph.action_sku[graph.action_edge == edge][0])
    action = int(
        torch.where((graph.action_edge == edge) & (graph.action_sku == sku))[0][0]
    )
    destination = int(graph.edge_dst[edge])
    state.pipeline[0, edge, sku, 0] = 7
    request = torch.zeros(1, graph.num_actions)
    request[0, action] = 10
    for day in range(2):
        step(
            state,
            request if day == 0 else torch.zeros_like(request),
            graph,
            components.demand_sampler,
            components.lead_time_module,
            3,
            cost_module=components.cost_module,
            demand_override=torch.zeros(1, len(graph.retailer_indices), graph.num_skus),
            lead_time_override=torch.ones(
                graph.num_edges, graph.num_skus, dtype=torch.int64
            ),
        )
        assert state.inventory[0, destination, sku] == (7 if day == 0 else 17)
    checks.append(
        "native transition proves observed bucket-zero arrives now and lead-one request arrives next transition"
    )
    return {
        "validation_solver": "SciPy HiGHS (CPU oracle only; not cuOpt evidence)",
        "checks": checks,
        "passed": len(checks),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = run_checks()
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
