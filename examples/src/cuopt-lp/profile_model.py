# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure sparse construction and actual cuOpt solves at a native scenario shape."""

import argparse
import resource
import time
from pathlib import Path

import numpy as np
import torch
from benchmark import restore
from config import LPConfig
from decomposition import SKUBlocks
from formulation import Formulation
from inventory_lab.config import load_scenario_components
from inventory_lab.sim.policy_inputs import configured_policy_inputs
from inventory_lab.sim.state import SimState
from policy import compatibility, export_bundle
from solver import CuOptSolver

from common.evaluation import write_json


def main() -> None:
    """Profile initial causal observations without running a substitute simulator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--solver-python", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--log-solver", action="store_true")
    parser.add_argument("--states", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    config = LPConfig.read(args.policy)
    components = load_scenario_components(
        args.scenario, catalog_root="configs/scenarios", device="cpu"
    )
    graph = components.graph
    state = SimState.zeros(
        2,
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
    observations = [(0, state, 0)]
    if args.states:
        observations = [
            (day, restore(snapshot, components), environment)
            for day, snapshot in torch.load(args.states, weights_only=True).items()
            for environment in range(len(snapshot["inventory"]))
        ]
    export_bundle(args.output / "policy.json", config, components)
    constraints = {
        "capacity_pool_count": len(graph.capacity_pools.pool_daily_cap),
        "finite_supplier_caps": int(torch.isfinite(graph.supplier_out_cap).sum()),
        "positive_lane_minima": int((graph.edge_ship_bounds[:, 0] > 0).sum()),
        "finite_lane_maxima": int(torch.isfinite(graph.edge_ship_bounds[:, 1]).sum()),
        "infinite_supplier_stock": components.scenario.supplier.infinite_stock,
        "lead_mean": state.policy_inputs.lead_time_forecast.mu[0].tolist(),
        "lead_sigma": state.policy_inputs.lead_time_forecast.sigma[0].tolist(),
        "maximum_lead": components.lead_time_module.L_max,
    }
    started = time.perf_counter()
    formulation = Formulation(graph, config)
    partition = (
        SKUBlocks(formulation, config.sku_block_size) if config.sku_block_size else None
    )
    initialization_seconds = time.perf_counter() - started
    solver = CuOptSolver(config, args.solver_python)
    solver.parameters["log_to_console"] = args.log_solver
    records = []
    report = {
        "compatibility": compatibility(components),
        "constraints": constraints,
        "config": config.model_dump(),
        "runtime": solver.runtime,
        "initialization_seconds": initialization_seconds,
        "solves": records,
    }
    write_json(args.output / "profile.json", report)
    try:
        for repeat in range(args.repeats):
            day, state, environment = observations[repeat % len(observations)]
            started = time.perf_counter()
            lp = formulation.build(state, environment)
            record = {
                "repeat": repeat,
                "day": day,
                "environment": environment,
                "build_seconds": time.perf_counter() - started,
                "rows": lp.matrix.shape[0],
                "columns": lp.matrix.shape[1],
                "nonzeros": lp.matrix.nnz,
                "host_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
            started = time.perf_counter()
            try:
                blocks = (
                    partition.split(lp)
                    if partition
                    else [(np.arange(graph.num_actions), lp)]
                )
                action = np.zeros(graph.num_actions, dtype=np.float32)
                diagnostics = []
                for indices, block in blocks:
                    requested, diagnostic = solver.solve(block)
                    action[indices] = requested
                    diagnostics.append(diagnostic)
                record["block_solves"] = diagnostics
                record["planning_objective"] = sum(
                    row["planning_objective"] for row in diagnostics
                )
                record["max_primal_absolute"] = max(
                    row["primal_absolute"] for row in diagnostics
                )
                record["block_count"] = len(blocks)
                record["request_units"] = float(action.sum(dtype=np.float64))
                record["positive_request_lines"] = int((action > 0).sum())
                record["positive_lines_below_one_milliunit"] = int(
                    ((action > 0) & (action < 0.001)).sum()
                )
                record["policy_solve_seconds"] = time.perf_counter() - started
            except Exception as exc:
                record.update(error=repr(exc), solver_attempt=solver.last_attempt)
                raise
            finally:
                records.append(record)
                write_json(args.output / "profile.json", report)
    finally:
        solver.close()


if __name__ == "__main__":
    main()
