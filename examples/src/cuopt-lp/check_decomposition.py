# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prove SKU partitions against independent LP oracles and native transitions."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from check import fixture, oracle
from config import LPConfig
from decomposition import SKUBlocks
from formulation import Formulation
from inventory_lab.config import load_scenario_components
from inventory_lab.sim.policy_inputs import configured_policy_inputs
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step
from solver import CuOptSolver, accept_solution

from common.evaluation import write_json


def _cpu_checks() -> list[str]:
    """Exercise partition coverage, objectives, action order and coupling rejection."""
    graph, state = fixture(destinations=2, skus=5)
    state.policy_inputs.demand_forecast.mu[0] += torch.arange(5)
    config = LPConfig(
        horizon=8, retailer_safety_z=1, review_period=3, review_strength=1
    )
    formulation = Formulation(graph, config)
    lp = formulation.build(state, 0)
    partition = SKUBlocks(formulation, 2)
    reconstructed = np.zeros_like(lp.objective)
    actions = np.zeros(graph.num_actions)
    for (_, columns, _), (indices, block) in zip(
        partition.indices, partition.split(lp), strict=True
    ):
        values = oracle(block)
        reconstructed[columns] = values
        actions[indices] = values[: block.num_actions]
    joint = oracle(lp)
    np.testing.assert_allclose(
        lp.objective @ reconstructed, lp.objective @ joint, atol=1e-7
    )
    np.testing.assert_allclose(actions, joint[: graph.num_actions], atol=1e-7)
    assert lp.residuals(reconstructed)[0] < 1e-7
    for matrix in (
        graph,
        load_scenario_components(
            "baseline", catalog_root="configs/scenarios", device="cpu"
        ).graph,
    ):
        coupled = copy.deepcopy(matrix)
        coupled.supplier_out_cap[0] = 3
        try:
            SKUBlocks(Formulation(coupled, config), 2)
        except ValueError:
            pass
        else:
            raise AssertionError("Shared supplier cap was silently removed")
    damaged = copy.deepcopy(lp)
    damaged.matrix[0, 1] = 1
    try:
        partition.split(damaged)
    except ValueError:
        pass
    else:
        raise AssertionError("A cross-SKU coefficient was silently removed")
    return [
        "oracle objective and native action reconstruction",
        "uneven final block coverage",
        "full reconstructed primal residual",
        "shared supplier and baseline capacity rejection",
        "cross-SKU coefficient rejection",
    ]


def main() -> None:
    """Compare joint and block GPU solves on 16 target SKUs over eight native days."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--solver-python", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    checks = _cpu_checks()
    config = LPConfig.read(args.policy)
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    graph = components.graph
    initial = SimState.zeros(
        2,
        graph,
        components.lead_time_module.L_max,
        "cpu",
        components.initial_inventory_template,
    )
    states = [copy.deepcopy(initial), copy.deepcopy(initial)]
    generators = [torch.Generator().manual_seed(21690003) for _ in states]
    formulation = Formulation(graph, config)
    joint_partition = SKUBlocks(formulation, 16)
    split_partition = SKUBlocks(formulation, 4)
    solver = CuOptSolver(config, args.solver_python)
    results = []
    try:
        for day in range(8):
            requests = []
            objectives = []
            residuals = []
            for index, state in enumerate(states):
                state.policy_inputs = configured_policy_inputs(
                    state,
                    components.demand_sampler,
                    components.lead_time_module,
                    components.cost_module,
                )
                actions = np.zeros((2, graph.num_actions), dtype=np.float32)
                values_by_environment = []
                for environment in range(2):
                    lp = formulation.build(state, environment)
                    target_indices, joint = joint_partition.split(lp)[0]
                    target_columns = joint_partition.indices[0][1]
                    reconstructed = np.zeros_like(joint.objective)
                    partitions = joint_partition if index == 0 else split_partition
                    blocks = partitions.split(lp)[: 1 if index == 0 else 4]
                    for block_number, (indices, block) in enumerate(blocks):
                        response = solver.request(block, solver.parameters)
                        values = response["values"]
                        action, _ = accept_solution(
                            block, values, response["status"], config
                        )
                        actions[environment, indices] = action
                        columns = partitions.indices[block_number][1]
                        reconstructed[np.searchsorted(target_columns, columns)] = values
                    accept_solution(joint, reconstructed, "Optimal", config)
                    values_by_environment.append(float(joint.objective @ reconstructed))
                    residuals.append(joint.residuals(reconstructed)[0])
                requests.append(torch.from_numpy(actions))
                objectives.append(values_by_environment)
            np.testing.assert_allclose(
                objectives[0], objectives[1], rtol=2e-6, atol=1e-3
            )
            torch.testing.assert_close(requests[0], requests[1], rtol=1e-4, atol=1e-3)
            for state, request, generator in zip(
                states, requests, generators, strict=True
            ):
                step(
                    state,
                    request,
                    graph,
                    components.demand_sampler,
                    components.lead_time_module,
                    8,
                    cost_module=components.cost_module,
                    generator=generator,
                )
            for field in ("inventory", "pipeline", "demand", "lost_sales"):
                torch.testing.assert_close(
                    getattr(states[0], field),
                    getattr(states[1], field),
                    rtol=1e-4,
                    atol=1e-3,
                )
            results.append(
                {
                    "day": day,
                    "joint_objectives": objectives[0],
                    "block_objectives": objectives[1],
                    "max_primal_absolute": max(residuals),
                    "max_action_difference": float(
                        (requests[0] - requests[1]).abs().max()
                    ),
                    "max_native_cost_difference": float(
                        (states[0].costs - states[1].costs).abs().max()
                    ),
                }
            )
            write_json(
                args.output / "proof.json",
                {
                    "cpu_checks": checks,
                    "runtime": solver.runtime,
                    "tested_target_skus": 16,
                    "native_environments": 2,
                    "days": results,
                },
            )
    finally:
        solver.close()


if __name__ == "__main__":
    main()
