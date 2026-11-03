# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check separable SKU partitions against CPU LP oracles and reject shared capacity."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from check import fixture, oracle
from config import LPConfig
from decomposition import SKUBlocks
from formulation import Formulation
from inventory_lab.config import DEFAULT_SCENARIO_ID, load_scenario_components

from common.evaluation import write_json


def run_checks() -> list[str]:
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
    coupled = copy.deepcopy(graph)
    coupled.supplier_out_cap[0] = 3
    native = load_scenario_components(DEFAULT_SCENARIO_ID, device="cpu").graph
    assert native.capacity_pools.pool_daily_cap.numel() > 0
    for candidate in (coupled, native):
        try:
            SKUBlocks(Formulation(candidate, config), 2)
        except ValueError as exc:
            assert "shared capacity constraints" in str(exc)
        else:
            raise AssertionError("Shared capacity was silently removed")
    damaged = copy.deepcopy(lp)
    damaged.matrix[0, 1] = 1
    try:
        partition.split(damaged)
    except ValueError as exc:
        assert "cross-SKU" in str(exc)
    else:
        raise AssertionError("A cross-SKU coefficient was silently removed")
    return [
        "oracle objective and native action reconstruction",
        "uneven final block coverage",
        "full reconstructed primal residual",
        "shared supplier capacity rejection",
        "packaged shared-pool capacity rejection",
        "cross-SKU coefficient rejection",
    ]


def main() -> None:
    """Check separable fixtures and rejection of the constrained default on CPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    checks = run_checks()
    result = {
        "passed": True,
        "validation_solver": "SciPy HiGHS (CPU oracle)",
        "checks": checks,
        "scenario": DEFAULT_SCENARIO_ID,
        "scope": "Separable fixtures and shared-capacity rejection; no GPU solver qualification",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
