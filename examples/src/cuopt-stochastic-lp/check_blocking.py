# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent exact-partition fixtures; not a deployed blocking approval."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from blocking import assemble, column_skus, partition
from config import StochasticConfig
from fixtures import fixture, oracle
from formulation import Formulation
from inventory_lab.graph.types import CapacityPools
from parent_config import LPConfig
from planning import ScenarioBank
from solver import accept_solution


def main() -> None:
    """Check weighted paths, reconstruction, exact objectives and coupling rejection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    graph, state = fixture(destinations=2, skus=3)
    graph.edge_src[1] = 1
    state.inventory[0, 1] = torch.tensor([2.0, 3.0, 4.0])
    state.policy_inputs.costs.lost_sales_penalty[1] = 40
    demand = np.arange(4 * 3 * 2 * 3).reshape(4, 3, 2, 3) % 9
    bank = ScenarioBank(
        demand.astype(float),
        np.ones((4, 3, 2), dtype=np.int64),
        np.array([0.1, 0.2, 0.3, 0.4]),
        "immutable-fixture",
    )
    results = []
    for structure in ("O", "R"):
        model = Formulation(
            graph,
            StochasticConfig(
                structure=structure, scenarios=4, economics=LPConfig(horizon=3)
            ),
        )
        lp = model.build(state, 0, bank)
        joint = oracle(lp)
        reconstructed = assemble(
            lp,
            [
                (columns, oracle(block))
                for columns, block in partition(lp, column_skus(model), 1)
            ],
        )
        cleaned, diagnostics = accept_solution(lp, reconstructed, "Optimal")
        np.testing.assert_allclose(
            lp.objective @ joint, lp.objective @ cleaned, rtol=0, atol=1e-7
        )
        root_error = float(
            np.abs(joint[: lp.num_actions] - cleaned[: lp.num_actions]).max()
        )
        results.append(
            {
                "structure": structure,
                "objective": float(lp.objective @ joint),
                "maximum_root_difference": root_error,
                **diagnostics,
            }
        )
    graph.capacity_pools = CapacityPools(
        edge_pool_idx=torch.tensor([0, 0]),
        pool_daily_cap=torch.tensor([5.0]),
        pool_bucket_daily_caps=torch.empty(0, 0),
        bucket_day_boundaries=torch.empty(0, dtype=torch.int64),
        pool_edge_coeff=torch.ones(2),
        cycle_length=0,
    )
    model = Formulation(
        graph, StochasticConfig(scenarios=4, economics=LPConfig(horizon=3))
    )
    lp = model.build(state, 0, bank)
    try:
        list(partition(lp, column_skus(model), 1))
    except ValueError as exc:
        assert "couples" in str(exc)
    else:
        raise AssertionError("Shared weighted capacity was dropped")
    args.output.write_text(
        json.dumps(
            {
                "passed": True,
                "results": results,
                "shared_capacity_rejected": True,
                "bank_resampled": False,
                "deployable": False,
                "remaining": "Full-target cuOpt objective/residual/root and native activation/cost equivalence required",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
