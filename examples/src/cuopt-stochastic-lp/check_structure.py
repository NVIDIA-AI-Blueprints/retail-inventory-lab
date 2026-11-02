# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent tiny checks for information structure, coupling and relaxation."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from config import StochasticConfig
from fixtures import fixture, oracle
from formulation import Formulation
from inventory_lab.graph.types import CapacityPools
from parent_config import LPConfig
from planning import ScenarioBank


def _problem(
    graph: object,
    state: object,
    demand: np.ndarray,
    structure: str,
    economics: LPConfig,
):
    """Build equal-weight fixed-delay fixtures with native graph/state types."""
    bank = ScenarioBank(
        demand,
        np.ones((len(demand), economics.horizon, graph.num_edges), dtype=np.int64),
        np.full(len(demand), 1 / len(demand)),
        "structure-fixture",
    )
    model = Formulation(
        graph, StochasticConfig(structure=structure, economics=economics)
    )
    return model, model.build(state, 0, bank)


def main() -> None:
    """Record coupling, optimistic information advantage and voluntary shortage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    graph, state = fixture()
    demand = np.zeros((2, 3, 1, 1))
    demand[1, 2] = 10
    objectives = {}
    for structure in ("O", "R"):
        _, lp = _problem(graph, state, demand, structure, LPConfig(horizon=3))
        objectives[structure] = float(lp.objective @ oracle(lp))
    assert objectives["R"] < objectives["O"]
    np.testing.assert_allclose([objectives["R"], objectives["O"]], [15, 35])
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
    for structure in ("O", "R"):
        _, lp = _problem(
            graph, state, np.full((2, 3, 1, 2), 5.0), structure, LPConfig(horizon=3)
        )
        np.testing.assert_allclose(oracle(lp)[:2], [1, 3])
    graph, state = fixture(destinations=2)
    graph.supplier_out_cap[0] = 5
    state.policy_inputs.costs.lost_sales_penalty[1] = 40
    for structure in ("O", "R"):
        _, lp = _problem(
            graph, state, np.full((2, 2, 2, 1), 5.0), structure, LPConfig(horizon=2)
        )
        np.testing.assert_allclose(oracle(lp)[:2], [0, 5])
    # Both nodes can have demand, with retailer 1 also shipping to retailer 2.
    # With zero source stock, a source lost-sales variable must not fund orders.
    graph.edge_src[1] = 1
    state.inventory[0, 1, 0] = 2
    model, lp = _problem(
        graph, state, np.full((2, 3, 2, 1), 5.0), "R", LPConfig(horizon=3)
    )
    solution = oracle(lp)
    assert solution[1] <= 2 + 1e-8
    before = copy.deepcopy(state)
    state.inventory[0, 1, 0] = -(2**-19)
    state.pipeline[0, 0, 0, 0] = -(2**-18)
    _, corrected = _problem(
        graph, state, np.full((2, 3, 2, 1), 5.0), "R", LPConfig(horizon=3)
    )
    oracle(corrected)
    assert state.inventory[0, 1, 0] == -(2**-19)
    assert state.pipeline[0, 0, 0, 0] == -(2**-18)
    state.inventory[0, 1, 0] = -0.01
    try:
        _problem(graph, state, np.full((2, 3, 2, 1), 5.0), "R", LPConfig(horizon=3))
    except ValueError:
        pass
    else:
        raise AssertionError("Material negative source stock accepted")
    assert before.inventory[0, 1, 0] == 2
    graph, state = fixture()
    state.inventory[0, 1] = 1
    state.policy_inputs.demand_forecast.mu.fill_(1)
    state.policy_inputs.lead_time_forecast.sigma.fill_(1)
    state.policy_inputs.costs.holding.fill_(0.1)
    state.policy_inputs.costs.lost_sales_penalty.fill_(1)
    demand = np.zeros((2, 3, 1, 1))
    demand[:, 0] = 1
    model, lp = _problem(
        graph,
        state,
        demand,
        "O",
        LPConfig(horizon=3, retailer_safety_z=1, safety_penalty=5),
    )
    solution = oracle(lp)
    q_count = model.parent.q_count
    loss_offset = model.parent.u_offset
    voluntary = min(solution[q_count], solution[loss_offset])
    np.testing.assert_allclose(voluntary, 1)
    result = {
        "passed": True,
        "information_structure_objectives": objectives,
        "checks": [
            "R full-path foresight strictly improves a surrogate objective; it is not daily multistage nonanticipativity",
            "both O/R preserve shared weighted calendar capacity and lane maxima",
            "both O/R preserve joint supplier caps and same-SKU competing destinations",
            "retailer outbound is limited before demand; lost sales cannot create source stock",
            "roundoff changes planning copies only; material negatives rejected",
        ],
        "voluntary_lost_sales_counterexample": {
            "initial_stock": 1,
            "day_zero_demand": 1,
            "buffer": 1,
            "shortfall_price": 5,
            "lost_sales_price": 1,
            "voluntarily_lost_units": float(voluntary),
            "surrogate_objective": float(lp.objective @ solution),
            "conclusion": "Buffer penalties can make greedy fulfillment suboptimal in the planning LP. Native greedy sales remain authoritative; no exact-sales claim is justified.",
        },
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
