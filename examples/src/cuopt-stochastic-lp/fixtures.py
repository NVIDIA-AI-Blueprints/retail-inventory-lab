# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tiny native graph fixtures and independent CPU LP oracle, never deployed actions."""

import copy

import numpy as np
import torch
from inventory_lab.config import load_scenario_components
from inventory_lab.graph.types import CapacityPools
from inventory_lab.sim.costs import CostParameters
from inventory_lab.sim.forecast import ForecastMoments
from inventory_lab.sim.policy_inputs import PolicyInputs
from inventory_lab.sim.state import SimState
from parent_formulation import LinearProgram
from scipy.optimize import linprog
from scipy.sparse import vstack


def fixture(destinations: int = 1, skus: int = 1):
    """Tiny graph fixture, with native graph/state types and infinite supplier."""
    components = load_scenario_components(
        "baseline", catalog_root="configs/scenarios", device="cpu"
    )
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
    """Solve only tiny fixtures with an independent HiGHS oracle."""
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
