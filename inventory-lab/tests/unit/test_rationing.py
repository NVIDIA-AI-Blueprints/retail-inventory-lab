# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent arithmetic oracles for the ordered shipment constraints."""

from pathlib import Path

import pytest
import torch

from inventory_lab.graph.compiler import compile_graph
from inventory_lab.graph.types import CapacityPools
from inventory_lab.sim.buffers import StepBuffers
from inventory_lab.sim.rationing import proportional_rationing

BASELINE = Path(__file__).resolve().parents[2] / "tests/fixtures/scenarios/baseline/graph"


@pytest.fixture
def graph(device):
    # Fresh tensors: these tests deliberately author tiny constraint examples.
    graph = compile_graph(BASELINE, device=device)
    graph.edge_ship_bounds[:, 0] = 0
    graph.edge_ship_bounds[:, 1] = float("inf")
    graph.capacity_pools = CapacityPools(
        torch.full((graph.num_edges,), -1, device=device, dtype=torch.int64),
        torch.empty(0, device=device),
        torch.empty(0, 0, device=device),
        torch.empty(0, device=device, dtype=torch.int64),
        torch.zeros(graph.num_edges, device=device),
    )
    return graph


def _requests(graph, rows, edges=("E-3", "E-4")):
    actions = torch.zeros(len(rows), graph.num_actions, device=graph.device)
    for column, edge in enumerate(edges):
        slot = (graph.action_edge == graph.edge_id_to_idx[edge]) & (graph.action_sku == 0)
        actions[:, slot] = torch.tensor(rows, device=graph.device)[:, column : column + 1]
    return actions


def _check(graph, actions, inventory, expected, times=None):
    expected_dense = torch.zeros(len(actions), graph.num_edges, graph.num_skus, device=graph.device)
    for edge, values in expected.items():
        expected_dense[:, graph.edge_id_to_idx[edge], 0] = torch.tensor(values, device=graph.device)
    buffers = StepBuffers.create(len(actions), graph, 2, graph.device)
    for scratch in (None, buffers, buffers):
        # Reuse dirty buffers to detect stale totals/consumption as well as parity.
        actual = proportional_rationing(actions, inventory, graph, times, buffers=scratch)
        torch.testing.assert_close(actual, expected_dense, atol=1e-5, rtol=1e-6)


def test_unequal_requests_share_stock_and_preserve_zero_and_ample_rows(graph):
    inventory = torch.zeros(4, graph.num_nodes, graph.num_skus, device=graph.device)
    inventory[:, graph.node_name_to_idx["warehouse_0"], 0] = torch.tensor([10.0, 0.0, 100.0, 10.0], device=graph.device)
    actions = _requests(graph, [[8.0, 12.0], [8.0, 12.0], [8.0, 12.0], [0.0, 0.0]])
    # Stock=10 scales the 2:3 requests by 1/2, not equal allocation 5:5.
    _check(graph, actions, inventory, {"E-3": [4.0, 0.0, 8.0, 0.0], "E-4": [6.0, 0.0, 12.0, 0.0]})


def test_edge_minimum_cancels_and_maximum_clips_without_redistribution(graph):
    inventory = torch.full((4, graph.num_nodes, graph.num_skus), 100.0, device=graph.device)
    graph.edge_ship_bounds[graph.edge_id_to_idx["E-3"]] = torch.tensor([3.0, 7.0], device=graph.device)
    actions = _requests(graph, [[2.0, 4.0], [3.0, 4.0], [12.0, 4.0], [0.0, 4.0]])
    _check(graph, actions, inventory, {"E-3": [0.0, 3.0, 7.0, 0.0], "E-4": [4.0, 4.0, 4.0, 4.0]})


@pytest.mark.parametrize("cancel_minimum", [False, True])
@pytest.mark.parametrize("use_calendar", [False, True])
def test_weighted_pools_bucket_boundaries_wrap_and_post_pool_minimum(graph, cancel_minimum, use_calendar):
    edges = [graph.edge_id_to_idx[e] for e in ("E-3", "E-4", "E-5")]
    caps = graph.capacity_pools
    caps.edge_pool_idx[edges] = torch.tensor([0, 0, 1], device=graph.device)
    caps.pool_edge_coeff[edges] = torch.tensor([2.0, 1.0, 3.0], device=graph.device)
    caps.pool_daily_cap = torch.tensor([15.0, 9.0], device=graph.device)
    caps.pool_bucket_daily_caps = torch.tensor([[10.0, 20.0], [6.0, 12.0]], device=graph.device)
    caps.bucket_day_boundaries = torch.tensor([0, 2, 5], dtype=torch.int64, device=graph.device)
    caps.cycle_length = 5
    if cancel_minimum:
        graph.edge_ship_bounds[edges[0], 0] = 3.0
    times = torch.tensor([0, 1, 2, 4, 5, 7], device=graph.device) if use_calendar else None
    inventory = torch.full((6, graph.num_nodes, graph.num_skus), 100.0, device=graph.device)
    actions = _requests(graph, [[4.0, 12.0, 6.0, 7.0]] * 6, ("E-3", "E-4", "E-5", "E-1"))
    # Pool 0 consumes 2*4+12=20, pool 1 consumes 3*6=18.
    # E-1 is not a member and must remain 7 despite either pool binding.
    first = [2.0, 2.0, 4.0, 4.0, 2.0, 4.0] if use_calendar else [3.0] * 6
    if cancel_minimum:
        first = [0.0 if value < 3.0 else value for value in first]
    _check(
        graph,
        actions,
        inventory,
        {
            "E-3": first,
            "E-4": [6.0, 6.0, 12.0, 12.0, 6.0, 12.0] if use_calendar else [9.0] * 6,
            "E-5": [2.0, 2.0, 4.0, 4.0, 2.0, 4.0] if use_calendar else [3.0] * 6,
            "E-1": [7.0] * 6,
        },
        times,
    )
