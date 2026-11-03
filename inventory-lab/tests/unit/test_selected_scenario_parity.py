# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stable identity and focused semantics for the baseline scenario."""

from __future__ import annotations

import pytest
import torch

from inventory_lab.sim.state import INFINITE_SUPPLIER_INVENTORY, SimState
from tests.scenario_cases import SCENARIO_CASES
from tests.scenario_fixtures import load_test_scenario_components


@pytest.mark.parametrize("case", SCENARIO_CASES, ids=lambda case: case[0])
def test_selected_scenario_identity_and_semantics(case):
    scenario, graph_id, _, _, depth, digest, demand_mean = case
    components = load_test_scenario_components(scenario, device="cpu")
    assert components.scenario.digest == digest
    graph = components.graph
    assert graph.compiled_graph_id == graph_id
    assert components.demand_sampler.mu[0, 0].item() == demand_mean
    assert components.lead_time_module.L_max == depth
    assert components.cost_module.lost_sales_penalties.max().item() == 50.0
    state = SimState.zeros(1, graph, depth, "cpu", initial_inventory_template=components.initial_inventory_template)
    assert torch.all(state.inventory[:, graph.supplier_mask] == INFINITE_SUPPLIER_INVENTORY)
