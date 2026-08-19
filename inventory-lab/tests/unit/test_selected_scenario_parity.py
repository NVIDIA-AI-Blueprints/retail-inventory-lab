"""Stable identity and focused semantics for the two cutover scenarios."""

from __future__ import annotations

import torch

from inventory_lab.config import load_scenario_components
from inventory_lab.sim.state import INFINITE_SUPPLIER_INVENTORY, SimState


def test_baseline_identity_graph_and_key_semantics() -> None:
    components = load_scenario_components("baseline", device="cpu")
    assert components.scenario.digest == (
        "ca648d3c084bcd0b3c29570fc10dd7882be55e7822d3b9fc493c0675d1ab79e0"
    )
    graph = components.graph
    assert graph.compiled_graph_id == "06aa1e76c9bec6aa"
    assert (graph.num_nodes, graph.num_edges, graph.num_skus, graph.num_actions) == (
        5,
        7,
        10,
        37,
    )
    assert components.demand_sampler.mu[0, 0].item() == 30.0
    assert components.lead_time_module.L_max == 5
    assert components.cost_module.lost_sales_penalties.max().item() == 50.0
    state = SimState.zeros(1, graph, components.lead_time_module.L_max, "cpu")
    assert components.initial_inventory_fn is not None
    components.initial_inventory_fn(state)
    assert torch.all(state.inventory[:, graph.supplier_mask] == INFINITE_SUPPLIER_INVENTORY)


def test_ts1_identity_graph_and_key_semantics() -> None:
    components = load_scenario_components("ts1", device="cpu")
    assert components.scenario.digest == (
        "e2a4889e44f5f1f144328a8001cf3a4aa5712b62da6b019af7ae972797fed69b"
    )
    graph = components.graph
    assert graph.compiled_graph_id == "ts1_compiled_00000001"
    assert (graph.num_nodes, graph.num_edges, graph.num_skus, graph.num_actions) == (
        18,
        25,
        40,
        375,
    )
    assert components.demand_sampler.mu[0, 0].item() == 20.0
    assert components.lead_time_module.L_max == 95
    assert components.cost_module.lost_sales_penalties.max().item() == 50.0
