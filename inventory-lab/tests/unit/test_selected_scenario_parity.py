"""Semantic parity for the only two selected cutover source compositions."""

from __future__ import annotations

from pathlib import Path

import torch

from inventory_lab.config import load_experiment, load_scenario_components
from inventory_lab.envs import load_experiment_components
from inventory_lab.sim.state import SimState

ROOT = Path(__file__).resolve().parents[2]


def _assert_selected_parity(scenario_id: str, experiment_name: str) -> None:
    scenario = load_scenario_components(scenario_id, device="cpu")
    experiment = load_experiment_components(
        load_experiment(ROOT / "configs" / "experiments" / experiment_name, base_dir=ROOT),
        device="cpu",
    )
    left = scenario.graph
    right = experiment.graph
    assert left.compiled_graph_id == right.compiled_graph_id
    assert (left.num_nodes, left.num_edges, left.num_skus, left.num_actions) == (
        right.num_nodes,
        right.num_edges,
        right.num_skus,
        right.num_actions,
    )
    for attribute in (
        "node_types",
        "edge_src",
        "edge_dst",
        "lane_types",
        "edge_sku_mask",
        "edge_costs",
        "edge_fixed_costs",
    ):
        torch.testing.assert_close(getattr(left, attribute), getattr(right, attribute))
    torch.testing.assert_close(scenario.demand_sampler.mu, experiment.demand_sampler.mu)
    torch.testing.assert_close(scenario.demand_sampler.sigma, experiment.demand_sampler.sigma)
    torch.testing.assert_close(scenario.lead_time_module.mu_ek, experiment.lead_time_module.mu_ek)
    torch.testing.assert_close(
        scenario.lead_time_module.sigma_ek, experiment.lead_time_module.sigma_ek
    )
    for attribute in (
        "holding_costs",
        "lost_sales_penalties",
        "fixed_costs_per_edge",
        "variable_costs",
        "shipping_costs",
    ):
        torch.testing.assert_close(
            getattr(scenario.cost_module, attribute), getattr(experiment.cost_module, attribute)
        )

    scenario_state = SimState.zeros(1, left, scenario.lead_time_module.L_max, "cpu")
    experiment_state = SimState.zeros(1, right, experiment.lead_time_module.L_max, "cpu")
    assert scenario.initial_inventory_fn is not None
    assert experiment.initial_inventory_fn is not None
    scenario.initial_inventory_fn(scenario_state)
    experiment.initial_inventory_fn(experiment_state)
    torch.testing.assert_close(scenario_state.inventory, experiment_state.inventory)


def test_baseline_selected_source_parity() -> None:
    _assert_selected_parity("baseline", "baseline_experiment.yaml")


def test_ts1_selected_source_parity() -> None:
    _assert_selected_parity("ts1", "ts1_lead_time_evaluation_base.yaml")
