"""Tests for the installable forecast-aware dynamic safety-stock policy."""

from __future__ import annotations

import copy
import math
import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config.cost import CostConfig
from inventory_lab.config.demand import DemandConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.policies import ForecastSSPolicy
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.state import SimState

PROJECT_DIR = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_DIR / "configs"
NETWORK_DIR = CONFIGS_DIR / "networks" / "baseline_structure"


@pytest.fixture(scope="module")
def graph():
    return compile_graph(NETWORK_DIR, device="cpu")


@pytest.fixture(scope="module")
def demand_sampler(graph):
    raw = yaml.safe_load((CONFIGS_DIR / "demand" / "normal_iid.yaml").read_text())
    return DemandSampler(DemandConfig.model_validate(raw), graph, device="cpu")


@pytest.fixture(scope="module")
def cost_module(graph):
    raw = yaml.safe_load((CONFIGS_DIR / "costs" / "baseline_costs.yaml").read_text())
    return CostModule(CostConfig.model_validate(raw), graph, device="cpu")


@pytest.fixture(scope="module")
def policy(graph, demand_sampler, cost_module):
    return ForecastSSPolicy(graph, demand_sampler, cost_module)


def _forecast_state(graph, batch_size: int, forecast_days: float = 1.0) -> SimState:
    state = SimState.zeros(batch_size=batch_size, graph=graph, L_max=8, device="cpu")
    state.lead_time_forecast = torch.full(
        (batch_size, graph.num_edges),
        forecast_days,
        dtype=torch.float32,
    )
    return state


def _active_pair_index(
    policy: ForecastSSPolicy,
    graph,
    node_name: str,
    sku_id: int,
) -> int:
    node_idx = graph.node_name_to_idx[node_name]
    sku_idx = graph.sku_id_to_idx[sku_id]
    matches = torch.where((policy.active_node_idx == node_idx) & (policy.active_sku_idx == sku_idx))[0]
    assert matches.numel() == 1
    return int(matches[0].item())


def test_formula_matches_reference_safety_stock_calculation(policy, graph):
    pair_idx = _active_pair_index(policy, graph, "retailer_0", 1001)
    forecast_days = 2.0
    forecast = torch.full(
        (1, graph.num_edges),
        forecast_days,
        dtype=torch.float32,
    )

    reorder_point, order_up_to = policy.compute_reorder_levels(forecast)

    demand_mean = 30.0
    demand_std = 8.0
    fixed_cost = 100.0
    holding_cost = 1.0
    lost_sales_penalty = 50.0
    q0 = math.sqrt(2.0 * fixed_cost * demand_mean / holding_cost)
    service_level = (lost_sales_penalty * demand_mean) / (lost_sales_penalty * demand_mean + holding_cost * q0)
    quantile = torch.distributions.Normal(0.0, 1.0).icdf(torch.tensor(service_level)).item()
    expected_q = math.ceil(q0)
    expected_s = math.ceil(demand_mean * forecast_days + quantile * demand_std * math.sqrt(forecast_days))

    assert policy.demand_mean[graph.node_name_to_idx["retailer_0"], 0].item() == 30.0
    assert policy.order_quantity[pair_idx].item() == expected_q
    assert reorder_point[0, pair_idx].item() == expected_s
    assert order_up_to[0, pair_idx].item() == expected_s + expected_q


def test_inventory_position_includes_all_inbound_pipeline(policy, graph):
    state = _forecast_state(graph, batch_size=1)
    state.inventory.fill_(1_000_000.0)
    pair_idx = _active_pair_index(policy, graph, "retailer_0", 1001)
    node_idx = graph.node_name_to_idx["retailer_0"]
    sku_idx = graph.sku_id_to_idx[1001]
    action_idx = int(policy.active_action_idx[pair_idx].item())
    edge_idx = int(policy.active_edge_idx[pair_idx].item())
    reorder_point, _ = policy.compute_reorder_levels(state.lead_time_forecast)
    state.inventory[0, node_idx, sku_idx] = reorder_point[0, pair_idx] - 5.0
    state.pipeline[0, edge_idx, sku_idx, 0] = 3.0

    actions = policy(state)

    assert actions[0, action_idx].item() == pytest.approx(policy.order_quantity[pair_idx].item() + 2.0)


def test_batch_rows_use_their_own_forecasts(policy, graph):
    state = _forecast_state(graph, batch_size=2)
    state.inventory.fill_(1_000_000.0)
    state.lead_time_forecast[1].fill_(4.0)
    pair_idx = _active_pair_index(policy, graph, "retailer_0", 1001)
    node_idx = graph.node_name_to_idx["retailer_0"]
    sku_idx = graph.sku_id_to_idx[1001]
    action_idx = int(policy.active_action_idx[pair_idx].item())
    reorder_point, _ = policy.compute_reorder_levels(state.lead_time_forecast)
    state.inventory[:, node_idx, sku_idx] = reorder_point[0, pair_idx] + 1.0

    actions = policy(state)

    assert actions[0, action_idx].item() == 0.0
    assert actions[1, action_idx].item() > 0.0


def test_successive_calls_recompute_forecast_dependent_thresholds(policy, graph):
    state = _forecast_state(graph, batch_size=1)
    state.inventory.fill_(1_000_000.0)
    pair_idx = _active_pair_index(policy, graph, "retailer_0", 1001)
    node_idx = graph.node_name_to_idx["retailer_0"]
    sku_idx = graph.sku_id_to_idx[1001]
    action_idx = int(policy.active_action_idx[pair_idx].item())
    short_reorder, _ = policy.compute_reorder_levels(state.lead_time_forecast)
    state.inventory[0, node_idx, sku_idx] = short_reorder[0, pair_idx] + 1.0

    short_action = policy(state)[0, action_idx].item()
    state.lead_time_forecast.fill_(4.0)
    long_action = policy(state)[0, action_idx].item()

    assert short_action == 0.0
    assert long_action > 0.0


def test_only_active_primary_lines_receive_nonnegative_requests(policy, graph):
    state = _forecast_state(graph, batch_size=2, forecast_days=8.0)
    actions = policy(state)
    inactive_mask = ~policy.active_action_mask

    assert actions.shape == (2, graph.num_actions)
    assert actions.dtype == torch.float32
    assert (actions >= 0).all()
    assert (actions[:, inactive_mask] == 0).all()
    assert policy.inactive_primary_count > 0


def test_action_set_diagnostics_distinguish_inactive_primary_and_alternative_routes(
    policy,
    graph,
):
    valid_primary = policy.primary_action_idx >= 0
    primary_indices = policy.primary_action_idx[valid_primary]
    active_indices = policy.active_action_mask.nonzero(as_tuple=False).flatten()
    inactive_primary = valid_primary & (policy.demand_mean == 0)

    torch.testing.assert_close(
        active_indices,
        torch.sort(policy.active_action_idx).values,
    )
    assert policy.active_action_count == policy.active_action_idx.numel()
    assert policy.inactive_primary_count == int(inactive_primary.sum().item())
    assert policy.inactive_primary_count == (
        int(valid_primary.sum().item()) - policy.active_action_count
    )

    primary_mask = torch.zeros(graph.num_actions, dtype=torch.bool, device=graph.device)
    primary_mask[primary_indices] = True
    alternative_indices = (~primary_mask).nonzero(as_tuple=False).flatten()
    assert alternative_indices.numel() > 0
    assert not policy.active_action_mask[alternative_indices].any()
    assert graph.edge_sku_mask[
        graph.action_edge[alternative_indices],
        graph.action_sku[alternative_indices],
    ].all()


def test_policy_does_not_clip_over_requests_to_edge_bounds(policy, graph):
    state = _forecast_state(graph, batch_size=1, forecast_days=100.0)

    actions = policy(state)
    action_maximum = graph.edge_ship_bounds[graph.action_edge, 1]

    assert (actions > action_maximum.unsqueeze(0)).any()


def test_missing_forecast_is_rejected(policy, graph):
    state = SimState.zeros(batch_size=1, graph=graph, L_max=8, device="cpu")

    with pytest.raises(ValueError, match=r"requires state\.lead_time_forecast"):
        policy(state)


@pytest.mark.parametrize(
    ("forecast", "message"),
    [
        (torch.ones(1, 7, dtype=torch.int64), "dtype torch.float32"),
        (torch.zeros(1, 7, dtype=torch.float32), "only positive"),
        (torch.full((1, 7), float("nan"), dtype=torch.float32), "only finite"),
        (torch.ones(1, 6, dtype=torch.float32), "must have shape"),
    ],
)
def test_invalid_forecasts_are_rejected(policy, graph, forecast, message):
    state = SimState.zeros(batch_size=1, graph=graph, L_max=8, device="cpu")
    state.lead_time_forecast = forecast

    with pytest.raises(ValueError, match=message):
        policy(state)


def test_non_ts1_graph_has_no_identity_or_action_count_guard(policy, graph):
    assert graph.graph_name != "test_structure_1"
    assert graph.num_actions == 37
    assert 0 < policy.active_action_count < graph.num_actions
    assert policy(_forecast_state(graph, batch_size=1)).shape == (1, 37)


def test_primary_supply_cycle_is_rejected(graph, demand_sampler, cost_module):
    edge_src = graph.edge_src.clone()
    retailer_idx = graph.node_name_to_idx["retailer_0"]
    primary_edge_idx = graph.edge_id_to_idx["E-3"]
    edge_src[primary_edge_idx] = retailer_idx
    cyclic_graph = replace(graph, edge_src=edge_src)

    with pytest.raises(ValueError, match="cycle detected in primary-supply topology"):
        ForecastSSPolicy(cyclic_graph, demand_sampler, cost_module)


def test_nonpositive_active_cost_is_rejected(graph, demand_sampler, cost_module):
    invalid_cost_module = copy.copy(cost_module)
    invalid_cost_module._h = cost_module.holding_costs.clone()
    invalid_cost_module._h[graph.node_name_to_idx["retailer_0"], 0] = 0.0

    with pytest.raises(ValueError, match="active h values"):
        ForecastSSPolicy(graph, demand_sampler, invalid_cost_module)


def test_package_import_does_not_import_examples():
    script = """
import sys
from inventory_lab.policies import ForecastSSPolicy
assert ForecastSSPolicy.__module__ == 'inventory_lab.policies.forecast_ss'
assert not any(name == 'examples' or name.startswith('examples.') for name in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_DIR,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_setuptools_manifest_includes_installable_policy_package():
    project = tomllib.loads((PROJECT_DIR / "pyproject.toml").read_text())
    setuptools = project["tool"]["setuptools"]

    assert "inventory_lab.policies" in setuptools["packages"]
    assert setuptools["package-dir"]["inventory_lab.policies"] == "src/policies"
