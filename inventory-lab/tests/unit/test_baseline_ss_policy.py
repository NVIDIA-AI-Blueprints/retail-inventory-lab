# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused contract tests for the baseline SS policy."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml
from pydantic import ValidationError

from inventory_lab.config import ActualDemandConfig, ActualLeadTimeConfig, ObjectiveConfig
from inventory_lab.graph import compile_graph
from inventory_lab.policies import BaselineSSPolicy, build_policy
from inventory_lab.policies.baseline_ss import (
    _build_all_primary_actions,
    _build_retailer_incidence,
)
from inventory_lab.sim import CostParameters, ForecastMoments, PolicyInputs, SimState
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.transition import step as transition_step
from tests.scenario_fixtures import load_test_scenario_components

CONFIGS = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


@pytest.fixture
def components():
    graph = compile_graph(
        Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "scenarios" / "baseline" / "graph",
        device="cpu",
    )
    demand = DemandSampler(
        ActualDemandConfig.model_validate(_load(CONFIGS / "demand" / "normal_iid.yaml")),
        graph,
        "cpu",
    )
    lead_time = LeadTimeModule(
        ActualLeadTimeConfig.model_validate(_load(CONFIGS / "lead_times" / "stochastic.yaml")),
        graph,
        "cpu",
    )
    costs = CostModule(
        ObjectiveConfig.model_validate(_load(CONFIGS / "costs" / "baseline_costs.yaml")),
        graph,
        "cpu",
    )
    state = SimState.zeros(2, graph, lead_time.L_max, "cpu")
    resolve_policy_inputs(state, graph, demand, lead_time, costs)
    return graph, state, costs


def _active_line(policy: BaselineSSPolicy, graph, node: str, sku_id: int) -> int:
    node_idx = graph.node_name_to_idx[node]
    sku_idx = graph.sku_id_to_idx[sku_id]
    matches = torch.where(
        (policy.active_node_idx == node_idx) & (policy.active_sku_idx == sku_idx)
    )[0]
    assert matches.numel() == 1
    return int(matches.item())


def _costs_with(
    costs: CostParameters,
    **updates: torch.Tensor,
) -> CostParameters:
    values = {
        "holding": costs.holding,
        "lost_sales_penalty": costs.lost_sales_penalty,
        "fixed_order": costs.fixed_order,
        "variable_order": costs.variable_order,
        "shipping": costs.shipping,
    }
    values.update(updates)
    return CostParameters(**values)


def _controlled_inputs(
    graph,
    *,
    batch_size: int = 1,
    retailer_means: tuple[float, float] = (4.0, 0.0),
    retailer_sigmas: tuple[float, float] = (1.0, 0.0),
    lead_mu: float = 2.0,
    lead_sigma: float = 0.5,
    fixed: float = 2.0,
    holding: float = 1.0,
    penalty: float = 10.0,
    variable: float = 0.0,
    shipping: float = 0.0,
) -> PolicyInputs:
    sku_idx = graph.sku_id_to_idx[1001]
    demand_mu = torch.zeros(
        batch_size,
        graph.retailer_indices.numel(),
        graph.num_skus,
        dtype=torch.float32,
    )
    demand_sigma = torch.zeros_like(demand_mu)
    for retailer_pos, (mu, sigma) in enumerate(
        zip(retailer_means, retailer_sigmas, strict=True)
    ):
        demand_mu[:, retailer_pos, sku_idx] = mu
        demand_sigma[:, retailer_pos, sku_idx] = sigma
    lead_time_mu = torch.full(
        (batch_size, graph.num_edges),
        lead_mu,
        dtype=torch.float32,
    )
    lead_time_sigma = torch.full_like(lead_time_mu, lead_sigma)
    return PolicyInputs(
        demand_forecast=ForecastMoments(demand_mu, demand_sigma),
        lead_time_forecast=ForecastMoments(lead_time_mu, lead_time_sigma),
        costs=CostParameters(
            holding=torch.full(
                (graph.num_nodes, graph.num_skus),
                holding,
                dtype=torch.float32,
            ),
            lost_sales_penalty=torch.full(
                (graph.retailer_indices.numel(), graph.num_skus),
                penalty,
                dtype=torch.float32,
            ),
            fixed_order=torch.full(
                (graph.num_edges,),
                fixed,
                dtype=torch.float32,
            ),
            variable_order=torch.full(
                (graph.num_edges, graph.num_skus),
                variable,
                dtype=torch.float32,
            ),
            shipping=torch.full(
                (graph.num_edges, graph.num_skus),
                shipping,
                dtype=torch.float32,
            ),
        ),
    )


def test_factory_builds_graph_only_baseline_ss_policy() -> None:
    from inventory_lab.config import BaselineSSPolicyConfig

    graph = load_test_scenario_components("baseline", device="cpu").graph
    policy = build_policy(BaselineSSPolicyConfig(kind="baseline_ss_policy"), graph)
    assert isinstance(policy, BaselineSSPolicy)
    assert vars(policy).keys().isdisjoint({"demand_sampler", "cost_module", "forecast"})


def test_policy_config_uses_only_baseline_ss_kind() -> None:
    from inventory_lab.config import BaselineSSPolicyConfig

    config = BaselineSSPolicyConfig(kind="baseline_ss_policy")
    assert config.model_dump() == {"kind": "baseline_ss_policy"}
    with pytest.raises(ValidationError, match="baseline_ss_policy"):
        BaselineSSPolicyConfig.model_validate({"kind": "dynamic_ss_policy"})

def test_documented_formula_matches_hand_computation(components) -> None:
    graph, state, _ = components
    policy = BaselineSSPolicy(graph)
    line = _active_line(policy, graph, "retailer_0", 1001)
    q0, alpha, quantity, reorder, order_up_to = policy.compute_reorder_levels(state)
    assert state.policy_inputs is not None
    inputs = state.policy_inputs
    retailer_pos = 0
    sku_idx = graph.sku_id_to_idx[1001]
    edge_idx = int(policy.active_edge_idx[line])
    node_idx = graph.node_name_to_idx["retailer_0"]
    mu_d = inputs.demand_forecast.mu[:, retailer_pos, sku_idx]
    sigma_d = inputs.demand_forecast.sigma[:, retailer_pos, sku_idx]
    mu_l = inputs.lead_time_forecast.mu[:, edge_idx]
    fixed = inputs.costs.fixed_order[edge_idx]
    holding = inputs.costs.holding[node_idx, sku_idx]
    penalty = inputs.costs.lost_sales_penalty[retailer_pos, sku_idx]
    expected_q0 = torch.sqrt(2 * fixed * mu_d / holding)
    expected_alpha = (penalty * mu_d) / (
        penalty * mu_d + holding * expected_q0
    )
    expected_q = torch.ceil(expected_q0)
    expected_s = torch.ceil(
        mu_d * mu_l
        + torch.special.ndtri(expected_alpha) * sigma_d * torch.sqrt(mu_l)
    )
    torch.testing.assert_close(q0[:, line], expected_q0)
    torch.testing.assert_close(alpha[:, line], expected_alpha)
    torch.testing.assert_close(quantity[:, line], expected_q)
    torch.testing.assert_close(reorder[:, line], expected_s)
    torch.testing.assert_close(order_up_to[:, line], expected_s + expected_q)


def test_lead_time_sigma_does_not_change_reorder_levels_or_actions(components) -> None:
    graph, _, _ = components
    policy = BaselineSSPolicy(graph)
    state = SimState.zeros(2, graph, L_max=2, device="cpu")
    inputs = _controlled_inputs(graph, batch_size=2)
    lead_time_sigma = inputs.lead_time_forecast.sigma.clone()
    lead_time_sigma[0] = 0.0
    lead_time_sigma[1] = 9.0
    state.policy_inputs = PolicyInputs(
        inputs.demand_forecast,
        ForecastMoments(inputs.lead_time_forecast.mu, lead_time_sigma),
        inputs.costs,
    )

    reorder_levels = policy.compute_reorder_levels(state)
    actions = policy(state)

    for level in reorder_levels:
        torch.testing.assert_close(level[0], level[1], rtol=0.0, atol=0.0)
    torch.testing.assert_close(actions[0], actions[1], rtol=0.0, atol=0.0)


def test_warmed_configured_resolution_and_policy_avoid_scalar_extraction(
    components,
) -> None:
    graph, state, costs = components
    demand = DemandSampler(
        ActualDemandConfig.model_validate(_load(CONFIGS / "demand" / "normal_iid.yaml")),
        graph,
        "cpu",
    )
    lead_time = LeadTimeModule(
        ActualLeadTimeConfig.model_validate(_load(CONFIGS / "lead_times" / "stochastic.yaml")),
        graph,
        "cpu",
    )
    policy = BaselineSSPolicy(graph)
    resolve_policy_inputs(state, graph, demand, lead_time, costs)
    expected = policy(state).clone()

    with (
        patch.object(torch.Tensor, "item", side_effect=AssertionError("scalar extraction")),
        patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("tensor truth extraction")),
        patch.object(torch.Tensor, "cpu", side_effect=AssertionError("device-to-host copy")),
    ):
        resolve_policy_inputs(state, graph, demand, lead_time, costs)
        actual = policy(state)

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_external_validated_snapshot_keeps_policy_specific_failures(
    components,
) -> None:
    graph, state, costs = components
    demand = DemandSampler(
        ActualDemandConfig.model_validate(_load(CONFIGS / "demand" / "normal_iid.yaml")),
        graph,
        "cpu",
    )
    lead_time = LeadTimeModule(
        ActualLeadTimeConfig.model_validate(_load(CONFIGS / "lead_times" / "stochastic.yaml")),
        graph,
        "cpu",
    )
    assert state.policy_inputs is not None
    configured = state.policy_inputs

    class Provider:
        def resolve(self, _state: SimState) -> PolicyInputs:
            return PolicyInputs(
                configured.demand_forecast,
                configured.lead_time_forecast,
                _costs_with(
                    configured.costs,
                    fixed_order=torch.zeros_like(configured.costs.fixed_order),
                ),
            )

    resolve_policy_inputs(state, graph, demand, lead_time, costs, Provider())
    with pytest.raises(ValueError, match="positive-demand active K values"):
        BaselineSSPolicy(graph)(state)


@pytest.mark.parametrize(
    ("field", "symbol"),
    [
        ("fixed_order", "K"),
        ("holding", "h"),
        ("lost_sales_penalty", "p"),
    ],
)
def test_configured_trusted_snapshot_establishes_formula_cost_contract_once(
    components,
    field: str,
    symbol: str,
) -> None:
    graph, state, costs = components
    demand = DemandSampler(
        ActualDemandConfig.model_validate(_load(CONFIGS / "demand" / "normal_iid.yaml")),
        graph,
        "cpu",
    )
    lead_time = LeadTimeModule(
        ActualLeadTimeConfig.model_validate(_load(CONFIGS / "lead_times" / "stochastic.yaml")),
        graph,
        "cpu",
    )
    configured = costs.default_parameters
    costs._default_parameters = _costs_with(
        configured,
        **{field: torch.zeros_like(getattr(configured, field))},
    )
    resolve_policy_inputs(state, graph, demand, lead_time, costs)

    with pytest.raises(
        ValueError,
        match=rf"positive-demand active {symbol} values",
    ):
        BaselineSSPolicy(graph)(state)


def test_inclusive_boundary_and_all_pipeline_buckets_drive_only_primary(components) -> None:
    graph, state, _ = components
    policy = BaselineSSPolicy(graph)
    line = _active_line(policy, graph, "retailer_0", 1001)
    _, _, _, reorder, order_up_to = policy.compute_reorder_levels(state)
    node_idx = int(policy.active_node_idx[line])
    sku_idx = int(policy.active_sku_idx[line])
    edge_idx = int(policy.active_edge_idx[line])
    action_idx = int(policy.active_action_idx[line])
    state.inventory[:, node_idx, sku_idx] = reorder[:, line]
    actions = policy(state)
    torch.testing.assert_close(
        actions[:, action_idx],
        order_up_to[:, line] - reorder[:, line],
    )
    state.pipeline[:, edge_idx, sku_idx, -1] = 1
    actions = policy(state)
    assert torch.equal(actions[:, action_idx], torch.zeros(2))
    same_line_actions = torch.where(
        (graph.edge_dst[graph.action_edge] == node_idx)
        & (graph.action_sku == sku_idx)
    )[0]
    alternate_actions = same_line_actions[same_line_actions != action_idx]
    assert torch.equal(
        actions[:, alternate_actions],
        torch.zeros(2, alternate_actions.numel()),
    )


def test_zero_demand_rows_emit_zero_and_cost_sensitivity_is_exact(components) -> None:
    graph, state, _ = components
    policy = BaselineSSPolicy(graph)
    assert state.policy_inputs is not None
    base = state.policy_inputs
    base_actions = policy(state)

    zero_inputs = PolicyInputs(
        ForecastMoments(
            torch.zeros_like(base.demand_forecast.mu),
            torch.zeros_like(base.demand_forecast.sigma),
        ),
        base.lead_time_forecast,
        base.costs,
    )
    state.policy_inputs = zero_inputs
    assert torch.equal(policy(state), torch.zeros_like(base_actions))

    changed_costs = CostParameters(
        holding=base.costs.holding * 2,
        lost_sales_penalty=base.costs.lost_sales_penalty * 3,
        fixed_order=base.costs.fixed_order * 4,
        variable_order=base.costs.variable_order + 99,
        shipping=base.costs.shipping + 77,
    )
    state.policy_inputs = PolicyInputs(
        base.demand_forecast,
        base.lead_time_forecast,
        changed_costs,
    )
    changed_actions = policy(state)
    assert not torch.equal(changed_actions, base_actions)

    per_unit_only = CostParameters(
        holding=base.costs.holding,
        lost_sales_penalty=base.costs.lost_sales_penalty,
        fixed_order=base.costs.fixed_order,
        variable_order=base.costs.variable_order + 99,
        shipping=base.costs.shipping + 77,
    )
    state.policy_inputs = PolicyInputs(
        base.demand_forecast,
        base.lead_time_forecast,
        per_unit_only,
    )
    torch.testing.assert_close(policy(state), base_actions)


def test_missing_snapshot_and_invalid_positive_demand_cost_fail(components) -> None:
    graph, state, _ = components
    policy = BaselineSSPolicy(graph)
    state.policy_inputs = None
    with pytest.raises(ValueError, match=r"state\.policy_inputs"):
        policy(state)


def test_primary_edge_uses_priority_then_edge_index_tie_break(components) -> None:
    graph, _, _ = components
    node_idx = graph.node_name_to_idx["retailer_1"]
    sku_idx = graph.sku_id_to_idx[1001]
    higher_index_edge = graph.edge_id_to_idx["E-5"]
    lower_index_edge = graph.edge_id_to_idx["E-4"]

    baseline = BaselineSSPolicy(graph)
    assert int(baseline.primary_edge_idx[node_idx, sku_idx]) == higher_index_edge

    priority = graph.edge_priority.clone()
    priority[lower_index_edge] = priority[higher_index_edge] - 1
    priority_policy = BaselineSSPolicy(replace(graph, edge_priority=priority))
    assert int(priority_policy.primary_edge_idx[node_idx, sku_idx]) == lower_index_edge

    priority[lower_index_edge] = priority[higher_index_edge]
    tie_policy = BaselineSSPolicy(replace(graph, edge_priority=priority))
    assert lower_index_edge < higher_index_edge
    assert int(tie_policy.primary_edge_idx[node_idx, sku_idx]) == lower_index_edge


def test_upstream_rollup_adds_means_variances_and_uses_max_penalty(
    components,
) -> None:
    graph, _, _ = components
    priority = graph.edge_priority.clone()
    priority[graph.edge_id_to_idx["E-4"]] = 0
    graph = replace(graph, edge_priority=priority)
    policy = BaselineSSPolicy(graph)
    state = SimState.zeros(2, graph, L_max=2, device="cpu")
    inputs = _controlled_inputs(graph, batch_size=2)
    sku_idx = graph.sku_id_to_idx[1001]
    inputs.demand_forecast.mu[0, :, sku_idx] = torch.tensor([2.0, 5.0])
    inputs.demand_forecast.sigma[0, :, sku_idx] = torch.tensor([3.0, 4.0])
    inputs.demand_forecast.mu[1, :, sku_idx] = torch.tensor([7.0, 11.0])
    inputs.demand_forecast.sigma[1, :, sku_idx] = torch.tensor([1.0, 2.0])
    penalties = inputs.costs.lost_sales_penalty.clone()
    penalties[:, sku_idx] = torch.tensor([7.0, 13.0])
    state.policy_inputs = PolicyInputs(
        inputs.demand_forecast,
        inputs.lead_time_forecast,
        _costs_with(inputs.costs, lost_sales_penalty=penalties),
    )

    line = _active_line(policy, graph, "warehouse_0", 1001)
    q0, alpha, quantity, reorder, order_up_to = policy.compute_reorder_levels(state)
    edge_idx = int(policy.active_edge_idx[line])
    node_idx = graph.node_name_to_idx["warehouse_0"]
    mu_d = torch.tensor([7.0, 18.0])
    variance_d = torch.tensor([25.0, 5.0])
    fixed = state.policy_inputs.costs.fixed_order[edge_idx]
    holding = state.policy_inputs.costs.holding[node_idx, sku_idx]
    penalty = torch.tensor(13.0)
    expected_q0 = torch.sqrt(2.0 * fixed * mu_d / holding)
    expected_alpha = (penalty * mu_d) / (
        penalty * mu_d + holding * expected_q0
    )
    lead_mu = state.policy_inputs.lead_time_forecast.mu[:, edge_idx]
    expected_reorder = torch.ceil(
        mu_d * lead_mu
        + torch.special.ndtri(expected_alpha)
        * torch.sqrt(variance_d)
        * torch.sqrt(lead_mu)
    )
    torch.testing.assert_close(q0[:, line], expected_q0)
    torch.testing.assert_close(alpha[:, line], expected_alpha)
    torch.testing.assert_close(quantity[:, line], torch.ceil(expected_q0))
    torch.testing.assert_close(reorder[:, line], expected_reorder)
    torch.testing.assert_close(
        order_up_to[:, line],
        expected_reorder + torch.ceil(expected_q0),
    )
    assert not torch.equal(order_up_to[0, line], order_up_to[1, line])


def test_alpha_uses_float32_bounds_and_extreme_overflow_raises(components) -> None:
    graph, _, _ = components
    policy = BaselineSSPolicy(graph)
    state = SimState.zeros(1, graph, L_max=2, device="cpu")
    line = _active_line(policy, graph, "retailer_0", 1001)
    finfo = torch.finfo(torch.float32)

    state.policy_inputs = _controlled_inputs(
        graph,
        fixed=1.0,
        holding=1e20,
        penalty=finfo.tiny,
        lead_sigma=0.0,
    )
    _, alpha, _, _, _ = policy.compute_reorder_levels(state)
    assert alpha[0, line] == finfo.tiny
    assert torch.isfinite(policy(state)).all()

    state.policy_inputs = _controlled_inputs(
        graph,
        fixed=1e-20,
        holding=1e-20,
        penalty=1e20,
        lead_sigma=0.0,
    )
    _, alpha, _, _, _ = policy.compute_reorder_levels(state)
    assert alpha[0, line] == 1.0 - finfo.eps
    assert torch.isfinite(policy(state)).all()

    state.policy_inputs = _controlled_inputs(
        graph,
        retailer_means=(finfo.max, 0.0),
        retailer_sigmas=(0.0, 0.0),
        fixed=finfo.max,
        holding=finfo.tiny,
        penalty=1.0,
        lead_sigma=0.0,
    )
    with pytest.raises(ValueError, match=r"baseline SS q0"):
        policy(state)


def test_k_h_and_p_independently_change_controlled_actions(components) -> None:
    graph, _, _ = components
    policy = BaselineSSPolicy(graph)
    state = SimState.zeros(1, graph, L_max=2, device="cpu")
    line = _active_line(policy, graph, "retailer_0", 1001)
    action_idx = int(policy.active_action_idx[line])
    base = _controlled_inputs(graph)
    state.policy_inputs = base
    base_action = policy(state)[0, action_idx]

    for field, scale in (
        ("fixed_order", 4.0),
        ("holding", 4.0),
        ("lost_sales_penalty", 10.0),
    ):
        changed = getattr(base.costs, field) * scale
        state.policy_inputs = PolicyInputs(
            base.demand_forecast,
            base.lead_time_forecast,
            _costs_with(base.costs, **{field: changed}),
        )
        assert policy(state)[0, action_idx] != base_action


def test_per_unit_cost_forecasts_leave_actions_and_charged_costs_unchanged(
    components,
) -> None:
    graph, _, cost_module = components
    demand_sampler = DemandSampler(
        ActualDemandConfig.model_validate(_load(CONFIGS / "demand" / "normal_iid.yaml")),
        graph,
        "cpu",
    )
    lead_time_module = LeadTimeModule(
        ActualLeadTimeConfig.model_validate(_load(CONFIGS / "lead_times" / "fixed.yaml")),
        graph,
        "cpu",
    )
    policy = BaselineSSPolicy(graph)
    base = _controlled_inputs(graph)
    changed = PolicyInputs(
        base.demand_forecast,
        base.lead_time_forecast,
        _costs_with(
            base.costs,
            variable_order=base.costs.variable_order + 5.0,
            shipping=base.costs.shipping + 7.0,
        ),
    )
    base_state = SimState.zeros(1, graph, lead_time_module.L_max, "cpu")
    changed_state = SimState.zeros(1, graph, lead_time_module.L_max, "cpu")
    base_state.policy_inputs = base
    changed_state.policy_inputs = changed
    base_actions = policy(base_state)
    changed_actions = policy(changed_state)
    torch.testing.assert_close(changed_actions, base_actions)

    demand = torch.zeros(
        1,
        graph.retailer_indices.numel(),
        graph.num_skus,
        dtype=torch.float32,
    )
    lead_times = torch.ones(
        graph.num_edges,
        graph.num_skus,
        dtype=torch.int64,
    )
    base_reward = transition_step(
        base_state,
        base_actions,
        graph,
        demand_sampler,
        lead_time_module,
        episode_length=1,
        cost_module=cost_module,
        demand_override=demand,
        lead_time_override=lead_times,
    )
    changed_reward = transition_step(
        changed_state,
        changed_actions,
        graph,
        demand_sampler,
        lead_time_module,
        episode_length=1,
        cost_module=cost_module,
        demand_override=demand,
        lead_time_override=lead_times,
    )
    torch.testing.assert_close(changed_state.costs[:, :3], base_state.costs[:, :3])
    torch.testing.assert_close(changed_state.costs[:, 3:], base_state.costs[:, 3:])
    torch.testing.assert_close(changed_reward, base_reward)


@pytest.mark.parametrize(
    ("field", "symbol"),
    [
        ("fixed_order", "K"),
        ("holding", "h"),
        ("lost_sales_penalty", "p"),
    ],
)
def test_positive_demand_requires_positive_formula_costs(
    components,
    field: str,
    symbol: str,
) -> None:
    graph, _, _ = components
    policy = BaselineSSPolicy(graph)
    state = SimState.zeros(1, graph, L_max=2, device="cpu")
    inputs = _controlled_inputs(graph)
    state.policy_inputs = PolicyInputs(
        inputs.demand_forecast,
        inputs.lead_time_forecast,
        _costs_with(
            inputs.costs,
            **{field: torch.zeros_like(getattr(inputs.costs, field))},
        ),
    )
    with pytest.raises(
        ValueError,
        match=rf"positive-demand active {symbol} values",
    ):
        policy(state)


@pytest.fixture
def topology_graph(device):
    """Small branching graph with sparse eligibility and competing supply paths."""
    graph = compile_graph(
        Path(__file__).resolve().parents[1] / "fixtures/scenarios/baseline/graph",
        device=device,
    )
    return replace(
        graph,
        num_edges=6,
        num_skus=3,
        num_actions=11,
        edge_src=torch.tensor([0, 0, 1, 1, 2, 1], device=device),
        edge_dst=torch.tensor([1, 2, 2, 3, 4, 4], device=device),
        edge_priority=torch.tensor([0, 0, 0, 0, 1, 1], device=device),
        edge_sku_mask=torch.tensor(
            [[1, 1, 1], [1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 1, 0], [1, 0, 1]],
            dtype=torch.bool,
            device=device,
        ),
        action_edge=torch.tensor([0, 0, 0, 1, 2, 3, 3, 4, 4, 5, 5], device=device),
        action_sku=torch.tensor([0, 1, 2, 0, 1, 0, 1, 0, 1, 0, 2], device=device),
        inbound_edges=torch.tensor(
            [[-1, -1], [0, -1], [1, 2], [3, -1], [4, 5]],
            device=device,
        ),
    )


@pytest.mark.parametrize("reachability", ["branching", "disconnected", "no_retailers"])
def test_topology_tensors_match_explicit_expectations(topology_graph, reachability):
    graph = topology_graph
    if reachability == "disconnected":
        graph = replace(graph, inbound_edges=torch.full_like(graph.inbound_edges, -1))
    elif reachability == "no_retailers":
        graph = replace(graph, retailer_indices=graph.retailer_indices[:0])
    policy = BaselineSSPolicy(graph)
    primary = [[-1, -1, -1], [0, 1, 2], [3, 4, -1], [5, 6, -1], [7, 8, 10]]
    edges = [[-1, -1, -1], [0, 0, 0], [1, 2, -1], [3, 3, -1], [4, 4, 5]]
    incidence = torch.tensor(
        [
            [[0, 0, 0], [0, 0, 0]],
            [[1, 1, 0], [0, 1, 1]],
            [[0, 0, 0], [1, 1, 0]],
            [[1, 1, 0], [0, 0, 0]],
            [[0, 0, 0], [1, 1, 1]],
        ],
        dtype=torch.bool,
    )
    if reachability == "disconnected":
        primary = [[-1] * 3 for _ in range(5)]
        edges = [[-1] * 3 for _ in range(5)]
        incidence.zero_()
    elif reachability == "no_retailers":
        incidence = incidence[:, :0, :]
    active = reachability == "branching"
    expected = {
        "_primary_action_idx": torch.tensor(primary),
        "_primary_edge_idx": torch.tensor(edges),
        "_retailer_incidence": incidence,
        "_active_node_idx": torch.tensor([1, 1, 1, 2, 2, 3, 3, 4, 4, 4] if active else [], dtype=torch.int64),
        "_active_sku_idx": torch.tensor([0, 1, 2, 0, 1, 0, 1, 0, 1, 2] if active else [], dtype=torch.int64),
        "_active_action_idx": torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 10] if active else [], dtype=torch.int64),
        "_active_edge_idx": torch.tensor([0, 0, 0, 1, 2, 3, 3, 4, 4, 5] if active else [], dtype=torch.int64),
        "_active_retailer_mask": torch.tensor(
            [
                [1, 0],
                [1, 1],
                [0, 1],
                [0, 1],
                [0, 1],
                [1, 0],
                [1, 0],
                [0, 1],
                [0, 1],
                [0, 1],
            ],
            dtype=torch.bool,
        )
        if active
        else torch.empty((0, incidence.shape[1]), dtype=torch.bool),
    }
    for name, value in expected.items():
        actual = getattr(policy, name)
        assert actual.device == graph.device
        torch.testing.assert_close(actual.cpu(), value, rtol=0, atol=0)
    assert policy.active_action_count == (10 if active else 0)


def test_topology_missing_action_error(topology_graph):
    graph = replace(
        topology_graph,
        action_edge=topology_graph.action_edge[1:],
        action_sku=topology_graph.action_sku[1:],
        num_actions=10,
    )
    with pytest.raises(ValueError, match="eligible primary edge/SKU is missing"):
        _build_all_primary_actions(graph)


@pytest.mark.parametrize("failure", ["cycle", "invalid_edge"])
def test_topology_incidence_errors(topology_graph, failure):
    graph = topology_graph
    policy = BaselineSSPolicy(graph)
    primary_edges = policy.primary_edge_idx.clone()
    if failure == "cycle":
        # Retailer 3's primary edge now loops back to itself.
        sources = graph.edge_src.clone()
        sources[3] = 3
        graph = replace(graph, edge_src=sources)
        message = "cycle detected in primary-supply topology"
    else:
        primary_edges[3, 0] = graph.num_edges
        message = "primary action resolved to an invalid edge index"
    with pytest.raises(ValueError, match=message):
        _build_retailer_incidence(graph, policy.primary_action_idx, primary_edges)
