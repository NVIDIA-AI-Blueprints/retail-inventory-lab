# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent topology, arithmetic and public execution oracles for retail v1."""

from fractions import Fraction
from math import ceil, isfinite, sqrt
from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config import (
    EvaluationProtocol,
    RuntimeConfig,
    load_scenario_components,
    scenario_components_digest,
)
from inventory_lab.evaluation import build_scenario_manifest, run_scenario_evaluation, save_results
from inventory_lab.policies.baseline_ss import BaselineSSPolicy
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.randomness import make_named_generator
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step

SCENARIO = "retail_18n_100sku_v1"
FACTORS = [Fraction(3, 4), Fraction(9, 10), Fraction(11, 10), Fraction(5, 4)] * 2
PMFS = {
    ("supplier", 1): {5: 0.10, 7: 0.60, 10: 0.25, 14: 0.05},
    ("supplier", 2): {3: 0.20, 5: 0.65, 8: 0.15},
    ("dc", 1): {1: 0.15, 2: 0.70, 4: 0.15},
    ("dc", 2): {2: 0.20, 3: 0.65, 5: 0.15},
    ("warehouse", 1): {1: 0.85, 2: 0.12, 4: 0.03},
    ("warehouse", 2): {1: 0.55, 2: 0.35, 4: 0.10},
}


@pytest.fixture
def retail():
    return load_scenario_components(SCENARIO, device="cpu")


def _sku_moments(sku):
    offset = (sku - 1) % 50
    if offset < 10:
        return Fraction(8) + Fraction(12 * offset, 9), 12
    if offset < 35:
        return Fraction(2) + Fraction(5 * (offset - 10), 24), 4
    return Fraction(1, 10) + Fraction(9 * (offset - 35), 140), Fraction(1, 2)


def test_topology_assortment_and_every_primary_supply_path(retail):
    graph = retail.graph
    assert (graph.num_nodes, graph.num_edges, graph.num_skus, graph.num_actions) == (18, 32, 100, 2800)
    assert set(graph.node_id_to_idx) == set(range(1, 19))
    assert set(graph.sku_id_to_idx) == set(range(1, 101))
    assert graph.supplier_mask.sum() == 4 and graph.retailer_mask.sum() == 8
    policy = BaselineSSPolicy(graph)
    assert policy.active_action_count == 1400
    assert (policy.primary_action_idx[~graph.supplier_mask] >= 0).all()
    assert (policy.primary_action_idx[graph.supplier_mask] == -1).all()
    expected_pairs = (
        {(s, d) for s in range(1, 5) for d in (5, 6)}
        | {(d, w) for d in (5, 6) for w in range(7, 11)}
        | {(w, s) for w in (7, 8) for s in range(11, 15)}
        | {(w, s) for w in (9, 10) for s in range(15, 19)}
    )
    assert {(int(s) + 1, int(d) + 1) for s, d in zip(graph.edge_src, graph.edge_dst, strict=True)} == expected_pairs
    for edge in range(32):
        source, dest = int(graph.edge_src[edge]) + 1, int(graph.edge_dst[edge]) + 1
        expected_skus = set(range(1, 51)) if source <= 2 else set(range(51, 101)) if source <= 4 else set(range(1, 101))
        actual_skus = {k for k, idx in graph.sku_id_to_idx.items() if graph.edge_sku_mask[edge, idx]}
        assert actual_skus == expected_skus
        if source <= 4:
            primary = source in (1, 3)
        elif source <= 6:
            primary = source == (5 if dest < 9 else 6)
        else:
            primary = source == 7 + (dest - 11) // 2
        assert graph.edge_priority[edge] == (1 if primary else 2)
        assert graph.lane_types[edge] == (0 if source <= 4 else 1)
    for node in range(4, 18):
        inbound = graph.edge_dst == node
        assert (graph.edge_sku_mask[inbound].sum(0) == 2).all()
    for store in range(10, 18):
        for sku in range(100):
            node = store
            visited = []
            while not graph.supplier_mask[node]:
                visited.append(node)
                assert len(visited) <= 3
                edge = int(policy.primary_edge_idx[node, sku])
                assert graph.edge_sku_mask[edge, sku]
                node = int(graph.edge_src[edge])
            assert len(visited) == 3
            assert node == (0 if sku < 50 else 2)


def test_demand_initial_inventory_and_cost_arithmetic(retail):
    graph = retail.graph
    demand = retail.scenario.demand
    assert set(demand.target_nodes) == {f"retailer_{i}" for i in range(8)}
    assert sum(len(node.per_sku) for node in demand.target_nodes.values()) == 800
    expected_mu = torch.zeros(8, 100)
    expected_std = torch.zeros(8, 100)
    for sku in range(1, 101):
        base, r = _sku_moments(sku)
        for store, factor in enumerate(FACTORS):
            mean = base * factor
            expected_mu[store, sku - 1] = float(mean)
            expected_std[store, sku - 1] = sqrt(mean + mean**2 / r)
        for node in range(4, 18):
            if node < 6:
                days, downstream = 14, range((node - 4) * 4, (node - 4) * 4 + 4)
            elif node < 10:
                days, downstream = 7, range((node - 6) * 2, (node - 6) * 2 + 2)
            else:
                days, downstream = 4, [node - 10]
            expected = ceil(days * base * sum(FACTORS[s] for s in downstream))
            assert retail.initial_inventory_template[node, sku - 1] == expected
    torch.testing.assert_close(retail.demand_sampler.mu, expected_mu)
    torch.testing.assert_close(retail.demand_sampler.sigma, expected_std)
    assert expected_mu.sum().item() == pytest.approx(4172)
    assert retail.scenario.supplier.mode == "uncapacitated" and retail.scenario.supplier.infinite_stock
    assert graph.capacity_pools.pool_daily_cap.numel() == 0
    assert (graph.edge_ship_bounds[:, 0] == 0).all() and graph.edge_ship_bounds[:, 1].isinf().all()
    costs = retail.cost_module.actual_parameters
    assert (costs.holding[4:6] == 0.01).all()
    assert (costs.holding[6:10] == 0.02).all()
    assert (costs.holding[10:] == 0.04).all()
    assert (costs.lost_sales_penalty == 10).all()
    assert (costs.variable_order == 0).all() and (graph.edge_fixed_costs == 0).all()
    for edge in range(32):
        src, dst = int(graph.edge_src[edge]), int(graph.edge_dst[edge])
        fixed = 2 if dst < 6 else 1 if dst < 10 else 0.5
        shipping = (0.5 if src < 4 else 0.2 if src < 6 else 0.1) * int(graph.edge_priority[edge])
        assert costs.fixed_order[edge] == fixed
        torch.testing.assert_close(
            costs.shipping[edge, graph.edge_sku_mask[edge]],
            torch.full_like(costs.shipping[edge, graph.edge_sku_mask[edge]], shipping),
        )


def test_configured_moments_match_each_authored_lane_role(retail):
    graph = retail.graph
    module = retail.lead_time_module
    assert module.L_max == 14 and retail.scenario.lead_time.sampling_scope == "edge_day"
    for edge in range(32):
        source = graph.node_idx_to_name[int(graph.edge_src[edge])].split("_")[0]
        pmf = PMFS[source, int(graph.edge_priority[edge])]
        expected_mean = sum(day * p for day, p in pmf.items())
        expected_std = sqrt(sum(p * (day - expected_mean) ** 2 for day, p in pmf.items()))
        assert module.mu_e[edge].item() == pytest.approx(expected_mean)
        assert module.sigma_e[edge].item() == pytest.approx(expected_std)
        # Check the entire law as well as its moments, after default/override resolution.
        edge_id = f"E-{edge + 1}"
        group = "INBOUND" if source == "supplier" else "DELIVERY"
        config = retail.scenario.lead_time
        parameters = config.edge_overrides.get(edge_id, config.edge_groups[group])
        assert parameters.probabilities == pmf
    state = SimState.zeros(2, graph, 14, "cpu", retail.initial_inventory_template)
    for _ in range(3):
        resolve_policy_inputs(state, graph, retail.demand_sampler, module, retail.cost_module)
        inputs = state.policy_inputs
        torch.testing.assert_close(inputs.demand_forecast.mu[0], retail.demand_sampler.mu)
        torch.testing.assert_close(inputs.demand_forecast.sigma[0], retail.demand_sampler.sigma)
        torch.testing.assert_close(inputs.lead_time_forecast.mu[0], module.mu_e)
        torch.testing.assert_close(inputs.lead_time_forecast.sigma[0], module.sigma_e)
        step(
            state,
            torch.zeros(2, 2800),
            graph,
            retail.demand_sampler,
            module,
            episode_length=4,
            cost_module=retail.cost_module,
            generator=make_named_generator(81, "demand", "cpu"),
        )
        assert torch.isfinite(state.inventory).all() and (state.inventory >= 0).all()


@pytest.mark.parametrize("rank", [1, 2], ids=["primary", "alternate"])
def test_requested_routes_ship_at_every_tier_with_actual_charges(retail, rank):
    graph = retail.graph
    state = SimState.zeros(1, graph, 14, "cpu", retail.initial_inventory_template)
    resolve_policy_inputs(state, graph, retail.demand_sampler, retail.lead_time_module, retail.cost_module)

    # A test-only policy sends one unit on every eligible line of this rank.
    def request_rank(current):
        return (graph.edge_priority[graph.action_edge] == rank).float().expand(current.inventory.shape[0], -1)

    action = request_rank(state)
    step(
        state,
        action,
        graph,
        retail.demand_sampler,
        retail.lead_time_module,
        episode_length=2,
        cost_module=retail.cost_module,
        generator=make_named_generator(27, "demand", "cpu"),
    )
    expected = graph.edge_sku_mask.float() * (graph.edge_priority == rank).unsqueeze(1)
    torch.testing.assert_close(state.realized_shipments[0], expected)
    torch.testing.assert_close(state.pipeline.sum(-1)[0], expected)
    # 200 DC, 400 warehouse, 800 store lines; fixed charge is per positive SKU flow.
    assert state.costs[0, 2].item() == 1200
    assert state.costs[0, 3].item() == 0
    assert state.costs[0, 4].item() == pytest.approx(260 * rank)


def test_public_evaluation_replays_and_saves_identity(retail, tmp_path):
    protocol = EvaluationProtocol(
        num_episodes=3,
        episode_seeds=[3101, 3102, 3103],
        warmup_steps=1,
        measurement_steps=3,
        metrics=["total_cost", "fill_rate"],
    )
    runtime = RuntimeConfig(device="cpu", num_envs=2)

    def evaluate():
        return run_scenario_evaluation(
            scenario_components=retail,
            policy=BaselineSSPolicy(retail.graph),
            runtime=runtime,
            evaluation_protocol=protocol,
            horizon=4,
            store_trajectories=True,
            include_node_sku_records=False,
        )

    first, second = evaluate(), evaluate()
    assert first.episode_records == second.episode_records
    assert len(first.episode_records) == 3
    for record in first.episode_records:
        assert isfinite(record["total_cost"]) and record["total_cost"] > 0
        assert 0 <= record["fill_rate"] <= 1
    for left, right in zip(first.rollout_results, second.rollout_results, strict=True):
        for name in left.trajectories:
            torch.testing.assert_close(left.trajectories[name], right.trajectories[name], rtol=0, atol=0)
    identity = first.metadata["execution_identity"]
    assert first.metadata["scenario_reference"] == {"id": SCENARIO}
    assert identity["source_scenario_digest"] == retail.scenario.digest
    assert identity["execution_digest"] == scenario_components_digest(retail)
    saved = save_results(
        first,
        output_dir=tmp_path,
        manifest=build_scenario_manifest(
            scenario_components=retail,
            execution_identity=identity,
            runtime=runtime,
            evaluation_protocol=protocol,
            base_seed=42,
            horizon=4,
        ),
    )
    assert saved is not None
    # Verify serialized identities rather than merely checking that files exist.
    serialized = "\n".join(p.read_text() for p in tmp_path.rglob("*.json"))
    assert retail.scenario.digest in serialized and identity["execution_digest"] in serialized


def test_suggested_protocol_uses_a_year_after_warmup():
    path = Path(__file__).resolve().parents[3] / "examples/configs/evaluation/gnn_retail18_confirmation.yaml"
    protocol = EvaluationProtocol.model_validate(yaml.safe_load(path.read_text()))
    assert protocol.warmup_steps == 60 and protocol.measurement_steps == 365
    assert len(protocol.episode_seeds) == 16
    protocol.validate_for_execution(horizon=425, world_size=1)
