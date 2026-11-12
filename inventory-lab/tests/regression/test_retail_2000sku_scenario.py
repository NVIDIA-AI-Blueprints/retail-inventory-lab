# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent oracles for the three-tier, 2,000-SKU packaged scenario."""

from fractions import Fraction
from math import ceil, sqrt
from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config import EvaluationProtocol, RuntimeConfig, load_scenario_components
from inventory_lab.config.policy import ActionConfig, ObservationConstructionConfig
from inventory_lab.envs.vec_env import InventoryVecEnv
from inventory_lab.evaluation import run_scenario_evaluation
from inventory_lab.policies import BaselineSSPolicy
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step

SCENARIO = "constrained_economic_sku_classes"
FACTORS = [Fraction(3, 4), Fraction(9, 10), Fraction(11, 10), Fraction(5, 4)]


@pytest.fixture(scope="module")
def retail():
    return load_scenario_components(SCENARIO, device="cpu")


def test_assortment_routes_and_primary_paths(retail):
    g = retail.graph
    assert (g.num_nodes, g.num_edges, g.num_skus, g.num_actions) == (10, 16, 2000, 24000)
    assert set(g.node_id_to_idx) == set(range(1, 11))
    assert set(g.sku_id_to_idx) == set(range(1, 2001))
    assert g.supplier_mask.sum() == 4 and g.retailer_mask.sum() == 4
    assert set(g.node_idx_to_name.values()) == (
        {f"supplier_{i}" for i in range(4)} | {f"dc_{i}" for i in range(2)} | {f"retailer_{i}" for i in range(4)}
    )
    expected_routes = {(s, d) for s in range(4) for d in (4, 5)} | {(d, s) for d in (4, 5) for s in range(6, 10)}
    assert set(zip(g.edge_src.tolist(), g.edge_dst.tolist(), strict=True)) == expected_routes
    for e in range(g.num_edges):
        src, dst = int(g.edge_src[e]), int(g.edge_dst[e])
        expected = torch.zeros(2000, dtype=torch.bool)
        expected[:1000] = src < 2 or src >= 4
        expected[1000:] = src >= 2
        torch.testing.assert_close(g.edge_sku_mask[e], expected)
        primary = src in (0, 2) if src < 4 else src == (4 if dst < 8 else 5)
        assert g.edge_priority[e] == (1 if primary else 2)
    policy = BaselineSSPolicy(g)
    assert policy.active_action_count == 12000
    for node in range(4, 10):
        assert (g.edge_sku_mask[g.edge_dst == node].sum(0) == 2).all()
        assert (policy.primary_action_idx[node] >= 0).all()
    for store in range(6, 10):
        dc = g.edge_src[policy.primary_edge_idx[store]]
        assert (dc == (4 if store < 8 else 5)).all()
        supplier_edges = policy.primary_edge_idx[dc, torch.arange(2000)]
        torch.testing.assert_close(g.edge_src[supplier_edges], torch.tensor([0] * 1000 + [2] * 1000))


def test_all_demand_and_initial_inventory_values(retail):
    assert set(retail.scenario.demand.target_nodes) == {f"retailer_{i}" for i in range(4)}
    assert sum(len(x.per_sku) for x in retail.scenario.demand.target_nodes.values()) == 8000
    means, stds = torch.empty(4, 2000), torch.empty(4, 2000)
    inventory = torch.empty(6, 2000)
    # Independent class interpolation, including both endpoints in each supplier group.
    base_means = []
    for count, low, high, dispersion in [
        (200, Fraction(8), Fraction(20), 12),
        (500, Fraction(2), Fraction(7), 4),
        (300, Fraction(1, 10), Fraction(1), Fraction(1, 2)),
    ]:
        base_means.extend((low + (high - low) * i / (count - 1), dispersion) for i in range(count))
    for k, (base, dispersion) in enumerate(base_means * 2):
        for store, factor in enumerate(FACTORS):
            mu = base * factor
            means[store, k], stds[store, k] = float(mu), sqrt(mu + mu * mu / dispersion)
            inventory[store + 2, k] = ceil(4 * mu)
        for dc in range(2):
            inventory[dc, k] = ceil(14 * base * sum(FACTORS[dc * 2 : dc * 2 + 2]))
    torch.testing.assert_close(retail.demand_sampler.mu, means)
    torch.testing.assert_close(retail.demand_sampler.sigma, stds)
    torch.testing.assert_close(retail.initial_inventory_template[4:], inventory, rtol=0, atol=0)
    assert means.sum().item() == pytest.approx(41720)
    assert retail.scenario.supplier.infinite_stock
    assert retail.graph.capacity_pools.pool_daily_cap.numel() == 6


@pytest.mark.parametrize("rank", [1, 2])
def test_lane_laws_forecasts_and_actual_shipments(retail, rank):
    g, lt = retail.graph, retail.lead_time_module
    pmfs = {
        (True, 1): {5: 0.10, 7: 0.60, 10: 0.25, 14: 0.05},
        (True, 2): {3: 0.20, 5: 0.65, 8: 0.15},
        (False, 1): {1: 0.15, 2: 0.70, 4: 0.15},
        (False, 2): {2: 0.20, 3: 0.65, 5: 0.15},
    }
    for e in range(16):
        inbound = int(g.edge_src[e]) < 4
        pmf = pmfs[inbound, int(g.edge_priority[e])]
        config = retail.scenario.lead_time
        assert (
            config.edge_overrides.get(
                f"E-{e + 1}", config.edge_groups["INBOUND" if inbound else "DELIVERY"]
            ).probabilities
            == pmf
        )
        mean = sum(day * prob for day, prob in pmf.items())
        assert lt.mu_e[e].item() == pytest.approx(mean)
        assert lt.sigma_e[e].item() == pytest.approx(sqrt(sum(prob * (day - mean) ** 2 for day, prob in pmf.items())))
    state = SimState.zeros(1, g, lt.L_max, "cpu", retail.initial_inventory_template)
    resolve_policy_inputs(state, g, retail.demand_sampler, lt, retail.cost_module)
    torch.testing.assert_close(state.policy_inputs.demand_forecast.mu[0], retail.demand_sampler.mu)
    torch.testing.assert_close(state.policy_inputs.lead_time_forecast.mu[0], lt.mu_e)
    action = (g.edge_priority[g.action_edge] == rank).float().unsqueeze(0)
    step(
        state,
        action,
        g,
        retail.demand_sampler,
        lt,
        episode_length=2,
        cost_module=retail.cost_module,
        generator=torch.Generator().manual_seed(42),
    )
    expected = g.edge_sku_mask.float() * (g.edge_priority == rank).unsqueeze(1)
    torch.testing.assert_close(state.realized_shipments[0], expected)
    torch.testing.assert_close(state.pipeline.sum(-1)[0], expected)
    assert state.costs[0, 2].item() == 12000  # 4,000 DC lines * 2 + 8,000 store lines * .5
    assert state.costs[0, 4].item() == pytest.approx(3600 * rank)


def test_public_evaluation_and_gym_replay(retail):
    protocol = EvaluationProtocol(
        num_episodes=2,
        episode_seeds=[301, 302],
        warmup_steps=1,
        measurement_steps=2,
        metrics=["total_cost", "fill_rate"],
    )

    def evaluate():
        return run_scenario_evaluation(
            scenario_components=retail,
            policy=BaselineSSPolicy(retail.graph),
            runtime=RuntimeConfig(device="cpu", num_envs=2),
            evaluation_protocol=protocol,
            horizon=3,
            include_node_sku_records=False,
        )

    first, second = evaluate(), evaluate()
    assert first.episode_records == second.episode_records
    assert first.metadata["scenario_reference"] == {"id": SCENARIO}
    assert first.metadata["execution_identity"]["source_scenario_digest"] == retail.scenario.digest
    for record in first.episode_records:
        assert 0 < record["total_cost"] < float("inf") and 0 <= record["fill_rate"] <= 1
    env = InventoryVecEnv(
        num_envs=1,
        episode_length=2,
        graph=retail.graph,
        cost_module=retail.cost_module,
        demand_sampler=retail.demand_sampler,
        lead_time_module=retail.lead_time_module,
        initial_inventory_template=retail.initial_inventory_template,
        observation_config=ObservationConstructionConfig(time_scale_steps=2),
        action_config=ActionConfig(),
    )
    try:
        observation, _ = env.reset(seed=123)
        assert observation.shape == env.observation_space.shape and torch.isfinite(observation).all()
        action = torch.zeros(1, 24000)
        first_step = env.step(action)
        env.reset(seed=123)
        second_step = env.step(action)
        for left, right in zip(first_step[:4], second_step[:4], strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
    finally:
        env.close()


def test_evaluation_protocol():
    path = Path(__file__).resolve().parents[3] / "examples/configs/evaluation/constrained_economic_sku_classes.yaml"
    protocol = EvaluationProtocol.model_validate(yaml.safe_load(path.read_text()))
    assert protocol.warmup_steps == 60 and protocol.measurement_steps == 365
    assert len(protocol.episode_seeds) == 16
    protocol.validate_for_execution(horizon=425, world_size=1)
