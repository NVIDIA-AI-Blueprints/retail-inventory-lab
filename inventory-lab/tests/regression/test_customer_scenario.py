# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small independent structural/arithmetic checks for customer-scale authoring."""

import json
import math
import runpy
from collections import Counter
from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config import EvaluationProtocol, RuntimeConfig, ScenarioReference, load_scenario_components
from inventory_lab.evaluation import run_scenario_evaluation
from inventory_lab.policies import BaselineSSPolicy
from inventory_lab.sim.rationing import proportional_rationing

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/prepare_customer_scenario.py"
MODULE = runpy.run_path(str(SCRIPT))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("customer")
    recipe = yaml.safe_load(MODULE["DEFAULT_RECIPE"].read_text())
    recipe["presets"]["tiny"] = {"suppliers": 4, "warehouses": 2, "skus": 100, "stores": 4}
    path = root / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe, sort_keys=False))
    summary = MODULE["prepare"](path, "tiny", root / "bundle")
    components = load_scenario_components(ScenarioReference(path="bundle"), workspace_root=root, device="cpu")
    return root, path, summary, components


def test_repeatable_identity_and_no_overwrite(tiny):
    root, path, summary, _ = tiny
    assert MODULE["prepare"](path, "tiny", root / "repeat") == summary
    assert MODULE["prepare"](path, "tiny", root / "other", seed=42)["digest"] != summary["digest"]
    with pytest.raises(FileExistsError):
        MODULE["prepare"](path, "tiny", root / "bundle")
    assert json.loads((root / "bundle/authoring.json").read_text())["summary"] == summary


def test_topology_sources_and_assortments(tiny):
    root, _, summary, c = tiny
    g = c.graph
    assert (g.num_nodes, g.num_skus) == (10, 100)
    assert g.num_actions == summary["eligible_actions"]
    assert g.supplier_mask.sum() == 4 and g.retailer_mask.sum() == 4
    assert set(g.edge_src[g.edge_src < 4].tolist()) == set(range(4))
    demand_sets = [set(c.scenario.demand.target_nodes[f"retailer_{t}"].per_sku) for t in range(4)]
    assert set.union(*demand_sets) == set(range(1, 101))
    assert all(len(s) == 80 for s in demand_sets)
    authoring = json.loads((root / "bundle/authoring.json").read_text())["assortment"]
    assert len(authoring["core"]) == 60
    assert sum(map(len, authoring["regional"])) == 30
    assert len(authoring["selective"]) == 10
    for t, stocked in enumerate(demand_sets):
        assert set(authoring["core"]) <= stocked
        assert stocked & set.union(*(set(s) for s in authoring["regional"])) == set(authoring["regional"][t % 2])
        assert len(stocked & set(authoring["selective"])) == 5
    policy = BaselineSSPolicy(g)
    sources = {sku: set() for sku in range(100)}
    for r in range(2):
        expected = demand_sets[r] | demand_sets[r + 2]
        incoming = g.edge_dst == 4 + r
        assert set(torch.where(g.edge_sku_mask[incoming].any(0))[0].add(1).tolist()) == expected
        for sku in expected:
            eligible = incoming & g.edge_sku_mask[:, sku - 1]
            assert ((g.edge_priority == 1) & eligible).sum() == 1
            assert 1 <= eligible.sum() <= 2
            sources[sku - 1].update(g.edge_src[eligible].tolist())
    assert Counter(map(len, sources.values())) == {1: 30, 2: 70}
    for edge in range(g.num_edges):
        src, dst = int(g.edge_src[edge]), int(g.edge_dst[edge])
        if src < 4:
            assert 4 <= dst < 6
            assert int(g.edge_priority[edge]) == (1 if src < 2 else 2)
        else:
            assert 4 <= src < 6 and 6 <= dst < 10
            t = dst - 6
            expected = demand_sets[t] & (demand_sets[src - 4] | demand_sets[src - 2])
            assert set(torch.where(g.edge_sku_mask[edge])[0].add(1).tolist()) == expected
            assert int(g.edge_priority[edge]) == (1 if src == 4 + t % 2 else 2)
    for t, stocked in enumerate(demand_sets):
        for sku in stocked:
            store_edge = int(policy.primary_edge_idx[6 + t, sku - 1])
            dc = int(g.edge_src[store_edge])
            supplier_edge = int(policy.primary_edge_idx[dc, sku - 1])
            assert g.edge_sku_mask[store_edge, sku - 1] and g.edge_sku_mask[supplier_edge, sku - 1]
            assert g.supplier_mask[g.edge_src[supplier_edge]]


def test_demand_costs_lead_times_and_initial_stock(tiny):
    root, _, summary, c = tiny
    metadata = json.loads((root / "bundle/authoring.json").read_text())
    g = c.graph
    rates = {"availability_sensitive": (0.01, 0.04, 7.5), "standard": (0.02, 0.08, 5.0),
             "inventory_sensitive": (0.03, 0.12, 2.5)}
    for speed, count in (("fast", 20), ("medium", 50), ("slow", 30)):
        members = [sku for sku, value in metadata["sku_speed"].items() if value == speed]
        assert len(members) == count
        assert Counter(metadata["sku_class"][sku] for sku in members) == {
            "availability_sensitive": count // 5, "standard": count * 3 // 5, "inventory_sensitive": count // 5,
        }
    means = c.demand_sampler.mu
    torch.testing.assert_close(means.sum(1), torch.tensor(metadata["store_size_factors"]) * 10430)
    assert means.sum().item() == pytest.approx(summary["expected_daily_demand"], rel=1e-6)
    costs = c.cost_module.actual_parameters
    for t in range(4):
        stock = c.scenario.demand.target_nodes[f"retailer_{t}"].per_sku
        assert stock is not None
        for sku in range(1, 101):
            if sku not in stock:
                assert means[t, sku - 1] == 0 and c.initial_inventory_template[6 + t, sku - 1] == 0
                continue
            params = stock[sku]
            dispersion = {"fast": 12, "medium": 4, "slow": 0.5}[metadata["sku_speed"][str(sku)]]
            assert params.std**2 == pytest.approx(params.mean + params.mean**2 / dispersion)
            assert c.initial_inventory_template[6 + t, sku - 1] == math.ceil(4 * params.mean)
            _, store_holding, shortage = rates[metadata["sku_class"][str(sku)]]
            assert costs.holding[6 + t, sku - 1].item() == pytest.approx(store_holding)
            assert costs.lost_sales_penalty[t, sku - 1].item() == pytest.approx(shortage)
    for r in range(2):
        for sku in range(1, 101):
            mu = sum(c.scenario.demand.target_nodes[f"retailer_{t}"].per_sku[sku].mean
                     for t in (r, r + 2) if sku in c.scenario.demand.target_nodes[f"retailer_{t}"].per_sku)
            assert c.initial_inventory_template[4 + r, sku - 1] == math.ceil(14 * mu)
            if mu:
                assert costs.holding[4 + r, sku - 1].item() == pytest.approx(rates[metadata["sku_class"][str(sku)]][0])
    expected_pmfs = {(True, 1): {5: .10, 7: .60, 10: .25, 14: .05},
                     (True, 2): {3: .20, 5: .65, 8: .15},
                     (False, 1): {1: .15, 2: .70, 4: .15},
                     (False, 2): {2: .20, 3: .65, 5: .15}}
    for edge_id, idx in g.edge_id_to_idx.items():
        key = (bool(g.edge_src[idx] < 4), int(g.edge_priority[idx]))
        assert c.scenario.lead_time.edge_overrides[edge_id].probabilities == expected_pmfs[key]
        expected_cost = {(True, 1): .5, (True, 2): 1.0, (False, 1): .2, (False, 2): .4}[key]
        torch.testing.assert_close(g.edge_costs[idx, g.edge_sku_mask[idx]],
                                   torch.full((int(g.edge_sku_mask[idx].sum()),), expected_cost))


def test_capacities_from_obligations_and_shared_calendar(tiny):
    _, _, _, c = tiny
    g, means = c.graph, c.demand_sampler.mu.double()
    caps = g.capacity_pools
    expected = torch.zeros(6, 2)
    for sku in range(100):
        inbound = (g.edge_src < 4) & g.edge_sku_mask[:, sku]
        sources = set(g.edge_src[inbound].tolist())
        primary = min(sources)
        total = means[:, sku].sum()
        expected[primary] += total * (1 if len(sources) == 1 else .85)
        if len(sources) == 2:
            expected[max(sources)] += total * .30
    for r in range(2):
        regional = means[[r, r + 2]].sum()
        expected[4 + r] = regional * torch.tensor([1.3, .6])
    torch.testing.assert_close(caps.pool_bucket_daily_caps, expected)
    torch.testing.assert_close(caps.bucket_day_boundaries, torch.tensor([0, 5, 7]))
    for pool in range(6):
        assert torch.equal(caps.edge_pool_idx == pool, g.edge_src == pool)
    assert caps.cycle_length == 7


def test_stressed_dispatch_limits_and_source_stock(tiny):
    _, _, _, c = tiny
    g = c.graph
    times = torch.tensor([0, 4, 5, 6, 7])
    actions = torch.full((5, g.num_actions), 1e6)
    inventory = torch.full((5, g.num_nodes, g.num_skus), 1e9)
    flows = proportional_rationing(actions, inventory, g, time_step=times)
    for pool in range(6):
        expected = g.capacity_pools.pool_bucket_daily_caps[pool, [0, 0, 1, 1, 0]]
        torch.testing.assert_close(flows[:, g.capacity_pools.edge_pool_idx == pool].sum((1, 2)), expected)
    # Every eligible warehouse SKU has only one unit shared across all destinations.
    inventory[:, 4:6] = 1
    flows = proportional_rationing(actions, inventory, g, time_step=times)
    for src in (4, 5):
        dispatched = flows[:, g.edge_src == src].sum(1)
        assert (dispatched <= inventory[:, src] + 1e-6).all()
        assert dispatched.sum() > 0
    assert (flows[:, ~g.edge_sku_mask] == 0).all()


def _smoke(c):
    protocol = EvaluationProtocol(num_episodes=2, episode_seeds=[30001, 30002], warmup_steps=7,
                                  measurement_steps=14, metrics=["total_cost", "fill_rate", "service_level"])

    def evaluate():
        return run_scenario_evaluation(
            scenario_components=c, policy=BaselineSSPolicy(c.graph),
            runtime=RuntimeConfig(device="cpu", num_envs=2), evaluation_protocol=protocol,
            horizon=21, include_node_sku_records=False,
        )

    first, replay = evaluate(), evaluate()
    assert first.episode_records == replay.episode_records
    assert len(first.episode_records) == 2
    for record in first.episode_records:
        costs = [record[k] for k in ("holding_cost", "lost_sales_cost", "fixed_cost", "variable_cost", "shipping_cost")]
        assert all(math.isfinite(value) and value >= 0 for value in costs)
        assert record["total_cost"] == pytest.approx(sum(costs), rel=1e-6)
        assert 0 <= record["fill_rate"] <= 1 and 0 <= record["service_level"] <= 1
        assert record["total_accepted_quantity"] <= record["total_requested_quantity"] + 1e-3


def test_tiny_public_smoke(tiny):
    _smoke(tiny[3])


@pytest.mark.smoke
def test_development_preset_public_smoke(tmp_path):
    summary = MODULE["prepare"](MODULE["DEFAULT_RECIPE"], "development", tmp_path / "development")
    c = load_scenario_components(ScenarioReference(path="development"), workspace_root=tmp_path, device="cpu")
    assert (c.graph.num_nodes, c.graph.num_skus) == (32, 500)
    assert summary["single_source_skus"] == 150 and summary["dual_source_skus"] == 350
    _smoke(c)


@pytest.mark.parametrize("change", ["too_few_stores", "unused_suppliers", "fractions", "coverage"])
def test_invalid_recipes_fail_before_writing(tmp_path, change):
    recipe = yaml.safe_load(MODULE["DEFAULT_RECIPE"].read_text())
    if change == "too_few_stores":
        recipe["presets"]["development"]["stores"] = 1
    elif change == "unused_suppliers":
        recipe["presets"]["development"]["suppliers"] = 1001
    elif change == "fractions":
        recipe["assortment"]["core_fraction"] = .9
    else:
        recipe["assortment"]["selective_store_fraction"] = 0
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe, sort_keys=False))
    with pytest.raises(ValueError):
        MODULE["prepare"](path, "development", tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()


def test_three_regions_limit_backup_routes(tmp_path):
    # Two regions cannot distinguish one backup from all-to-all warehouse routing.
    recipe = yaml.safe_load(MODULE["DEFAULT_RECIPE"].read_text())
    recipe["presets"]["tiny"] = {"suppliers": 5, "warehouses": 3, "skus": 50, "stores": 6}
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe, sort_keys=False))
    MODULE["prepare"](path, "tiny", tmp_path / "bundle", seed=7)
    c = load_scenario_components(ScenarioReference(path="bundle"), workspace_root=tmp_path, device="cpu")
    g = c.graph
    assert set(g.edge_src[g.edge_src < 5].tolist()) == set(range(5))
    for store in range(6):
        incoming = g.edge_dst == 8 + store
        assert set(g.edge_src[incoming].tolist()) == {5 + store % 3, 5 + (store % 3 + 1) % 3}
        primary = incoming & (g.edge_priority == 1)
        assert g.edge_src[primary].item() == 5 + store % 3
        stocked = c.scenario.demand.target_nodes[f"retailer_{store}"].per_sku
        assert set(torch.where(g.edge_sku_mask[primary].any(0))[0].add(1).tolist()) == set(stocked)
