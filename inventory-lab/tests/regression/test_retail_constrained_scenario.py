# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent capacity and inheritance oracles for constrained retail."""

import csv
import math

import pytest
import torch
import yaml

from inventory_lab.config import EvaluationProtocol, RuntimeConfig, ScenarioReference, load_scenario_components
from inventory_lab.evaluation import run_scenario_evaluation
from inventory_lab.policies import BaselineSSPolicy
from inventory_lab.sim.buffers import StepBuffers
from inventory_lab.sim.rationing import proportional_rationing

SCENARIO = "retail_10n_2000sku_constrained_v1"
ORIGINAL = "constrained_economic_sku_classes"
DAILY_CAPS = torch.tensor([
    [17731, 17731], [6258, 6258], [17731, 17731], [6258, 6258],
    [22372.35, 10325.70], [31863.65, 14706.30],
])
LANES = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10, 11, 12), (13, 14, 15, 16)]


@pytest.fixture(scope="module")
def retail(economic_scenarios):
    return load_scenario_components(
        ScenarioReference(path=SCENARIO), workspace_root=economic_scenarios, device="cpu",
    )


def test_original_semantics_and_action_identities_are_preserved(retail):
    original = load_scenario_components(ORIGINAL, device="cpu")
    assert retail.scenario.digest != original.scenario.digest
    assert retail.graph.compiled_graph_id == SCENARIO
    g = retail.graph
    assert (g.num_nodes, g.num_edges, g.num_skus, g.num_actions) == (10, 16, 2000, 24000)
    for name in ("scenario.yaml", "demand.yaml", "lead_time.yaml",
                 "initial_state.yaml", "supplier.yaml"):
        assert (retail.scenario.bundle_root / name).read_bytes() == (original.scenario.bundle_root / name).read_bytes()
    # Compare the physical CSV rows independently of graph identity.
    for name in ("compiled_nodes.csv", "compiled_edges.csv", "compiled_edge_skus.csv"):
        with (retail.scenario.bundle_root / "graph" / name).open(newline="") as stream:
            constrained_rows = list(csv.DictReader(stream))
        with (original.scenario.bundle_root / "graph" / name).open(newline="") as stream:
            original_rows = list(csv.DictReader(stream))
        assert len(constrained_rows) == len(original_rows)
        for new, old in zip(constrained_rows, original_rows, strict=True):
            assert new.pop("compiled_graph_id") == SCENARIO
            assert old.pop("compiled_graph_id") == SCENARIO
            assert new == old
    for name in ("edge_src", "edge_dst", "edge_priority", "edge_sku_mask", "action_edge", "action_sku",
                 "edge_ship_bounds", "supplier_out_cap"):
        torch.testing.assert_close(getattr(g, name), getattr(original.graph, name), rtol=0, atol=0)
    for name in ("mu", "sigma"):
        torch.testing.assert_close(getattr(retail.demand_sampler, name), getattr(original.demand_sampler, name))
    for name in ("mu_e", "sigma_e"):
        torch.testing.assert_close(getattr(retail.lead_time_module, name), getattr(original.lead_time_module, name))
    torch.testing.assert_close(retail.initial_inventory_template, original.initial_inventory_template)
    costs = retail.cost_module.actual_parameters
    torch.testing.assert_close(costs.holding[4:6], torch.full((2, 2000), 0.01))
    torch.testing.assert_close(costs.holding[6:], torch.full((4, 2000), 0.04))
    torch.testing.assert_close(costs.lost_sales_penalty, torch.full((4, 2000), 10.0))
    for name in ("fixed_order", "variable_order", "shipping"):
        torch.testing.assert_close(getattr(costs, name), getattr(original.cost_module.actual_parameters, name))
    assert not g.has_finite_supplier_cap  # Differentiated supplier limits live in pools.
    assert (g.edge_ship_bounds[:, 0] == 0).all()
    assert torch.isinf(g.edge_ship_bounds[:, 1]).all()


def test_six_pools_have_the_authored_calendar_membership_and_rates(retail):
    g = retail.graph
    caps = g.capacity_pools
    assert caps.cycle_length == 7
    torch.testing.assert_close(caps.bucket_day_boundaries, torch.tensor([0, 5, 7]))
    torch.testing.assert_close(caps.pool_bucket_daily_caps, DAILY_CAPS)
    torch.testing.assert_close(caps.pool_daily_cap, (DAILY_CAPS[:, 0] * 5 + DAILY_CAPS[:, 1] * 2) / 7)
    for pool, lanes in enumerate(LANES):
        edges = [g.edge_id_to_idx[f"E-{lane}"] for lane in lanes]
        assert set(torch.where(caps.edge_pool_idx == pool)[0].tolist()) == set(edges)
    torch.testing.assert_close(caps.pool_edge_coeff, torch.ones(16))
    graph_root = retail.scenario.bundle_root / "graph"
    for name, count in (("compiled_capacity_constraints.csv", 12),
                        ("compiled_capacity_constraint_members.csv", 32)):
        with (graph_root / name).open(newline="") as stream:
            assert len(list(csv.DictReader(stream))) == count


@pytest.mark.parametrize("pool", range(6))
def test_shared_capacity_rations_skus_routes_and_calendar_boundaries(retail, pool):
    g = retail.graph
    times = torch.tensor([0, 4, 5, 6, 7, 12])
    batch = len(times)
    actions = torch.zeros(batch, g.num_actions)
    expected = torch.zeros(batch, g.num_edges, g.num_skus)
    inventory = torch.full((batch, g.num_nodes, g.num_skus), 1_000_000.0)
    # Two SKUs on every member lane, unequal requests, and excess total demand.
    # Supplier groups have disjoint assortments; choose valid SKUs in each.
    first_sku = 1000 if pool in (2, 3) else 0
    edges = [g.edge_id_to_idx[f"E-{lane}"] for lane in LANES[pool]]
    weights = list(range(1, 2 * len(edges) + 1))
    request_total = sum(weights) * 10000.0
    daily_limits = DAILY_CAPS[pool, torch.tensor([0, 0, 1, 1, 0, 1])]
    for column, edge in enumerate(edges):
        for offset in range(2):
            sku = first_sku + offset
            weight = weights[column * 2 + offset]
            slot = (g.action_edge == edge) & (g.action_sku == sku)
            assert slot.sum() == 1
            actions[:, slot] = weight * 10000.0
            expected[:, edge, sku] = daily_limits * (weight * 10000.0 / request_total)
    # A request in another pool must not share the overloaded pool's reduction.
    other_edge = g.edge_id_to_idx["E-9" if pool < 4 else "E-1"]
    other_slot = (g.action_edge == other_edge) & (g.action_sku == 0)
    actions[:, other_slot] = 7
    expected[:, other_edge, 0] = 7
    buffers = StepBuffers.create(batch, g, retail.lead_time_module.L_max, "cpu")
    for scratch in (None, buffers, buffers):
        actual = proportional_rationing(actions, inventory, g, time_step=times, buffers=scratch)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=0.01)
        torch.testing.assert_close(actual[:, edges].sum((1, 2)), daily_limits, rtol=1e-6, atol=0.01)


def test_dc_inventory_rationing_precedes_shared_dispatch_capacity(retail):
    g = retail.graph
    actions = torch.zeros(1, g.num_actions)
    inventory = torch.zeros(1, g.num_nodes, g.num_skus)
    dc = g.node_name_to_idx["dc_0"]
    inventory[0, dc, :2] = torch.tensor([10000.0, 6000.0])
    # Local/cross-region requests compete for the same source stock and pool.
    for lane in (9, 11):
        edge = g.edge_id_to_idx[f"E-{lane}"]
        for sku, quantity in ((0, 15000), (1, 1000)):
            actions[:, (g.action_edge == edge) & (g.action_sku == sku)] = quantity
    actual = proportional_rationing(actions, inventory, g, time_step=torch.tensor([5]))
    expected = torch.zeros_like(actual)
    # Stock first reduces SKU 0's two requests to 5000 each. SKU 1 remains
    # 1000 on each edge. Pool consumption is 12000 before low-day scaling.
    for lane in (9, 11):
        edge = g.edge_id_to_idx[f"E-{lane}"]
        expected[0, edge, :2] = torch.tensor([5000.0, 1000.0]) * (10325.70 / 12000)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=0.001)
    assert (actual[:, g.edge_src == dc].sum(1) <= inventory[:, dc] + 0.001).all()
    assert actual.sum().item() == pytest.approx(10325.70, abs=0.01)


@pytest.mark.parametrize("suffix,count,seed,warmup,measured", [
    ("smoke", 2, 30001, 7, 14), ("dev", 16, 31001, 180, 365), ("final", 1000, 41001, 180, 365),
])
def test_evaluation_protocols_define_disjoint_seed_sets(economic_scenarios, suffix, count, seed, warmup, measured):
    path = economic_scenarios / "evaluation" / f"{suffix}.yaml"
    protocol = EvaluationProtocol.model_validate(yaml.safe_load(path.read_text()))
    assert protocol.num_episodes == count
    assert protocol.episode_seeds == list(range(seed, seed + count))
    assert (protocol.warmup_steps, protocol.measurement_steps) == (warmup, measured)
    assert protocol.metrics == [
        "total_cost", "holding_cost", "lost_sales_cost", "lost_sales_units", "fill_rate",
        "service_level", "stockout_events", "inventory_turns", "var_95", "cvar_95",
    ]
    assert protocol.aggregation.model_dump() == {
        "compute_mean": True, "compute_std": True, "compute_quantiles": [0.05, 0.5, 0.95],
    }
    protocol.validate_for_execution(horizon=warmup + measured, world_size=1)


def test_public_smoke_evaluation_replays_and_reconciles_measured_cost(retail, economic_scenarios):
    path = economic_scenarios / "evaluation/smoke.yaml"
    protocol = EvaluationProtocol.model_validate(yaml.safe_load(path.read_text()))

    def evaluate():
        return run_scenario_evaluation(
            scenario_components=retail, policy=BaselineSSPolicy(retail.graph),
            runtime=RuntimeConfig(device="cpu", num_envs=2), evaluation_protocol=protocol,
            horizon=21, include_node_sku_records=False,
        )

    first, replay = evaluate(), evaluate()
    assert first.episode_records == replay.episode_records
    assert len(first.episode_records) == 2
    assert first.metadata["scenario_reference"] == {"path": SCENARIO}
    assert first.metadata["execution_identity"]["source_scenario_digest"] == retail.scenario.digest
    for record in first.episode_records:
        costs = [record[key] for key in ("holding_cost", "lost_sales_cost", "fixed_cost",
                                        "variable_cost", "shipping_cost")]
        assert all(math.isfinite(value) and value >= 0 for value in costs)
        assert record["total_cost"] == pytest.approx(sum(costs), rel=1e-6)
        assert record["average_daily_total_cost"] == pytest.approx(record["total_cost"] / 14, rel=1e-6)
        assert 0 <= record["fill_rate"] <= 1 and 0 <= record["service_level"] <= 1
        for key in ("average_on_hand_units", "average_pipeline_units", "total_lost_units",
                    "total_requested_quantity", "total_accepted_quantity"):
            assert math.isfinite(record[key]) and record[key] >= 0
        assert 0 <= record["constraint_binding_frequency"] <= 1
