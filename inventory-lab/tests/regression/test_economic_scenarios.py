# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Economic workspace bundles preserve physics and change only authored rates."""

import csv
import math
import runpy
from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config import (
    EvaluationProtocol,
    RuntimeConfig,
    ScenarioReference,
    load_scenario_components,
)
from inventory_lab.evaluation import run_scenario_evaluation
from inventory_lab.policies import BaselineSSPolicy

REPO_ROOT = Path(__file__).resolve().parents[3]
REFERENCE = 'retail_10n_2000sku_constrained_v1'
VARIANTS = [
    ('constrained_holding_2x', (0.02, 0.08, 10.0)),
    ('constrained_economic_balanced', (0.02, 0.08, 5.0)),
    ('constrained_economic_strong', (0.04, 0.16, 5.0)),
    ('constrained_economic_sku_classes', None),
]


@pytest.fixture(scope='module', params=VARIANTS, ids=[item[0] for item in VARIANTS])
def variant(request, economic_scenarios):
    name, rates = request.param
    components = load_scenario_components(
        ScenarioReference(path=name), workspace_root=economic_scenarios, device='cpu',
    )
    return components, rates


def test_only_objective_rates_differ_from_reference(variant, economic_scenarios):
    components, _ = variant
    bundle = components.scenario.bundle_root
    source = economic_scenarios / REFERENCE
    for path in source.rglob('*'):
        if path.suffix in {'.yaml', '.csv'} and path.name != 'objective.yaml':
            assert (bundle / path.relative_to(source)).read_bytes() == path.read_bytes()
    source_objective = yaml.safe_load((source / 'objective.yaml').read_text())
    objective = components.scenario.objective.model_dump()
    for field in ('reward_mode', 'fixed_order_cost', 'variable_order_cost', 'shipping_cost'):
        assert objective[field] == source_objective[field]
    assert components.graph.num_actions == 24000
    assert components.graph.capacity_pools.cycle_length == 7


def test_economic_rates_and_class_mix(variant):
    components, uniform = variant
    graph = components.graph
    # Independent residue sets define the expected classes in each ten-SKU block.
    expected = torch.tensor([
        uniform if uniform is not None else
        (0.01, 0.04, 7.5) if sku % 10 in (1, 0) else
        (0.03, 0.12, 2.5) if sku % 10 in (2, 9) else
        (0.02, 0.08, 5.0)
        for sku in sorted(graph.sku_id_to_idx, key=graph.sku_id_to_idx.__getitem__)
    ])
    costs = components.cost_module.actual_parameters
    for node, index in graph.node_name_to_idx.items():
        if node.startswith('supplier'):
            assert (costs.holding[index] == 0).all()
        else:
            torch.testing.assert_close(costs.holding[index], expected[:, 0 if node.startswith('dc') else 1])
    torch.testing.assert_close(costs.lost_sales_penalty, expected[:, 2].expand(4, -1))
    if uniform is None:
        for offset in (0, 1000):
            for start, stop in ((1, 201), (201, 701), (701, 1001)):
                indices = [graph.sku_id_to_idx[sku + offset] for sku in range(start, stop)]
                penalties = costs.lost_sales_penalty[0, indices]
                count = stop - start
                assert (penalties == 7.5).sum().item() == count // 5
                assert (penalties == 5.0).sum().item() == count * 3 // 5
                assert (penalties == 2.5).sum().item() == count // 5
        # Count-weighted coefficients match the uniform balanced variant.
        torch.testing.assert_close(expected.mean(0), torch.tensor([0.02, 0.08, 5.0]))


def test_economic_smoke_replays_and_reconciles_costs(variant, economic_scenarios):
    components, _ = variant
    protocol = EvaluationProtocol.model_validate(yaml.safe_load((
        economic_scenarios / 'evaluation/smoke.yaml'
    ).read_text()))

    def evaluate():
        return run_scenario_evaluation(
            scenario_components=components, policy=BaselineSSPolicy(components.graph),
            runtime=RuntimeConfig(device='cpu', num_envs=2), evaluation_protocol=protocol,
            horizon=21, include_node_sku_records=False,
        )

    first, replay = evaluate(), evaluate()
    assert first.episode_records == replay.episode_records
    assert len(first.episode_records) == 2
    for record in first.episode_records:
        costs = [record[key] for key in ('holding_cost', 'lost_sales_cost', 'fixed_cost',
                                        'variable_cost', 'shipping_cost')]
        assert all(math.isfinite(value) and value >= 0 for value in costs)
        assert record['total_cost'] == pytest.approx(sum(costs), rel=1e-6)
        assert 0 <= record['fill_rate'] <= 1
        assert 0 <= record['service_level'] <= 1


def test_economic_bundles_have_distinct_repeatable_digests(economic_scenarios, tmp_path):
    from inventory_lab.config.scenario import scenario_bundle_digest

    roots = [economic_scenarios / REFERENCE] + [economic_scenarios / name for name, _ in VARIANTS]
    assert len({scenario_bundle_digest(root) for root in roots}) == len(roots)
    prepare = runpy.run_path(str(REPO_ROOT / 'inventory-lab/scripts/prepare_economic_scenarios.py'))['prepare']
    for regenerated in prepare(REPO_ROOT / 'inventory-lab/scripts/scenario_inputs/economic_variants.yaml', tmp_path):
        assert scenario_bundle_digest(regenerated) == scenario_bundle_digest(economic_scenarios / regenerated.name)


def test_generated_class_variant_matches_packaged_source(economic_scenarios):
    source = load_scenario_components("constrained_economic_sku_classes", device="cpu")
    assert source.scenario.digest == "f8ff8bb80f8623c290edb328648b1b113cd476ecc978fe523e0f3d0f446ec940"
    generated = load_scenario_components(
        ScenarioReference(path="constrained_economic_sku_classes"),
        workspace_root=economic_scenarios, device="cpu",
    )
    assert generated.scenario.digest == source.scenario.digest


def test_generated_reference_preserves_packaged_physics(economic_scenarios):
    retail = load_scenario_components(
        ScenarioReference(path=REFERENCE), workspace_root=economic_scenarios, device="cpu",
    )
    original = load_scenario_components("constrained_economic_sku_classes", device="cpu")
    assert retail.scenario.digest != original.scenario.digest
    assert retail.graph.compiled_graph_id == REFERENCE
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
            assert new.pop("compiled_graph_id") == REFERENCE
            assert old.pop("compiled_graph_id") == REFERENCE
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
