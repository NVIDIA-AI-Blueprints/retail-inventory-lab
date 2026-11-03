# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit coverage for strict scenario manifests and bundle identity."""

from __future__ import annotations

import csv
import hashlib
import os
import re
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml
from pydantic import ValidationError

from inventory_lab.config import (
    EdgeGroupParams,
    EdgeOverrideParams,
    InitialStateConfig,
    ScenarioConfig,
    ScenarioReference,
    SupplierModelConfig,
)
from inventory_lab.config.scenario import GRAPH_INPUT_FILENAMES, scenario_bundle_digest, scenario_components_digest
from inventory_lab.sim.state import build_scenario_initial_inventory_template
from tests.scenario_fixtures import load_test_scenario, load_test_scenario_components

SCENARIO_ROOT = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "scenarios"


@pytest.mark.parametrize(
    "supplier",
    [
        pytest.param(
            {
                "mode": "uncapacitated",
                "infinite_stock": True,
                "capacity_per_period": None,
            },
            id="uncapacitated",
        ),
        pytest.param(
            {
                "mode": "capacitated",
                "infinite_stock": True,
                "capacity_per_period": 25.0,
            },
            id="capacitated",
        ),
    ],
)
def test_supported_supplier_models_are_accepted(supplier: dict[str, object]) -> None:
    config = SupplierModelConfig.model_validate(supplier)
    assert config.infinite_stock is True


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(False, id="false"),
        pytest.param(0, id="integer-zero"),
        pytest.param(1, id="integer-one"),
        pytest.param("true", id="string-true"),
        pytest.param("false", id="string-false"),
    ],
)
@pytest.mark.parametrize("mode", ["uncapacitated", "capacitated"])
def test_supplier_infinite_stock_requires_strict_true(mode: str, value: object) -> None:
    capacity = None if mode == "uncapacitated" else 25.0
    with pytest.raises(ValidationError, match="infinite_stock"):
        SupplierModelConfig.model_validate(
            {
                "mode": mode,
                "infinite_stock": value,
                "capacity_per_period": capacity,
            }
        )


def test_uncapacitated_supplier_rejects_authored_capacity() -> None:
    with pytest.raises(ValidationError, match="must be null"):
        SupplierModelConfig.model_validate(
            {
                "mode": "uncapacitated",
                "infinite_stock": True,
                "capacity_per_period": 25.0,
            }
        )


@pytest.mark.parametrize(
    "capacity",
    [
        pytest.param(None, id="missing"),
        pytest.param(0.0, id="zero"),
        pytest.param(-1.0, id="negative"),
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="positive-infinity"),
        pytest.param(float("-inf"), id="negative-infinity"),
        pytest.param(1e100, id="float32-overflow"),
        pytest.param(1e-100, id="float32-underflow-to-zero"),
    ],
)
def test_capacitated_supplier_requires_finite_positive_capacity(
    capacity: float | None,
) -> None:
    with pytest.raises(ValidationError, match="capacity_per_period"):
        SupplierModelConfig.model_validate(
            {
                "mode": "capacitated",
                "infinite_stock": True,
                "capacity_per_period": capacity,
            }
        )


@pytest.mark.parametrize(
    "capacity",
    [
        pytest.param(1e100, id="float32-overflow"),
        pytest.param(1e-100, id="float32-underflow-to-zero"),
    ],
)
def test_nonexecutable_supplier_capacity_rejects_before_graph_compilation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capacity: float
) -> None:
    bundle = tmp_path / "scenario"
    shutil.copytree(SCENARIO_ROOT / "baseline", bundle)
    (bundle / "supplier.yaml").write_text(
        f"mode: capacitated\ninfinite_stock: true\ncapacity_per_period: {capacity}\n",
        encoding="utf-8",
    )

    def fail_if_called(*args: object, **kwargs: object) -> None:
        pytest.fail("graph compilation must not run for an invalid supplier capacity")

    monkeypatch.setattr("inventory_lab.config.scenario.compile_graph", fail_if_called)

    with pytest.raises(ValidationError, match="float32"):
        load_test_scenario_components(ScenarioReference(path="scenario"), workspace_root=tmp_path)


@pytest.mark.parametrize("per_sku", [False, True], ids=["scalar", "per-sku"])
@pytest.mark.parametrize(
    "quantity",
    [1e40, -1e40, -1.0, float("nan"), float("inf"), float("-inf")],
)
def test_initial_inventory_rejects_nonexecutable_quantities(
    per_sku: bool, quantity: float
) -> None:
    value = {1001: 2.0, 1002: quantity} if per_sku else quantity
    with pytest.raises(ValidationError, match="initial inventory for node 'warehouse_0'"):
        InitialStateConfig.model_validate({"inventory": {"warehouse_0": value}})


@pytest.mark.parametrize("per_sku", [False, True], ids=["scalar", "per-sku"])
def test_initial_inventory_overflow_rejects_before_graph_compilation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, per_sku: bool
) -> None:
    bundle = tmp_path / "scenario"
    shutil.copytree(SCENARIO_ROOT / "baseline", bundle)
    value = {1001: 1e40} if per_sku else 1e40
    (bundle / "initial_state.yaml").write_text(
        yaml.safe_dump({"inventory": {"warehouse_0": value}}), encoding="utf-8"
    )

    def fail_if_called(*args: object, **kwargs: object) -> None:
        pytest.fail("graph compilation must not run for invalid initial inventory")

    monkeypatch.setattr("inventory_lab.config.scenario.compile_graph", fail_if_called)
    with pytest.raises(ValidationError, match="float32"):
        load_test_scenario_components(ScenarioReference(path="scenario"), workspace_root=tmp_path)


@pytest.mark.parametrize("per_sku", [False, True], ids=["scalar", "per-sku"])
@pytest.mark.parametrize(
    ("quantity", "expected"),
    [
        pytest.param(0.0, 0.0, id="zero"),
        pytest.param(float.fromhex("0x1.fffffep+127"), float.fromhex("0x1.fffffep+127"), id="maximum"),
        pytest.param(2.0**-126, 2.0**-126, id="minimum-normal"),
        pytest.param(2.0**-149, 2.0**-149, id="minimum-subnormal"),
        pytest.param(1e-100, 0.0, id="positive-underflow-to-zero"),
        pytest.param(1.00000001, 1.0, id="authored-precision"),
    ],
)
def test_initial_inventory_preserves_authored_precision_and_float32_materialization(
    per_sku: bool, quantity: float, expected: float
) -> None:
    value = {1001: quantity} if per_sku else quantity
    initial_state = InitialStateConfig.model_validate({"inventory": {"warehouse_0": value}})
    assert initial_state.inventory["warehouse_0"] == value
    components = load_test_scenario_components("baseline")
    graph = components.graph
    inventory = build_scenario_initial_inventory_template(
        initial_state.inventory, components.scenario.supplier, graph, "cpu"
    )
    warehouse_inventory = inventory[graph.node_name_to_idx["warehouse_0"]]
    assert inventory.dtype == torch.float32
    assert torch.isfinite(inventory).all()
    if per_sku:
        expected_inventory = torch.zeros(graph.num_skus)
        expected_inventory[graph.sku_id_to_idx[1001]] = expected
    else:
        expected_inventory = torch.full((graph.num_skus,), expected)
    assert torch.equal(warehouse_inventory, expected_inventory)
    assert torch.all(inventory[graph.supplier_mask] == 1e9)


@pytest.mark.parametrize("model", [EdgeGroupParams, EdgeOverrideParams])
@pytest.mark.parametrize("field_name", ["mean", "std"])
@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf"), 1e100],
)
def test_lead_time_moments_reject_nonexecutable_float32_values(model, field_name: str, value: float) -> None:
    raw = {"mean": 3.0, "std": 1.0}
    raw[field_name] = value

    with pytest.raises(ValidationError, match="finite float32"):
        model.model_validate(raw)


@pytest.mark.parametrize("model", [EdgeGroupParams, EdgeOverrideParams])
def test_positive_lead_time_mean_must_survive_float32_narrowing(model) -> None:
    with pytest.raises(ValidationError, match="remain positive"):
        model.model_validate({"mean": 1e-100, "std": 0.0})


def test_stochastic_lead_time_requires_authored_maximum_before_graph_compilation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "scenario"
    shutil.copytree(SCENARIO_ROOT / "baseline", bundle)
    lead_time_path = bundle / "lead_time.yaml"
    raw = yaml.safe_load(lead_time_path.read_text())
    raw["clamp_max"] = None
    lead_time_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    def fail_if_called(*args: object, **kwargs: object) -> None:
        pytest.fail("graph compilation must not run without stochastic support")

    monkeypatch.setattr("inventory_lab.config.scenario.compile_graph", fail_if_called)

    with pytest.raises(ValidationError, match="explicit clamp_max"):
        load_test_scenario_components(ScenarioReference(path="scenario"), workspace_root=tmp_path)


@pytest.mark.parametrize("child_name", ["demand", "lead_time", "objective"])
def test_nonexecutable_scenario_numbers_reject_before_graph_compilation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_name: str
) -> None:
    bundle = tmp_path / "scenario"
    shutil.copytree(SCENARIO_ROOT / "baseline", bundle)
    child_path = bundle / f"{child_name}.yaml"
    raw = yaml.safe_load(child_path.read_text())
    if child_name == "demand":
        raw["target_nodes"]["retailer_0"]["per_sku"][1001]["mean"] = 1e100
    elif child_name == "lead_time":
        raw["edge_groups"]["INBOUND"]["mean"] = 1e100
    else:
        raw["holding_cost"]["warehouse_0"]["default"] = 1e100
    child_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    def fail_if_called(*args: object, **kwargs: object) -> None:
        pytest.fail("graph compilation must not run for invalid scenario numbers")

    monkeypatch.setattr("inventory_lab.config.scenario.compile_graph", fail_if_called)

    with pytest.raises(ValidationError, match="finite float32"):
        load_test_scenario_components(ScenarioReference(path="scenario"), workspace_root=tmp_path)


@pytest.mark.parametrize(
    "scenario_id",
    [
        "baseline",
        "retail_18n_100sku_v1",
        "constrained_economic_sku_classes",
    ],
)
def test_packaged_supplier_models_validate(scenario_id: str) -> None:
    supplier = load_test_scenario(scenario_id).supplier
    assert supplier.mode == "uncapacitated"
    assert supplier.infinite_stock is True
    assert supplier.capacity_per_period is None


@pytest.mark.parametrize(
    ("scenario_id", "expected_digest"),
    [
        (
            "baseline",
            "b7fd53b0e7760e7cea39b19bb703be5573ff11a8738df9a6c4e1a0613d359e70",
        ),
    ],
)
def test_packaged_execution_tensors_remain_unchanged(scenario_id: str, expected_digest: str) -> None:
    components = load_test_scenario_components(scenario_id)
    tensors = (
        components.demand_sampler.mu,
        components.demand_sampler.sigma,
        components.lead_time_module.mu_e,
        components.lead_time_module.sigma_e,
        components.cost_module.holding_costs,
        components.cost_module.lost_sales_penalties,
        components.cost_module.fixed_costs_per_edge,
        components.cost_module.variable_costs,
        components.cost_module.shipping_costs,
        components.graph.supplier_out_cap,
    )
    actual_digest = hashlib.sha256(
        b"".join(tensor.detach().cpu().contiguous().numpy().tobytes() for tensor in tensors)
    ).hexdigest()

    assert actual_digest == expected_digest


@pytest.mark.parametrize(
    ("scenario_id", "expected_digest"),
    [
        (
            "baseline",
            "f2638aa5db0cb7ae1875cbd44c19d9ac0296c42a64c7955baef2b6e3a1be1f12",
        ),
    ],
)
def test_execution_digest_is_repeatable_lowercase_sha256(scenario_id: str, expected_digest: str) -> None:
    first = load_test_scenario_components(scenario_id, device="cpu")
    second = load_test_scenario_components(scenario_id, device="cpu")

    first_digest = scenario_components_digest(first)
    assert first_digest == scenario_components_digest(second)
    assert first_digest == expected_digest
    assert re.fullmatch(r"[0-9a-f]{64}", first_digest)


def test_execution_digest_excludes_device_and_object_identity() -> None:
    components = load_test_scenario_components("baseline", device="cpu")
    expected = scenario_components_digest(components)

    components.graph.device = torch.device("meta")
    assert scenario_components_digest(replace(components, device="cuda:99")) == expected


@pytest.mark.parametrize(
    "category",
    [
        "graph_metadata",
        "graph_mapping",
        "graph_tensor",
        "actual_cost",
        "demand",
        "lead_time",
        "initial_state",
    ],
)
def test_execution_digest_changes_for_every_semantic_category(category: str) -> None:
    components = load_test_scenario_components("baseline", device="cpu")
    source_digest = components.scenario.digest
    initial_digest = scenario_components_digest(components)

    if category == "graph_metadata":
        components.graph.graph_name += "-mutated"
    elif category == "graph_mapping":
        components.graph.node_idx_to_name[0] += "-mutated"
    elif category == "graph_tensor":
        components.graph.edge_priority[0] += 1
    elif category == "actual_cost":
        components.cost_module.actual_parameters.holding[0, 0] += 1
    elif category == "demand":
        components.demand_sampler.mu[0, 0] += 1
    elif category == "lead_time":
        components.lead_time_module.mu_e[0] += 1
    else:
        components.initial_inventory_template[1, 0] += 1

    assert components.scenario.digest == source_digest
    assert scenario_components_digest(components) != initial_digest


def test_scenario_schema_version_is_required_and_independent() -> None:
    raw = yaml.safe_load((SCENARIO_ROOT / "baseline" / "scenario.yaml").read_text())
    raw.pop("schema_version")
    with pytest.raises(ValidationError, match="schema_version"):
        ScenarioConfig.model_validate(raw)
    raw["schema_version"] = 2
    with pytest.raises(ValidationError, match="unsupported scenario schema_version"):
        ScenarioConfig.model_validate(raw)


@pytest.mark.parametrize("scenario_id", ["../baseline", "a/b", "/baseline", "A", "a.b"])
def test_unsafe_builtin_ids_are_rejected_before_lookup(scenario_id: str) -> None:
    with pytest.raises(ValidationError, match="safe slug"):
        ScenarioReference(id=scenario_id)


def test_safe_future_id_parses_before_catalog_resolution() -> None:
    reference = ScenarioReference(id="future_network-2")
    assert reference.id == "future_network-2"
    with pytest.raises(ValueError, match=("Available IDs: constrained_economic_sku_classes")):
        load_test_scenario(reference)


def test_reference_requires_exactly_one_source() -> None:
    with pytest.raises(ValidationError, match="exactly one"):
        ScenarioReference()
    with pytest.raises(ValidationError, match="exactly one"):
        ScenarioReference(id="baseline", path="scenarios/baseline")


def test_reference_rejects_bundle_root_alias() -> None:
    with pytest.raises(ValidationError, match="safe POSIX-relative path"):
        ScenarioReference(path=".")


@pytest.mark.parametrize(
    "field_name",
    ["compiled_graph", "demand", "lead_time", "objective", "initial_state", "supplier"],
)
def test_scenario_rejects_bundle_root_as_child_path(field_name: str) -> None:
    raw = yaml.safe_load((SCENARIO_ROOT / "baseline" / "scenario.yaml").read_text())
    raw[field_name] = "."

    with pytest.raises(ValidationError, match="safe POSIX-relative path"):
        ScenarioConfig.model_validate(raw)


def test_digest_is_stable_when_directory_enumeration_changes(monkeypatch) -> None:
    bundle = SCENARIO_ROOT / "baseline"
    expected = scenario_bundle_digest(bundle)
    original = Path.iterdir

    def reversed_iterdir(path: Path):
        return iter(reversed(list(original(path))))

    monkeypatch.setattr(Path, "iterdir", reversed_iterdir)
    assert scenario_bundle_digest(bundle) == expected


def test_content_and_relative_path_change_identity(tmp_path: Path) -> None:
    original = SCENARIO_ROOT / "baseline"
    copy = tmp_path / "scenario"
    shutil.copytree(original, copy)
    initial = scenario_bundle_digest(copy)
    demand = copy / "demand.yaml"
    demand.write_bytes(demand.read_bytes() + b"\n")
    assert scenario_bundle_digest(copy) != initial

    shutil.rmtree(copy)
    shutil.copytree(original, copy)
    manifest_path = copy / "scenario.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    (copy / "actual-demand.yaml").write_bytes((copy / "demand.yaml").read_bytes())
    manifest["demand"] = "actual-demand.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False))
    assert scenario_bundle_digest(copy) != initial


def test_digest_cannot_use_a_caller_supplied_manifest(tmp_path: Path) -> None:
    bundle = tmp_path / "scenario"
    shutil.copytree(SCENARIO_ROOT / "baseline", bundle)
    manifest = yaml.safe_load((bundle / "scenario.yaml").read_text())
    (bundle / "alternate-demand.yaml").write_bytes((bundle / "demand.yaml").read_bytes() + b"\n")
    alternate = ScenarioConfig.model_validate({**manifest, "demand": "alternate-demand.yaml"})

    with pytest.raises(TypeError, match="unexpected keyword argument 'config'"):
        scenario_bundle_digest(bundle, config=alternate)  # type: ignore[call-arg]


def test_symlink_and_unrecognized_graph_csv_are_rejected(tmp_path: Path) -> None:
    bundle = tmp_path / "scenario"
    shutil.copytree(SCENARIO_ROOT / "baseline", bundle)
    (bundle / "demand.yaml").unlink()
    os.symlink(SCENARIO_ROOT / "baseline" / "demand.yaml", bundle / "demand.yaml")
    with pytest.raises(ValueError, match="symlinks"):
        scenario_bundle_digest(bundle)

    shutil.rmtree(bundle)
    shutil.copytree(SCENARIO_ROOT / "baseline", bundle)
    (bundle / "graph" / "unexpected.csv").write_text("x\n")
    with pytest.raises(ValueError, match="unrecognized CSV"):
        scenario_bundle_digest(bundle)


def test_duplicate_child_references_are_rejected() -> None:
    raw = yaml.safe_load((SCENARIO_ROOT / "baseline" / "scenario.yaml").read_text())
    raw["supplier"] = raw["initial_state"]
    with pytest.raises(ValidationError, match="unique"):
        ScenarioConfig.model_validate(raw)


def test_scenario_has_no_run_intent_fields() -> None:
    forbidden = {
        "device",
        "num_envs",
        "horizon",
        "seed",
        "policy",
        "training",
        "evaluation",
        "tracking",
        "artifacts",
        "digest",
    }
    assert forbidden.isdisjoint(ScenarioConfig.model_fields)


@pytest.mark.parametrize(
    ("authored_key", "keep_canonical"),
    [
        pytest.param("inbound", False, id="lowercase"),
        pytest.param(" INBOUND ", False, id="surrounding-whitespace"),
        pytest.param("inbound", True, id="normalization-collision"),
    ],
)
def test_noncanonical_lead_time_groups_fail_before_component_construction(
    tmp_path: Path, authored_key: str, keep_canonical: bool
) -> None:
    bundle = tmp_path / "scenario"
    shutil.copytree(SCENARIO_ROOT / "baseline", bundle)
    lead_time_path = bundle / "lead_time.yaml"
    raw = yaml.safe_load(lead_time_path.read_text())
    inbound = raw["edge_groups"]["INBOUND"]
    if not keep_canonical:
        del raw["edge_groups"]["INBOUND"]
    raw["edge_groups"][authored_key] = inbound
    lead_time_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValidationError, match="canonical lane_type spelling"):
        load_test_scenario_components(ScenarioReference(path="scenario"), workspace_root=tmp_path)


@pytest.mark.parametrize(
    ("child", "path", "value", "diagnostic"),
    [
        ("demand", ("target_nodes", "warehouse_0"), {"mean": 5.0, "std": 1.0}, "not in graph retailer nodes"),
        ("demand", ("target_nodes", "retailer_0", "per_sku", 9999), {"mean": 5.0, "std": 1.0}, "unknown sku_id"),
        (
            "demand",
            ("target_nodes", "retailer_0", "per_sku", 1010),
            {"mean": 5.0, "std": 1.0},
            "no inbound supply path",
        ),
        (
            "demand",
            ("target_nodes", "retailer_0"),
            {"mean": 5.0, "std": 1.0},
            "scalar values without inbound eligibility",
        ),
        ("initial_state", ("inventory", "missing_node"), 4.0, "not in graph nodes"),
        ("initial_state", ("inventory", "retailer_0"), {9999: 4.0}, "unknown sku_id"),
        ("initial_state", ("inventory", "retailer_0"), {1010: 4.0}, "no inbound supply path"),
        ("initial_state", ("inventory", "retailer_0"), 4.0, "scalar for a partial assortment"),
        (
            "objective",
            ("holding_cost", "missing_node"),
            {"default": 4.0},
            "Objective holding_cost node",
        ),
        (
            "objective",
            ("lost_sales_penalty", "missing_node"),
            {"default": 4.0},
            "Objective lost_sales_penalty node",
        ),
        ("objective", ("holding_cost", "warehouse_0", "per_sku"), {9999: 4.0}, "unknown SKU IDs"),
        ("objective", ("lost_sales_penalty", "retailer_0", "per_sku"), {9999: 4.0}, "unknown SKU IDs"),
        ("objective", ("fixed_order_cost", "missing_node"), 4.0, "Objective fixed_order_cost node"),
        ("lead_time", ("edge_overrides", "MISSING"), {"mean": 2.0}, "not in graph edges"),
        ("lead_time", ("edge_groups", "MISSING"), {"mean": 2.0, "std": 1.0}, "not a known lane_type"),
        ("lead_time", ("edge_groups", "TRANSFER"), None, "has no lead-time edge_group"),
    ],
)
def test_public_loader_rejects_single_consistency_error_before_assembly(
    tmp_path, monkeypatch, child, path, value, diagnostic
):
    bundle = tmp_path / "scenario"
    shutil.copytree(SCENARIO_ROOT / "baseline", bundle)
    child_path = bundle / f"{child}.yaml"
    raw = yaml.safe_load(child_path.read_text())
    cursor = raw
    for key in path[:-1]:
        cursor = cursor[key]
    if value is None:
        del cursor[path[-1]]
    else:
        cursor[path[-1]] = value
    child_path.write_text(yaml.safe_dump(raw))

    def must_not_assemble(*args, **kwargs):
        pytest.fail("consistency rejection must precede all component assembly")

    for component in ("CostModule", "DemandSampler", "LeadTimeModule", "build_scenario_initial_inventory_template"):
        monkeypatch.setattr(f"inventory_lab.config.scenario.{component}", must_not_assemble)
    with pytest.raises(ValueError, match=diagnostic) as error:
        load_test_scenario_components(ScenarioReference(path="scenario"), workspace_root=tmp_path)
    # A valid baseline with one mutation must produce exactly the intended error.
    assert str(error.value).count("\n- ") == 1


@pytest.fixture(params=["disconnected", "partial", "full"])
def demand_assortment_bundle(tmp_path: Path, request: pytest.FixtureRequest):
    """Vary retailer_0 inbound eligibility without changing other bundle contracts."""
    assortment = request.param
    bundle = tmp_path / "scenario"
    shutil.copytree(SCENARIO_ROOT / "baseline", bundle)
    if assortment == "disconnected":
        # Reroute both inbound lanes, preserving their SKU/capacity/lead-time references.
        path = bundle / "graph/compiled_edges.csv"
        with path.open(newline="") as source:
            reader = csv.DictReader(source)
            fields = reader.fieldnames
            rows = list(reader)
        for row in rows:
            if row["to_node_id"] == "4":
                row["to_node_id"] = "5"
    elif assortment == "full":
        path = bundle / "graph/compiled_edge_skus.csv"
        with path.open(newline="") as source:
            reader = csv.DictReader(source)
            fields = reader.fieldnames
            rows = list(reader)
        supplied = {row["sku_id"] for row in rows if row["edge_id"] in {"E-3", "E-7"}}
        for sku in sorted({row["sku_id"] for row in rows} - supplied):
            rows.append(dict(rows[0], edge_id="E-3", sku_id=sku, cost_per_unit=""))
    if assortment != "partial":
        assert fields is not None
        with path.open("w", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return bundle, assortment


@pytest.mark.parametrize("per_sku", [False, True], ids=["scalar", "per-sku"])
def test_demand_full_assortment_requires_inbound_eligibility(
    demand_assortment_bundle, per_sku: bool
) -> None:
    bundle, assortment = demand_assortment_bundle
    parameters = {"mean": 5.0, "std": 0.0}
    demand = yaml.safe_load((bundle / "demand.yaml").read_text())
    demand["target_nodes"] = {
        "retailer_0": {"per_sku": dict.fromkeys(range(1001, 1011), parameters)}
        if per_sku else parameters
    }
    (bundle / "demand.yaml").write_text(yaml.safe_dump(demand))
    reference = ScenarioReference(path="scenario")
    if assortment != "full":
        diagnostic = "no inbound supply path" if per_sku else "scalar values"
        with pytest.raises(ValueError, match=f"Demand target_node 'retailer_0'.*{diagnostic}"):
            load_test_scenario_components(reference, workspace_root=bundle.parent)
        return

    components = load_test_scenario_components(reference, workspace_root=bundle.parent)
    expected = torch.zeros(2, 10)
    expected[0] = 5
    torch.testing.assert_close(components.demand_sampler.mu, expected, rtol=0, atol=0)
    torch.testing.assert_close(components.demand_sampler.sigma, torch.zeros_like(expected))
    torch.testing.assert_close(components.demand_sampler.sample(2), expected.expand(2, -1, -1))


def test_eligible_explicit_subset_keeps_omitted_pairs_zero(demand_assortment_bundle) -> None:
    bundle, assortment = demand_assortment_bundle
    demand = yaml.safe_load((bundle / "demand.yaml").read_text())
    demand["target_nodes"] = {"retailer_0": {"per_sku": {1001: {"mean": 5.0, "std": 0.0}}}}
    (bundle / "demand.yaml").write_text(yaml.safe_dump(demand))
    reference = ScenarioReference(path="scenario")
    if assortment == "disconnected":
        with pytest.raises(ValueError, match=r"retailer_0.*sku_id 1001.*no inbound supply path"):
            load_test_scenario_components(reference, workspace_root=bundle.parent)
        return

    components = load_test_scenario_components(reference, workspace_root=bundle.parent)
    expected = torch.zeros(2, 10)
    expected[0, 0] = 5
    torch.testing.assert_close(components.demand_sampler.mu, expected, rtol=0, atol=0)
    torch.testing.assert_close(components.demand_sampler.sigma, torch.zeros_like(expected))
    torch.testing.assert_close(components.demand_sampler.sample(2), expected.expand(2, -1, -1))


def test_configured_numeric_costs_are_assembled_from_bundle(tmp_path):
    bundle = tmp_path / "scenario"
    shutil.copytree(SCENARIO_ROOT / "baseline", bundle)
    objective = yaml.safe_load((bundle / "objective.yaml").read_text())
    objective.update(
        holding_cost={
            "warehouse_0": {"default": 2.25},
            "retailer_0": {"default": 3.5},
        },
        lost_sales_penalty={
            "retailer_0": {"default": 17.0},
            "retailer_1": {"default": 29.0},
        },
        fixed_order_cost={"retailer_0": 11.0},
        variable_order_cost={"default_per_unit": 4.5},
        shipping_cost={"default_per_unit": 2.75},
    )
    (bundle / "objective.yaml").write_text(yaml.safe_dump(objective))
    components = load_test_scenario_components(ScenarioReference(path="scenario"), workspace_root=tmp_path)
    graph = components.graph
    costs = components.cost_module.actual_parameters
    torch.testing.assert_close(costs.holding[graph.node_name_to_idx["warehouse_0"]], torch.full((10,), 2.25))
    torch.testing.assert_close(costs.holding[graph.node_name_to_idx["retailer_0"]], torch.full((10,), 3.5))
    torch.testing.assert_close(costs.lost_sales_penalty, torch.tensor([[17.0] * 10, [29.0] * 10]))
    # E-3 has physical setup 50 plus retailer_0 business setup 11;
    # transport SKU override 0.6 plus authored shipping addition 2.75.
    edge, sku = graph.edge_id_to_idx["E-3"], graph.sku_id_to_idx[1001]
    assert costs.fixed_order[edge].item() == pytest.approx(61.0)
    assert costs.variable_order[edge, sku].item() == pytest.approx(4.5)
    assert costs.shipping[edge, sku].item() == pytest.approx(3.35)


@pytest.mark.parametrize("mean,override,expected_depth", [(1000.0, 1.0, 1), (1.49999999, None, 2)])
def test_custom_fixed_support_propagates_to_state_and_scratch(tmp_path, mean, override, expected_depth):
    from inventory_lab.sim.buffers import StepBuffers
    from inventory_lab.sim.state import SimState

    bundle = tmp_path / "scenario"
    shutil.copytree(SCENARIO_ROOT / "baseline", bundle)
    raw = yaml.safe_load((bundle / "lead_time.yaml").read_text())
    raw.update(mode="fixed", family="deterministic", clamp_max=None, integer_projection="round")
    raw["edge_groups"] = {name: {"mean": mean} for name in raw["edge_groups"]}
    raw["edge_overrides"] = {} if override is None else {
        f"E-{index}": {"mean": override} for index in range(1, 8)
    }
    (bundle / "lead_time.yaml").write_text(yaml.safe_dump(raw))
    components = load_test_scenario_components(ScenarioReference(path="scenario"), workspace_root=tmp_path)
    graph, module = components.graph, components.lead_time_module
    state = SimState.zeros(2, graph, module.L_max, "cpu", components.initial_inventory_template)
    scratch = StepBuffers.create(2, graph, module.L_max, "cpu")
    assert module.L_max == expected_depth
    assert (module.sample(2) == expected_depth).all()
    for pipeline in (state.pipeline, scratch.new_pipeline):
        assert pipeline.shape == (2, 7, 10, expected_depth)
        assert pipeline.untyped_storage().nbytes() == 2 * 7 * 10 * expected_depth * 4
    if override is not None:
        # Compare storage arithmetic only; never allocate the old oversized state.
        previous_bytes = 2 * 7 * 10 * 1000 * 4
        assert previous_bytes == state.pipeline.untyped_storage().nbytes() * 1000


@pytest.mark.parametrize(
    "relative_path",
    [
        "scenario.yaml",
        "demand.yaml",
        "lead_time.yaml",
        "objective.yaml",
        "initial_state.yaml",
        "supplier.yaml",
        *[f"graph/{name}" for name in sorted(GRAPH_INPUT_FILENAMES)],
    ],
)
def test_component_loading_rejects_declared_bytes_changed_after_initial_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relative_path: str
) -> None:
    bundle = tmp_path / "scenario"
    shutil.copytree(SCENARIO_ROOT / "baseline", bundle)
    initial_digest = scenario_bundle_digest(bundle)
    digest_calls = 0

    def digest_then_mutate(root: str | Path) -> str:
        nonlocal digest_calls
        digest = scenario_bundle_digest(root)
        digest_calls += 1
        if digest_calls == 1:
            assert digest == initial_digest
            target = bundle / relative_path
            # Valid whitespace changes identity without triggering schema errors.
            target.write_bytes(target.read_bytes() + b"\n")
        return digest

    monkeypatch.setattr(
        "inventory_lab.config.scenario.scenario_bundle_digest", digest_then_mutate
    )
    with pytest.raises(ValueError, match="Scenario bundle changed during component construction"):
        load_test_scenario_components(ScenarioReference(path="scenario"), workspace_root=tmp_path, device="cpu")
    assert digest_calls == 2


def test_component_loading_verifies_after_final_component_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "scenario"
    shutil.copytree(SCENARIO_ROOT / "baseline", bundle)

    def build_then_mutate(*args, **kwargs):
        template = build_scenario_initial_inventory_template(*args, **kwargs)
        target = bundle / "initial_state.yaml"
        target.write_bytes(target.read_bytes() + b"\n")
        return template

    monkeypatch.setattr(
        "inventory_lab.config.scenario.build_scenario_initial_inventory_template",
        build_then_mutate,
    )
    with pytest.raises(ValueError, match="Scenario bundle changed during component construction"):
        load_test_scenario_components(ScenarioReference(path="scenario"), workspace_root=tmp_path, device="cpu")


def test_component_manifest_is_parsed_after_initial_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "scenario"
    shutil.copytree(SCENARIO_ROOT / "baseline", bundle)
    alternate = bundle / "alternate-demand.yaml"
    alternate.write_bytes((bundle / "demand.yaml").read_bytes())
    digest_calls = 0

    def change_manifest_then_digest(root: str | Path) -> str:
        nonlocal digest_calls
        digest_calls += 1
        if digest_calls == 1:
            manifest_path = bundle / "scenario.yaml"
            manifest = yaml.safe_load(manifest_path.read_text())
            manifest["demand"] = alternate.name
            manifest_path.write_text(yaml.safe_dump(manifest))
            # The old path is now undeclared and must never be parsed.
            (bundle / "demand.yaml").write_text("invalid old demand")
        return scenario_bundle_digest(root)

    monkeypatch.setattr(
        "inventory_lab.config.scenario.scenario_bundle_digest", change_manifest_then_digest
    )
    components = load_test_scenario_components(
        ScenarioReference(path="scenario"), workspace_root=tmp_path, device="cpu"
    )
    assert components.scenario.config.demand == alternate.name
    assert components.scenario.digest == scenario_bundle_digest(bundle)
    assert digest_calls == 2
