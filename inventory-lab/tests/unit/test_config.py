"""Clean-cutover configuration boundary tests."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import pytest
from pydantic import ValidationError

import inventory_lab.config as config
from inventory_lab.config import (
    ObjectiveConfig,
    ObservationConstructionConfig,
    ScenarioConfig,
    load_scenario,
)


def test_legacy_top_level_experiment_shape_is_strictly_rejected() -> None:
    legacy = {
        "metadata": {"name": "old"},
        "network": "networks/baseline",
        "compute": "runtime/compute.yaml",
        "demand": "demand/normal.yaml",
        "lead_time": "lead_times/fixed.yaml",
        "cost": "costs/baseline.yaml",
        "policy": "policies/ss.yaml",
        "simulator": "simulator/gpu.yaml",
        "training": "training/ppo.yaml",
        "evaluation": "evaluation/monte_carlo.yaml",
    }
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ScenarioConfig.model_validate(legacy)


@pytest.mark.parametrize(
    "name",
    [
        "SimulatorConfig",
        "DemandConfig",
        "DemandSamplingConfig",
        "LeadTimeConfig",
        "LeadTimeSamplingConfig",
        "CostConfig",
        "AccountingConfig",
        "EvaluationConfig",
        "StressTestConfig",
        "TrainingConfig",
        "TrainingParams",
    ],
)
def test_legacy_section_models_are_not_public(name: str) -> None:
    assert name not in config.__all__
    assert not hasattr(config, name)


@pytest.mark.parametrize("name", ["NetworkConfig", "NodeConfig", "EdgeConfig"])
def test_removed_network_models_are_not_public(name: str) -> None:
    assert name not in config.__all__
    assert not hasattr(config, name)


def test_removed_network_module_cannot_be_imported() -> None:
    assert importlib.util.find_spec("inventory_lab.config.network") is None
    with pytest.raises(ModuleNotFoundError, match=r"inventory_lab\.config\.network"):
        importlib.import_module("inventory_lab.config.network")


def test_supported_sources_do_not_reference_removed_network_authoring_api() -> None:
    repository = Path(__file__).resolve().parents[3]
    roots = (
        repository / "inventory-lab" / "src",
        repository / "inventory-lab" / "examples",
        repository / "inventory-lab" / "README.md",
        repository / "inventory-lab" / "tests" / "README.md",
        repository / "docs",
        repository / "agent" / "src",
    )
    obsolete_tokens = (
        "NetworkConfig",
        "NodeConfig",
        "EdgeConfig",
        "inventory_lab.config.network",
        "from .network import",
        "arbitrary node ordering in YAML",
    )
    supported_suffixes = {".py", ".md", ".yaml", ".yml"}
    paths = []
    for root in roots:
        paths.extend(
            [root] if root.is_file() else [path for path in root.rglob("*") if path.suffix in supported_suffixes]
        )
    matches = {
        path.relative_to(repository).as_posix(): token
        for path in paths
        for token in obsolete_tokens
        if token in path.read_text(encoding="utf-8")
    }
    assert matches == {}


def test_scenario_objective_rejects_removed_accounting_field() -> None:
    objective = load_scenario("baseline").objective.model_dump()
    objective["accounting"] = {"aggregate_on_device": True}
    with pytest.raises(ValidationError, match="accounting"):
        ObjectiveConfig.model_validate(objective)


def test_observation_config_rejects_removed_action_mask_field() -> None:
    with pytest.raises(ValidationError, match="include_action_mask"):
        ObservationConstructionConfig.model_validate({"include_action_mask": False})


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"mean": 3.0}, "Both scalar mean and std"),
        ({"std": 1.0}, "Both scalar mean and std"),
        ({"mean": 3.0, "std": 1.0, "per_sku": {1001: {"mean": 3.0, "std": 1.0}}}, "not both"),
        ({}, "Provide scalar mean/std"),
        ({"per_sku": {}}, "cannot be empty"),
        ({"mean": 3.0, "std": -1.0}, "std must be non-negative"),
        ({"per_sku": {1001: {"mean": 3.0, "std": -1.0}}}, "std must be non-negative"),
    ],
)
def test_demand_forms_reject_single_invalid_contract(parameters, message):
    with pytest.raises(ValidationError, match=message):
        config.ActualDemandConfig.model_validate(
            {
                "family": "normal",
                "nonnegative_projection": "clamp_zero",
                "integer_projection": "round",
                "target_nodes": {"retailer_0": parameters},
            }
        )


def test_actual_demand_rejects_empty_targets():
    with pytest.raises(ValidationError, match="target_nodes cannot be empty"):
        config.ActualDemandConfig.model_validate(
            {
                "family": "normal",
                "nonnegative_projection": "clamp_zero",
                "integer_projection": "round",
                "target_nodes": {},
            }
        )


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"mode": "fixed", "family": "normal"}, "requires family='deterministic'"),
        ({"mode": "stochastic", "family": "deterministic"}, "requires family='normal'"),
        ({"clamp_min": 0}, "clamp_min must be >= 1"),
        ({"clamp_min": 5, "clamp_max": 4}, "greater than or equal"),
        ({"clamp_min": None, "clamp_max": 0}, "greater than or equal"),
        ({"clamp_max": None}, "explicit clamp_max"),
        ({"edge_groups": {"INBOUND": {"mean": 3.0}}}, "std is required"),
        ({"edge_groups": {"INBOUND": {"mean": 3.0, "std": -1.0}}}, "std must be non-negative"),
        ({"edge_overrides": {"E-1": {"std": -1.0}}}, "std must be non-negative"),
        ({"edge_groups": {}}, "edge_groups cannot be empty"),
    ],
)
def test_lead_time_model_rejects_invalid_combinations(updates, message):
    raw = {
        "mode": "stochastic",
        "family": "normal",
        "bucket_semantics": "discrete_arrival_buckets",
        "integer_projection": "round",
        "clamp_min": 1,
        "clamp_max": 8,
        "edge_groups": {"INBOUND": {"mean": 3.0, "std": 1.0}},
    }
    raw.update(updates)
    with pytest.raises(ValidationError, match=message):
        config.ActualLeadTimeConfig.model_validate(raw)
