# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Clean-cutover configuration boundary tests."""

from __future__ import annotations

import importlib
import importlib.util

import pytest
from pydantic import ValidationError

import inventory_lab.config as config
from inventory_lab.config import ObjectiveConfig, ObservationConstructionConfig, ScenarioConfig
from tests.scenario_fixtures import load_test_scenario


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
        "NetworkConfig",
        "NodeConfig",
        "EdgeConfig",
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
def test_removed_models_are_not_public(name: str) -> None:
    assert name not in config.__all__
    assert not hasattr(config, name)


def test_removed_network_module_cannot_be_imported() -> None:
    assert importlib.util.find_spec("inventory_lab.config.network") is None
    with pytest.raises(ModuleNotFoundError, match=r"inventory_lab\.config\.network"):
        importlib.import_module("inventory_lab.config.network")


def test_scenario_objective_rejects_removed_accounting_field() -> None:
    objective = load_test_scenario("baseline").objective.model_dump()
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


@pytest.fixture(params=[config.EdgeGroupParams, config.EdgeOverrideParams])
def lead_time_params_type(request):
    return request.param


@pytest.mark.parametrize(
    "parameters",
    [
        {},
        {"mean": None, "std": None},
        {"mean": 1.234567890123},
        {"std": 0.0},
        {"std": 1e-50},
        {"mean": float.fromhex("0x1p-149"), "std": float.fromhex("0x1p-149")},
        {"mean": float.fromhex("0x1.fffffep127"), "std": float.fromhex("0x1.fffffep127")},
        {"probabilities": {1: 0.25, 3: 0.75}},
    ],
)
def test_lead_time_parameters_preserve_optional_fields_and_authored_values(
    lead_time_params_type, parameters,
):
    actual = lead_time_params_type.model_validate(parameters)
    expected = {"mean": None, "std": None, "probabilities": None, **parameters}
    assert actual.model_dump() == expected
    assert lead_time_params_type.model_validate_json(actual.model_dump_json()) == actual


@pytest.mark.parametrize(
    ("parameters", "field", "message"),
    [
        ({"mean": 0}, "mean", "mean must be positive"),
        ({"mean": -1}, "mean", "mean must be positive"),
        ({"mean": 1e-50}, "mean", "mean must remain positive when represented as float32"),
        ({"std": -1}, "std", "std must be non-negative"),
        ({"extra": 1}, "extra", "Extra inputs are not permitted"),
        *[
            ({field: value}, field, f"{field} must be a finite float32 value")
            for field in ("mean", "std")
            for value in (float("nan"), float("inf"), float("-inf"), 1e39)
        ],
    ],
)
def test_lead_time_parameters_reject_invalid_values(lead_time_params_type, parameters, field, message):
    with pytest.raises(ValidationError, match=message) as caught:
        lead_time_params_type.model_validate(parameters)
    assert caught.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize("key", ["1", True, 1.0, 1.5])
def test_lead_time_parameters_require_strict_integer_probability_keys(lead_time_params_type, key):
    with pytest.raises(ValidationError, match="Input should be a valid integer") as caught:
        lead_time_params_type.model_validate({"probabilities": {key: 1.0}})
    error = caught.value.errors()[0]
    assert error["type"] == "int_type"
    assert error["loc"][0] == "probabilities"
    assert error["loc"][-1] == "[key]"
