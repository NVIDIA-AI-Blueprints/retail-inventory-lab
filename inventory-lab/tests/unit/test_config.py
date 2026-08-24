"""Clean-cutover configuration boundary tests."""

from __future__ import annotations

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


def test_scenario_objective_rejects_removed_accounting_field() -> None:
    objective = load_scenario("baseline").objective.model_dump()
    objective["accounting"] = {"aggregate_on_device": True}
    with pytest.raises(ValidationError, match="accounting"):
        ObjectiveConfig.model_validate(objective)


def test_observation_config_rejects_removed_action_mask_field() -> None:
    with pytest.raises(ValidationError, match="include_action_mask"):
        ObservationConstructionConfig.model_validate({"include_action_mask": False})
