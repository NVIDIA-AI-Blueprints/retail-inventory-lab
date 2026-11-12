# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone scenario manifest tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from inventory_lab.config import EvaluationProtocol, RuntimeConfig, scenario_components_digest
from inventory_lab.evaluation.manifest import (
    ExperimentManifest,
    build_scenario_manifest,
    completed_execution_identity,
)
from tests.scenario_fixtures import load_test_scenario_components


def test_scenario_manifest_round_trip(tmp_path: Path) -> None:
    components = load_test_scenario_components("baseline", device="cpu")
    protocol = EvaluationProtocol(
        num_episodes=2, episode_seeds=[11, 22], metrics=["total_cost"]
    )
    manifest = build_scenario_manifest(
        scenario_components=components,
        execution_identity=completed_execution_identity(
            source_scenario_digest=components.scenario.digest,
            execution_digest=scenario_components_digest(components),
        ),
        runtime=RuntimeConfig(device="cpu", num_envs=2),
        evaluation_protocol=protocol,
        base_seed=7,
        horizon=3,
    )
    path = manifest.save(tmp_path)
    loaded = ExperimentManifest.load(path)
    assert loaded.experiment_name == "baseline"
    assert loaded.config_snapshot["scenario"]["digest"] == components.scenario.digest
    assert loaded.seeds == [7, 11, 22]
    assert loaded.execution_identity == manifest.execution_identity


def test_scenario_manifest_rejects_inconsistent_completed_identity() -> None:
    components = load_test_scenario_components("baseline", device="cpu")
    protocol = EvaluationProtocol(
        num_episodes=1, episode_seeds=[11], metrics=["total_cost"]
    )

    with pytest.raises(ValueError, match="digest does not match scenario components"):
        build_scenario_manifest(
            scenario_components=components,
            execution_identity=completed_execution_identity(
                source_scenario_digest=components.scenario.digest,
                execution_digest="0" * 64,
            ),
            runtime=RuntimeConfig(device="cpu", num_envs=1),
            evaluation_protocol=protocol,
            base_seed=7,
            horizon=3,
        )
