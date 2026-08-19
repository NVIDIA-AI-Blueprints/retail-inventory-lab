"""Standalone scenario manifest tests."""

from __future__ import annotations

from pathlib import Path

from inventory_lab.config import EvaluationProtocol, RuntimeConfig, load_scenario
from inventory_lab.evaluation.manifest import ExperimentManifest, build_scenario_manifest


def test_scenario_manifest_round_trip(tmp_path: Path) -> None:
    scenario = load_scenario("baseline")
    protocol = EvaluationProtocol(
        num_episodes=2, episode_seeds=[11, 22], metrics=["total_cost"]
    )
    manifest = build_scenario_manifest(
        scenario=scenario,
        runtime=RuntimeConfig(device="cpu", num_envs=2),
        evaluation_protocol=protocol,
        base_seed=7,
        horizon=3,
    )
    path = manifest.save(tmp_path)
    loaded = ExperimentManifest.load(path)
    assert loaded.experiment_name == "baseline"
    assert loaded.config_snapshot["scenario"]["digest"] == scenario.digest
    assert loaded.seeds == [7, 11, 22]
