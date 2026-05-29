"""Phase 2 baseline evidence-pack tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from inventory_lab.discovery.baseline import run_discover_baseline
from inventory_lab.discovery.models import BaselineEvidencePack, DiscoveryScore
from inventory_lab.discovery.seed_visibility import find_seed_id_leaks


def _write_yaml(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _seed_bundle(
    tmp_path: Path,
    *,
    name: str,
    split: str,
    visible: bool,
    seeds: list[int],
) -> Path:
    return _write_yaml(
        tmp_path / f"{name}.yaml",
        {
            "name": name,
            "split": split,
            "candidate_visible": visible,
            "common_random_numbers": True,
            "deterministic_stream_replay": True,
            "seed_ids": seeds,
            "num_envs": 2,
            "episode_horizon": 2,
        },
    )


def _discovery_config(tmp_path: Path) -> Path:
    search = _seed_bundle(
        tmp_path,
        name="search_test",
        split="search",
        visible=True,
        seeds=[11, 22],
    )
    validation = _seed_bundle(
        tmp_path,
        name="validation_test",
        split="validation",
        visible=True,
        seeds=[33, 44],
    )
    promotion = _seed_bundle(
        tmp_path,
        name="hidden_promotion_test",
        split="promotion",
        visible=False,
        seeds=[999_991, 999_992],
    )
    return _write_yaml(
        tmp_path / "discovery_baseline.yaml",
        {
            "name": "discovery_baseline_intake_test",
            "schema_version": 1,
            "artifact_root": "artifacts/discovery",
            "target": {
                "scenario": "baseline_structure",
                "experiment": "configs/experiments/baseline_experiment.yaml",
                "primary_metric": "mean_total_cost",
            },
            "candidate": {
                "family": "direct_policy",
                "representations": ["direct_policy"],
                "action_shape": "(B, 37)",
                "allowed_imports": ["torch"],
                "mutation_scope": ["candidate_policy", "candidate_config"],
            },
            "seeds": {
                "search": str(search),
                "validation": str(validation),
                "promotion": str(promotion),
                "common_random_numbers": True,
            },
            "gates": [
                {
                    "name": "static_scan",
                    "kind": "static_scan",
                    "seed_split": "search",
                    "budget": {
                        "timeout_sec": 5,
                        "memory_bytes": -1,
                        "device": "cpu",
                    },
                },
                {
                    "name": "baseline_smoke",
                    "kind": "baseline_smoke",
                    "seed_split": "search",
                    "budget": {
                        "timeout_sec": 20,
                        "memory_bytes": -1,
                        "device": "cpu",
                        "num_envs": 2,
                        "episode_horizon": 2,
                    },
                },
            ],
        },
    )


def test_discover_baseline_writes_reproducible_redacted_pack(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)

    first = run_discover_baseline(config, output=tmp_path / "run_a")
    second = run_discover_baseline(config, output=tmp_path / "run_b")

    pack = BaselineEvidencePack.model_validate_json(
        first.baseline_pack_path.read_text(encoding="utf-8")
    )
    score = DiscoveryScore.model_validate_json(first.score_path.read_text(encoding="utf-8"))

    assert pack.baseline_policy_ref == "configs/policies/ss_policy.yaml"
    assert pack.baseline_policy_kind == "sS"
    assert pack.objective == {
        "primary_metric": "mean_total_cost",
        "direction": "minimize",
        "source": "discovery.target.primary_metric",
    }
    assert pack.constraints["simulator_source_of_truth"] is True
    assert pack.constraints["external_agent_orchestrator_required"] is False
    assert pack.evaluation_budget["gate"] == "baseline_smoke"
    assert pack.evaluation_budget["num_envs"] == 2
    assert pack.evaluation_budget["episode_horizon"] == 2
    assert pack.evaluation_budget["num_episodes"] == 4
    assert pack.seed_split_summaries["search"]["seed_count"] == 2
    assert pack.seed_split_summaries["promotion"]["candidate_visible"] is False
    assert "seed_ids" not in pack.seed_split_summaries["promotion"]
    assert pack.metrics["mean_total_cost"] == score.metrics["mean_total_cost"]
    assert pack.baseline_comparisons[0].baseline_id == "ss_baseline_paper"
    assert pack.baseline_comparisons[0].delta_mean_total_cost == 0.0
    assert pack.trivial_baseline_comparisons[0].baseline_id == "trivial_no_order"
    assert (
        pack.trivial_baseline_comparisons[0].reason
        == "configured baseline compared against trivial no-order policy"
    )
    assert "trivial_no_order_summary" in pack.artifact_paths
    assert pack.gate_results[0].status == "passed"
    assert pack.commands[0]["name"] == "discover-baseline"
    assert pack.commands[0]["agent_runtime"] == "not_required"

    assert first.pack.resolved_config_hash == second.pack.resolved_config_hash
    assert first.pack.baseline_policy_hash == second.pack.baseline_policy_hash
    assert first.pack.score_hash == second.pack.score_hash
    assert first.pack.pack_hash == second.pack.pack_hash
    assert first.pack.baseline_pack_id == second.pack.baseline_pack_id

    pack_text = first.baseline_pack_path.read_text(encoding="utf-8")
    score_text = first.score_path.read_text(encoding="utf-8")
    hidden_seed_ids = [999_991, 999_992]
    assert find_seed_id_leaks(json.loads(pack_text), hidden_seed_ids) == []
    assert find_seed_id_leaks(json.loads(score_text), hidden_seed_ids) == []


def test_discover_baseline_rejects_non_rollout_gate(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)

    with pytest.raises(ValueError, match="requires a rollout gate"):
        run_discover_baseline(config, output=tmp_path / "run", gate_name="static_scan")


def test_discover_baseline_score_and_pack_are_json_artifacts(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)

    result = run_discover_baseline(config, output=tmp_path / "run")

    for path in (
        result.baseline_pack_path,
        result.score_path,
        result.resolved_discovery_config_path,
        result.resolved_experiment_config_path,
        result.baseline_summary_path,
    ):
        assert path.exists()
        assert isinstance(json.loads(path.read_text(encoding="utf-8")), dict)
