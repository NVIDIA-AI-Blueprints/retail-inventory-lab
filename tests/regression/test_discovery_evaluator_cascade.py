"""Discovery evaluation cascade and multi-objective scoring tests."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from inventory_lab.discovery.evaluator import run_discover_evaluate
from inventory_lab.discovery.models import EvaluationGateResult


def _default_mdp_declaration() -> dict:
    return {
        "state_variables": {"reads": ["observation"], "changes": []},
        "decision_variables": {
            "emits": "(B, |F|) nonnegative shipment quantities over eligible edge-SKU pairs",
            "changes": [],
        },
        "exogenous_information": {"reads": [], "changes": []},
        "transition_function": {"reads": "simulator outputs only", "changes": []},
        "objective_function": {
            "training_proxy": None,
            "final_metric": "mean_total_cost",
            "changes": [],
        },
    }


def _default_candidate_metadata() -> dict:
    return {
        "hypothesis": "cascade fixture preserves simulator semantics",
        "mdp_declaration": _default_mdp_declaration(),
        "allowed_imports": ["torch"],
        "mutation_scope": ["candidate_policy"],
        "device": "cpu",
        "budgets": {"timeout_sec": 20, "memory_bytes": -1, "device": "cpu"},
    }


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
            "num_envs": 1,
            "episode_horizon": 1,
        },
    )


def _discovery_config(tmp_path: Path) -> Path:
    search = _seed_bundle(
        tmp_path,
        name="search_test",
        split="search",
        visible=True,
        seeds=[11],
    )
    validation = _seed_bundle(
        tmp_path,
        name="validation_test",
        split="validation",
        visible=True,
        seeds=[33],
    )
    promotion = _seed_bundle(
        tmp_path,
        name="hidden_promotion_test",
        split="promotion",
        visible=False,
        seeds=[999_991, 999_992],
    )
    raw = {
        "name": "discovery_cascade_test",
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
            "mutation_scope": ["candidate_policy"],
        },
        "seeds": {
            "search": str(search),
            "validation": str(validation),
            "promotion": str(promotion),
            "common_random_numbers": True,
        },
        "cascade": {
            "enabled": True,
            "stop_on_failed_gate": True,
            "require_non_worse_for_expensive_gates": True,
            "expensive_gate_kinds": [
                "ts1_validation_ranking",
                "ts2_scaled_ranking",
                "held_out_promotion",
                "champion_bakeoff",
            ],
        },
        "scoring": {
            "primary_metric": "mean_total_cost",
            "pareto_metrics": [
                "mean_total_cost",
                "fill_rate",
                "service_level",
                "runtime_sec",
                "peak_memory_bytes",
            ],
            "lower_is_better": [
                "mean_total_cost",
                "runtime_sec",
                "peak_memory_bytes",
                "std_total_cost",
            ],
            "higher_is_better": ["fill_rate", "service_level"],
            "user_preference_weights": {"mean_total_cost": 1.0, "runtime_sec": 0.01},
            "max_percent_delta_for_escalation": 0.0,
        },
        "gates": [
            {
                "name": "static_scan",
                "kind": "static_scan",
                "seed_split": "search",
                "budget": {"timeout_sec": 5, "memory_bytes": -1, "device": "cpu"},
            },
            {
                "name": "tiny_invariant_rollout",
                "kind": "toy_invariant_rollout",
                "seed_split": "search",
                "budget": {
                    "timeout_sec": 20,
                    "memory_bytes": -1,
                    "device": "cpu",
                    "num_envs": 1,
                    "episode_horizon": 1,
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
                    "num_envs": 1,
                    "episode_horizon": 1,
                },
            },
            {
                "name": "ts1_search_ranking",
                "kind": "ts1_search_ranking",
                "seed_split": "search",
                "budget": {
                    "timeout_sec": 20,
                    "memory_bytes": -1,
                    "device": "cpu",
                    "num_envs": 1,
                    "episode_horizon": 1,
                },
            },
            {
                "name": "ts1_validation_ranking",
                "kind": "ts1_validation_ranking",
                "seed_split": "validation",
                "budget": {
                    "timeout_sec": 20,
                    "memory_bytes": -1,
                    "device": "cpu",
                    "num_envs": 1,
                    "episode_horizon": 1,
                },
            },
        ],
    }
    return _write_yaml(tmp_path / "discovery_cascade.yaml", raw)


def _candidate_file(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "candidate.py"
    path.write_text(
        f"CANDIDATE_METADATA = {_default_candidate_metadata()!r}\n\n{body}",
        encoding="utf-8",
    )
    return path


def _over_order_candidate(tmp_path: Path) -> Path:
    return _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        return torch.full(
            (observation.shape[0], context.action_dim),
            1000.0,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )


def _bad_shape_candidate(tmp_path: Path) -> Path:
    return _candidate_file(
        tmp_path,
        """
import torch


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        pass

    def act(self, observation, context):
        return torch.zeros(
            observation.shape[0],
            context.action_dim - 1,
            dtype=torch.float32,
            device=observation.device,
        )
""",
    )


def test_cascade_runs_visible_gates_and_writes_structured_artifacts(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)

    result = run_discover_evaluate(
        config,
        candidate="builtin:ss_policy",
        output=tmp_path / "cascade",
        gate_name="ts1_validation_ranking",
    )

    assert result.score.status == "passed"
    assert result.score.seed_split == "validation"
    assert "weighted_preference_score" in result.score.metrics
    summary = json.loads(
        Path(result.score.artifacts["cascade_summary"]).read_text(encoding="utf-8")
    )
    assert [entry["gate_name"] for entry in summary["entries"]] == [
        "tiny_invariant_rollout",
        "baseline_smoke",
        "ts1_search_ranking",
        "ts1_validation_ranking",
    ]
    assert summary["final_gate"]["gate_name"] == "ts1_validation_ranking"
    assert Path(summary["final_gate"]["run_dir"]).is_dir()
    assert Path(result.score.artifacts["cascade_final_gate_score"]).is_file()
    for entry in summary["entries"]:
        key = f"evaluation_gate_result_{entry['gate_name']}"
        assert Path(result.score.artifacts[key]).exists()
    assert summary["entries"][-1]["escalation_decision"] == "cascade_complete"

    record_payload = json.loads(
        Path(result.score.artifacts["candidate_record"]).read_text(encoding="utf-8")
    )
    manifest_payload = json.loads(
        Path(result.score.artifacts["manifest"]).read_text(encoding="utf-8")
    )
    assert "cascade_final_gate_run_dir" not in record_payload["artifact_paths"]
    assert "cascade_final_gate_run_dir" not in manifest_payload["candidate"]["artifact_paths"]
    assert "cascade_final_gate_run_dir" not in manifest_payload["artifacts"]

    gate_path = Path(result.score.artifacts["evaluation_gate_result_ts1_validation_ranking"])
    gate_artifact = EvaluationGateResult.model_validate_json(gate_path.read_text(encoding="utf-8"))
    assert gate_artifact.status == "passed"
    assert gate_artifact.seed_split == "validation"
    assert gate_artifact.common_random_numbers is True
    assert gate_artifact.pareto_vector
    for key in (
        "fill_rate",
        "service_level",
        "lost_sales",
        "inventory_turns",
        "working_capital",
        "runtime",
        "memory",
        "variance",
        "var_95",
        "cvar_95",
        "reproducibility",
        "complexity",
        "maintainability",
    ):
        assert key in gate_artifact.component_kpis


def test_cascade_stops_before_expensive_gate_when_candidate_is_not_promising(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)

    result = run_discover_evaluate(
        config,
        candidate=str(_over_order_candidate(tmp_path)),
        output=tmp_path / "not_promising",
        gate_name="ts1_validation_ranking",
    )

    assert result.score.status == "passed"
    summary = json.loads(
        Path(result.score.artifacts["cascade_summary"]).read_text(encoding="utf-8")
    )
    assert summary["entries"][-1]["gate_name"] == "ts1_search_ranking"
    assert summary["entries"][-1]["escalation_decision"] == "stopped_not_promising"
    assert summary["skipped_entries"][-1]["gate_name"] == "ts1_validation_ranking"
    assert summary["skipped_entries"][-1]["status"] == "skipped"
    skipped_path = Path(result.score.artifacts["evaluation_gate_result_ts1_validation_ranking"])
    skipped_artifact = EvaluationGateResult.model_validate_json(
        skipped_path.read_text(encoding="utf-8")
    )
    assert skipped_artifact.status == "skipped"
    assert skipped_artifact.escalation_decision == "stopped_not_promising"
    assert not (result.run_dir / "gate_runs" / "ts1_validation_ranking").exists()


def test_cascade_stops_on_hard_gate_failure(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)

    result = run_discover_evaluate(
        config,
        candidate=str(_bad_shape_candidate(tmp_path)),
        output=tmp_path / "hard_failure",
        gate_name="baseline_smoke",
    )

    assert result.score.status == "failed"
    assert result.score.failure_category == "shape_or_device_mismatch"
    summary = json.loads(
        Path(result.score.artifacts["cascade_summary"]).read_text(encoding="utf-8")
    )
    assert [entry["gate_name"] for entry in summary["entries"]] == ["tiny_invariant_rollout"]
    assert summary["entries"][0]["escalation_decision"] == "stopped_failed_gate"
    assert summary["skipped_entries"][-1]["gate_name"] == "baseline_smoke"
    skipped_path = Path(result.score.artifacts["evaluation_gate_result_baseline_smoke"])
    skipped_artifact = EvaluationGateResult.model_validate_json(
        skipped_path.read_text(encoding="utf-8")
    )
    assert skipped_artifact.status == "skipped"
    assert skipped_artifact.failure_category == "shape_or_device_mismatch"
    assert not (result.run_dir / "gate_runs" / "baseline_smoke").exists()
