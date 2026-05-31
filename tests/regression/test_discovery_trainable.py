"""Trainable discovery candidate regression tests."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from inventory_lab.discovery.evaluator import run_discover_evaluate
from inventory_lab.discovery.trainable_checkpoint import run_trainable_checkpoint_workflow
from inventory_lab.run import run_train

REPO_ROOT = Path(__file__).resolve().parents[2]
TINY_TRAINING_EXPERIMENT = "tests/fixtures/experiment_trainable_tiny.yaml"


def _write_yaml(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _multigpu_tiny_training_experiment(tmp_path: Path) -> Path:
    sim_payload = yaml.safe_load(
        (REPO_ROOT / "tests/fixtures/simulator_train_tiny.yaml").read_text(encoding="utf-8")
    )
    sim_payload["name"] = "train_tiny_multigpu_sim"
    sim_payload["device"] = "cuda"
    sim_path = _write_yaml(tmp_path / "simulator_train_tiny_multigpu.yaml", sim_payload)

    experiment_payload = yaml.safe_load(
        (REPO_ROOT / TINY_TRAINING_EXPERIMENT).read_text(encoding="utf-8")
    )
    experiment_payload["metadata"]["name"] = "discovery_trainable_tiny_multigpu"
    experiment_payload["simulator"] = str(sim_path)
    return _write_yaml(tmp_path / "experiment_trainable_tiny_multigpu.yaml", experiment_payload)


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
        name="search_trainable_test",
        split="search",
        visible=True,
        seeds=[11, 22],
    )
    validation = _seed_bundle(
        tmp_path,
        name="validation_trainable_test",
        split="validation",
        visible=True,
        seeds=[33, 44],
    )
    promotion = _seed_bundle(
        tmp_path,
        name="hidden_promotion_trainable_test",
        split="promotion",
        visible=False,
        seeds=[999_991, 999_992],
    )
    return _write_yaml(
        tmp_path / "discovery_trainable.yaml",
        {
            "name": "discovery_trainable_test",
            "schema_version": 1,
            "artifact_root": "artifacts/discovery",
            "target": {
                "scenario": "baseline_structure",
                "experiment": TINY_TRAINING_EXPERIMENT,
                "primary_metric": "mean_total_cost",
            },
            "candidate": {
                "family": "trainable_policy",
                "representations": ["centralized_mlp"],
                "policy_search_representations": ["centralized_mlp"],
                "implementation_mechanisms": ["trainable_module", "trained_checkpoint"],
                "action_formats": ["raw_representation"],
                "action_shape": "(B, 37)",
                "allowed_imports": ["torch"],
                "mutation_scope": [
                    "candidate_policy",
                    "candidate_config",
                    "training_config",
                ],
            },
            "seeds": {
                "search": str(search),
                "validation": str(validation),
                "promotion": str(promotion),
                "common_random_numbers": True,
            },
            "trainable": {
                "enabled": True,
                "default_stage": "trainable_smoke",
                "stages": {
                    "trainable_smoke": {
                        "evidence_tier": "smoke",
                        "purpose": "tiny trainable wiring smoke",
                        "gate_name": "tiny_invariant_rollout",
                        "ranking_eligible": False,
                        "candidate_context_role": "trainable_smoke_wiring_evidence",
                        "max_wall_clock_sec": 120,
                        "min_total_steps": 1,
                        "checkpoint_selection_metric": "latest_env_steps",
                    },
                    "ts1_ranking_training": {
                        "evidence_tier": "ranking",
                        "purpose": "ranking quality training",
                        "gate_name": "ts1_search_ranking",
                        "ranking_eligible": True,
                        "candidate_context_role": "ts1_ranking_training_evidence",
                        "max_wall_clock_sec": 7200,
                        "min_total_steps": 1000000000,
                        "checkpoint_selection_metric": "min_eval_mean_cost",
                    },
                },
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
                    "name": "tiny_invariant_rollout",
                    "kind": "toy_invariant_rollout",
                    "seed_split": "search",
                    "budget": {
                        "timeout_sec": 60,
                        "memory_bytes": -1,
                        "device": "cpu",
                        "num_envs": 2,
                        "episode_horizon": 2,
                    },
                },
            ],
        },
    )


def _default_metadata(*, implementation: str, checkpoint_path: str | None = None) -> dict:
    metadata = {
        "family": "trainable_policy",
        "representation": "centralized_mlp",
        "policy_search_representation": "centralized_mlp",
        "implementation_mechanism": implementation,
        "action_format": "raw_representation",
        "uses_observation": True,
        "action_decoder": "ppo_raw_to_softplus_scaled_action",
        "feature_contract": {
            "observation_scope": "global",
            "action_decoder": "ppo_raw_to_softplus_scaled_action",
        },
        "model_class": "inventory_lab.policies.mlp_policy.MLPPolicy",
        "training_experiment_path": TINY_TRAINING_EXPERIMENT,
        "training_evidence_tier": "trainable_smoke",
        "checkpoint_selection_metric": "latest_env_steps",
        "hypothesis": "tiny trainable MLP candidate preserves simulator semantics",
        "mdp_declaration": {
            "state_variables": {"reads": ["observation"], "changes": []},
            "decision_variables": {
                "emits": "(B, |F|) nonnegative shipment quantities over eligible edge-SKU pairs",
                "changes": [],
            },
            "exogenous_information": {"reads": [], "changes": []},
            "transition_function": {"reads": "simulator outputs only", "changes": []},
            "objective_function": {
                "training_proxy": "PPO policy gradient over simulator reward",
                "final_metric": "mean_total_cost",
                "changes": [],
            },
        },
        "allowed_imports": ["torch"],
        "mutation_scope": ["candidate_policy", "candidate_config", "training_config"],
        "device": "cpu",
        "budgets": {"timeout_sec": 60, "memory_bytes": -1, "device": "cpu"},
    }
    if checkpoint_path is not None:
        metadata["checkpoint_path"] = checkpoint_path
    return metadata


def _candidate_file(tmp_path: Path, metadata: dict) -> Path:
    path = tmp_path / f"candidate_{metadata['implementation_mechanism']}.py"
    path.write_text(
        f"""
import torch
from torch import nn

CANDIDATE_METADATA = {metadata!r}


class TinyModule(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.net = nn.Linear(obs_dim, action_dim)

    def forward(self, observation):
        return self.net(observation)


class CandidatePolicy:
    family = "trainable_policy"

    def __init__(self, context):
        self.module = TinyModule(context.observation_dim, context.action_dim)

    def reset(self, *, batch_size, device):
        self.batch_size = batch_size
        self.device = device

    def act(self, observation, context):
        return self.module(observation)

    def checkpoint_loader_reference(self, checkpoint_path):
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.module.load_state_dict(payload["policy_state_dict"], strict=False)
""",
        encoding="utf-8",
    )
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_trainable_candidate_invokes_real_training_and_evaluates_checkpoint(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    candidate = _candidate_file(
        tmp_path,
        _default_metadata(implementation="trainable_module"),
    )

    result = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "eval_trainable",
    )

    assert result.score.status == "passed"
    assert result.score.baseline_comparisons
    assert "mean_total_cost" in result.score.metrics
    assert result.candidate_record.model_class == "inventory_lab.policies.mlp_policy.MLPPolicy"
    assert result.candidate_record.training_config_hash
    assert result.candidate_record.checkpoint_hash
    assert result.candidate_record.evaluation_score_path == str(result.score_path)
    assert result.candidate_record.training_evidence_tier == "trainable_smoke"
    assert result.candidate_record.training_ranking_eligible is False
    assert result.candidate_record.training_budget is not None
    assert result.candidate_record.training_budget["evidence_tier"] == "smoke"
    assert result.candidate_record.training_budget["ranking_eligible"] is False
    assert result.candidate_record.selected_checkpoint_metric is not None
    assert result.candidate_record.selected_checkpoint_metric["name"] == "latest_env_steps"

    checkpoint_path = Path(result.candidate_record.checkpoint_path or "")
    assert checkpoint_path.is_file()
    assert checkpoint_path.name == "checkpoint_000001.pt"
    assert result.candidate_record.checkpoint_hash == _sha256(checkpoint_path)
    assert "checkpoint_dir" not in result.candidate_record.artifact_paths

    stage_path = Path(result.candidate_record.artifact_paths["training_stage"])
    curve_path = Path(result.candidate_record.artifact_paths["training_curve"])
    stage = json.loads(stage_path.read_text(encoding="utf-8"))
    curve = json.loads(curve_path.read_text(encoding="utf-8"))
    assert Path(stage["checkpoint_dir"]).is_dir()
    assert stage["entrypoint"] == "inventory_lab.run.run_train"
    assert stage["selected_checkpoint_hash"] == result.candidate_record.checkpoint_hash
    assert stage["training_ranking_eligible"] is False
    assert curve["total_updates"] == 1
    assert curve["total_env_steps"] == 4
    assert result.candidate_record.training_launcher == "in_process"
    assert result.candidate_record.distributed_training is False
    assert result.candidate_record.num_training_ranks == 1
    assert result.candidate_record.training_metrics_path is not None
    assert Path(result.candidate_record.training_metrics_path).is_file()


def test_trainable_candidate_launches_torchrun_for_multigpu_training_experiment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _discovery_config(tmp_path)
    training_experiment = _multigpu_tiny_training_experiment(tmp_path)
    metadata = _default_metadata(implementation="trainable_module")
    metadata["training_experiment_path"] = training_experiment.name
    candidate = _candidate_file(tmp_path, metadata)
    launched_commands: list[list[str]] = []
    original_subprocess_run = subprocess.run

    def fake_run(command, *args, **kwargs):  # type: ignore[no-untyped-def]
        if "torch.distributed.run" not in [str(part) for part in command]:
            return original_subprocess_run(command, *args, **kwargs)
        launched_commands.append([str(part) for part in command])
        assert kwargs["cwd"] == REPO_ROOT
        assert kwargs["check"] is False
        assert kwargs["timeout"] == 120
        output_dir = Path(command[command.index("--output-dir") + 1])
        run_train(REPO_ROOT / TINY_TRAINING_EXPERIMENT, output_dir=output_dir)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("inventory_lab.discovery.evaluator.torch.cuda.device_count", lambda: 8)
    monkeypatch.setattr("inventory_lab.discovery.evaluator.subprocess.run", fake_run)

    result = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "eval_trainable_ddp",
    )

    assert result.score.status == "passed"
    assert launched_commands
    command = launched_commands[0]
    assert "torch.distributed.run" in command
    assert "--nproc_per_node=8" in command
    assert result.candidate_record.training_launcher == "torchrun"
    assert result.candidate_record.distributed_training is True
    assert result.candidate_record.num_training_ranks == 8
    assert result.candidate_record.training_metrics_path is not None
    assert Path(result.candidate_record.training_metrics_path).is_file()

    stage = json.loads(
        Path(result.candidate_record.artifact_paths["training_stage"]).read_text(encoding="utf-8")
    )
    assert stage["training_launcher"] == "torchrun"
    assert stage["distributed_training"] is True
    assert stage["num_training_ranks"] == 8
    assert stage["training_metrics_path"] == result.candidate_record.training_metrics_path


def test_ranking_trainable_stage_rejects_tiny_smoke_budget(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    payload["trainable"]["stages"]["ts1_ranking_training"]["checkpoint_selection_metric"] = (
        "latest_env_steps"
    )
    _write_yaml(config, payload)
    metadata = _default_metadata(implementation="trainable_module")
    metadata["training_evidence_tier"] = "ts1_ranking_training"
    metadata["checkpoint_selection_metric"] = "latest_env_steps"
    candidate = _candidate_file(tmp_path, metadata)

    result = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "eval_ranking_budget",
    )

    assert result.score.status == "failed"
    assert result.score.failure_category == "timeout"
    assert "min_total_steps" in (result.score.failure_reason or "")
    assert "training_failure" in result.score.artifacts
    assert result.candidate_record.representation == "centralized_mlp"
    assert result.candidate_record.implementation_mechanism == "trainable_module"
    assert result.candidate_record.training_evidence_tier == "ts1_ranking_training"
    assert result.candidate_record.training_ranking_eligible is True
    assert result.candidate_record.training_config_hash
    assert "training_failure" in result.candidate_record.artifact_paths


def test_training_failure_maps_to_hard_rejection_category(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _discovery_config(tmp_path)
    candidate = _candidate_file(
        tmp_path,
        _default_metadata(implementation="trainable_module"),
    )

    def fail_training(*args, **kwargs):
        raise RuntimeError("loss is nan")

    monkeypatch.setattr("inventory_lab.run.run_train", fail_training)

    result = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "eval_failed_training",
    )

    assert result.score.status == "failed"
    assert result.score.failure_category == "nan_or_inf"
    assert "training_failure" in result.score.artifacts
    assert result.candidate_record.representation == "centralized_mlp"
    assert result.candidate_record.implementation_mechanism == "trainable_module"
    assert result.candidate_record.training_evidence_tier == "trainable_smoke"
    assert result.candidate_record.training_ranking_eligible is False
    assert result.candidate_record.training_config_hash
    failure_path = result.run_dir / result.score.candidate_id / "training_failure.json"
    payload = json.loads(failure_path.read_text(encoding="utf-8"))
    assert payload["failure_category"] == "nan_or_inf"


def test_checkpoint_backed_candidate_uses_evaluator_loaded_policy(
    tmp_path: Path,
) -> None:
    checkpoint_dir = tmp_path / "real_training_output"
    run_train(REPO_ROOT / TINY_TRAINING_EXPERIMENT, output_dir=checkpoint_dir)
    checkpoint = checkpoint_dir / "checkpoint_000001.pt"
    assert checkpoint.is_file()

    candidate_checkpoint = tmp_path / "checkpoint_000001.pt"
    shutil.copy2(checkpoint, candidate_checkpoint)
    config = _discovery_config(tmp_path)
    candidate = _candidate_file(
        tmp_path,
        _default_metadata(
            implementation="trained_checkpoint",
            checkpoint_path=candidate_checkpoint.name,
        ),
    )

    result = run_discover_evaluate(
        config,
        candidate=str(candidate),
        output=tmp_path / "eval_checkpoint",
    )

    assert result.score.status == "passed"
    assert result.candidate_record.implementation_mechanism == "trained_checkpoint"
    assert Path(result.candidate_record.checkpoint_path or "") == candidate_checkpoint
    assert result.candidate_record.checkpoint_hash == _sha256(candidate_checkpoint)
    assert result.score.baseline_comparisons


def test_trainable_checkpoint_workflow_records_ranking_stage_evidence(
    tmp_path: Path,
) -> None:
    config = _discovery_config(tmp_path)
    payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    payload["trainable"]["stages"]["ts1_ranking_training"].update(
        {
            "gate_name": "tiny_invariant_rollout",
            "max_wall_clock_sec": 120,
            "min_total_steps": 1,
            "checkpoint_selection_metric": "latest_env_steps",
        }
    )
    _write_yaml(config, payload)

    result = run_trainable_checkpoint_workflow(
        config,
        run_dir=tmp_path / "trainable_run",
        training_experiment_path=REPO_ROOT / TINY_TRAINING_EXPERIMENT,
        stage_name="ts1_ranking_training",
        gate_name="tiny_invariant_rollout",
        candidate_id="trainable_centralized_mlp_rank",
    )

    assert result.evaluation_result.score.status == "passed"
    assert result.candidate_node.status == "passed"
    assert result.candidate_node.source_kind == "trainable"
    assert result.candidate_node.implementation_mechanism == "trainable_module"
    assert result.candidate_store_path.is_file()
    assert result.candidate_evidence_pack_path.is_file()
    assert result.experiment_tree_path.is_file()
    assert result.automated_review_path.is_file()

    record = result.evaluation_result.candidate_record
    assert record.family == "trainable_policy"
    assert record.representation == "centralized_mlp"
    assert record.training_evidence_tier == "ts1_ranking_training"
    assert record.training_ranking_eligible is True
    assert record.checkpoint_hash
    assert record.training_config_hash

    workflow = json.loads(result.workflow_record_path.read_text(encoding="utf-8"))
    assert workflow["stage"] == "trainable.ts1_ranking_training"
    assert workflow["gate_execution_mode"] == "single_gate"
    assert workflow["selected_checkpoint_hash"] == record.checkpoint_hash
    assert workflow["candidate_evidence_pack_path"] == str(result.candidate_evidence_pack_path)

    assert result.checkpoint_candidate_path is not None
    checkpoint_source = result.checkpoint_candidate_path.read_text(encoding="utf-8")
    assert "'implementation_mechanism': 'trained_checkpoint'" in checkpoint_source
    assert "checkpoint_candidate_artifacts/checkpoint_000001.pt" in checkpoint_source
    checkpoint_copy = (
        result.checkpoint_candidate_path.parent
        / "checkpoint_candidate_artifacts"
        / "checkpoint_000001.pt"
    )
    assert checkpoint_copy.is_file()

    evidence = json.loads(result.candidate_evidence_pack_path.read_text(encoding="utf-8"))
    assert evidence["sections"], "workflow must feed checkpoint evidence into planning memory"
