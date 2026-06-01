"""Discovery workflow orchestration regressions."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from inventory_lab.config.experiment import load_experiment
from inventory_lab.discovery.evaluator import load_discovery_config
from inventory_lab.discovery.workflow import (
    CPU_DIAGNOSTIC_TRAINING_EXPERIMENT,
    CPU_DIAGNOSTIC_TRAINING_STAGE,
    DEFAULT_TRAINING_EXPERIMENT,
    DEFAULT_TRAINING_STAGE,
    _load_workflow_target_count_summary,
    _trainable_checkpoint_profile,
    workflow_result_success_blocker,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _compute_config(tmp_path: Path, *, device: str) -> Path:
    path = tmp_path / f"compute_{device.replace(':', '_')}.yaml"
    path.write_text(
        yaml.safe_dump({"name": f"test_{device}", "device": device}, sort_keys=False),
        encoding="utf-8",
    )
    return path


def test_workflow_default_trainable_profile_follows_compute_device(tmp_path: Path) -> None:
    cpu_profile = _trainable_checkpoint_profile(
        REPO_ROOT,
        explicit_training_experiment=None,
        compute_config_path=_compute_config(tmp_path, device="cpu"),
    )
    assert cpu_profile.training_experiment == REPO_ROOT / CPU_DIAGNOSTIC_TRAINING_EXPERIMENT
    assert cpu_profile.stage == CPU_DIAGNOSTIC_TRAINING_STAGE
    assert cpu_profile.reason == "compute_device_cpu"

    cuda_profile = _trainable_checkpoint_profile(
        REPO_ROOT,
        explicit_training_experiment=None,
        compute_config_path=_compute_config(tmp_path, device="cuda"),
    )
    assert cuda_profile.training_experiment == REPO_ROOT / DEFAULT_TRAINING_EXPERIMENT
    assert cuda_profile.stage == DEFAULT_TRAINING_STAGE
    assert cuda_profile.reason == "compute_device_cuda"


def test_cpu_diagnostic_trainable_profile_is_stage_bounded() -> None:
    discovery = load_discovery_config(REPO_ROOT / "configs/discovery/baseline.yaml")
    stage = discovery.trainable.stages[CPU_DIAGNOSTIC_TRAINING_STAGE]
    experiment = load_experiment(REPO_ROOT / CPU_DIAGNOSTIC_TRAINING_EXPERIMENT)

    steps_per_rollout = experiment.simulator.num_envs * experiment.training.training.rollout_length
    assert stage.gate_name == "ts1_search_ranking"
    assert stage.checkpoint_selection_metric == "latest_env_steps"
    assert stage.min_total_steps == steps_per_rollout
    assert experiment.training.training.total_steps == steps_per_rollout
    assert experiment.training.policy.hidden_sizes == [256, 256]
    assert experiment.simulator.episode_horizon == 90


def test_workflow_target_count_summary_reads_persisted_nn_progress(tmp_path: Path) -> None:
    run_dir = tmp_path / "workflow_run"
    run_dir.mkdir()
    (run_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "nn_study_progress": {
                    "schema_version": 1,
                    "target_nn_candidates": 10,
                    "completed_count": 9,
                    "attempted_count": 9,
                    "failed_attempt_count": 0,
                    "remaining_count": 1,
                    "target_satisfied": False,
                    "completed_node_ids": [f"candidate_{index}" for index in range(9)],
                    "attempted_failed_node_ids": [],
                    "non_counting_node_ids": ["builtin_no_order"],
                    "candidates": [],
                },
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    summary = _load_workflow_target_count_summary(run_dir)

    assert summary.artifact_backed is True
    assert summary.source_path == run_dir / "run_summary.json"
    assert summary.target_nn_candidates == 10
    assert summary.completed_nn_candidates == 9
    assert summary.remaining_nn_candidates == 1
    assert summary.non_counting_candidates == 1
    assert summary.target_nn_candidates_satisfied is False
    assert (
        workflow_result_success_blocker(
            SimpleNamespace(
                classification="completed_no_winner",
                target_count_summary=summary,
            )
        )
        == "workflow NN target count is unsatisfied (9/10 completed TS1 neural candidates)"
    )


def test_workflow_success_contract_requires_artifact_backed_target_summary(
    tmp_path: Path,
) -> None:
    summary = _load_workflow_target_count_summary(tmp_path / "missing_run")

    assert summary.artifact_backed is False
    assert "run_summary.json missing" in str(summary.error)
    assert workflow_result_success_blocker(
        SimpleNamespace(
            classification="completed_no_winner",
            target_count_summary=summary,
        )
    ) == "workflow NN target count evidence is not artifact-backed: run_summary.json missing"
