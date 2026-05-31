"""Discovery workflow orchestration regressions."""

from __future__ import annotations

from pathlib import Path

import yaml

from inventory_lab.config.experiment import load_experiment
from inventory_lab.discovery.evaluator import load_discovery_config
from inventory_lab.discovery.workflow import (
    CPU_DIAGNOSTIC_TRAINING_EXPERIMENT,
    CPU_DIAGNOSTIC_TRAINING_STAGE,
    DEFAULT_TRAINING_EXPERIMENT,
    DEFAULT_TRAINING_STAGE,
    _trainable_checkpoint_profile,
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
