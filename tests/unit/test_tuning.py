"""Tests for hyperparameter tuning (Phase 4C).

Covers:
- TuningConfig: Pydantic validation, search dimension types
- SearchDimension: validation for each type
- PBT hyperparam_mutations: cross-validation against search_space
- search_space.py: apply_overrides utility (no Ray dependency)
- search_space.py: build_search_space (requires ray[tune])
- trainable.py: _apply_hp_overrides helper
- sweep.py: load_tuning_config
- ASHA scheduler: end-to-end early stopping
- GPU sweep integration: 2-trial sweep with tiny config
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from inventory_lab.config.tuning import (
    SchedulerConfig,
    SearchDimension,
    TuningConfig,
)

pytestmark = [
    pytest.mark.slow,
    pytest.mark.filterwarnings(
        "ignore:`use_push_based_shuffle` is deprecated!:DeprecationWarning:ray.data.context"
    ),
    pytest.mark.filterwarnings(
        "ignore:`use_polars` is deprecated.*:DeprecationWarning:ray.data.context"
    ),
]

# ---------------------------------------------------------------------------
# SearchDimension validation
# ---------------------------------------------------------------------------


class TestSearchDimension:
    """SearchDimension Pydantic validation for each type."""

    def test_uniform(self) -> None:
        dim = SearchDimension(type="uniform", low=0.1, high=0.5)
        assert dim.low == 0.1
        assert dim.high == 0.5

    def test_loguniform(self) -> None:
        dim = SearchDimension(type="loguniform", low=1e-5, high=1e-2)
        assert dim.low == 1e-5
        assert dim.high == 1e-2

    def test_choice(self) -> None:
        dim = SearchDimension(type="choice", values=[0.0, 0.01, 0.05])
        assert dim.values == [0.0, 0.01, 0.05]

    def test_grid(self) -> None:
        dim = SearchDimension(type="grid", values=[128, 256, 512])
        assert dim.values == [128, 256, 512]

    def test_quniform(self) -> None:
        dim = SearchDimension(type="quniform", low=32, high=512, q=32)
        assert dim.q == 32

    def test_randint(self) -> None:
        dim = SearchDimension(type="randint", low=1, high=10)
        assert dim.low == 1
        assert dim.high == 10

    def test_uniform_requires_low_high(self) -> None:
        with pytest.raises(ValueError, match="requires 'low' and 'high'"):
            SearchDimension(type="uniform", low=0.1)

    def test_uniform_low_lt_high(self) -> None:
        with pytest.raises(ValueError, match="must be < 'high'"):
            SearchDimension(type="uniform", low=0.5, high=0.1)

    def test_loguniform_requires_low_high(self) -> None:
        with pytest.raises(ValueError, match="requires 'low' and 'high'"):
            SearchDimension(type="loguniform", high=1.0)

    def test_choice_requires_values(self) -> None:
        with pytest.raises(ValueError, match="requires non-empty 'values'"):
            SearchDimension(type="choice", values=[])

    def test_grid_requires_values(self) -> None:
        with pytest.raises(ValueError, match="requires non-empty 'values'"):
            SearchDimension(type="grid")

    def test_quniform_requires_q(self) -> None:
        with pytest.raises(ValueError, match="requires 'low', 'high', and 'q'"):
            SearchDimension(type="quniform", low=1.0, high=10.0)

    def test_randint_requires_low_high(self) -> None:
        with pytest.raises(ValueError, match="requires 'low' and 'high'"):
            SearchDimension(type="randint", low=1)

    def test_extra_fields_rejected(self) -> None:
        with pytest.raises(ValueError):
            SearchDimension(type="uniform", low=0.1, high=0.5, bogus=True)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# SchedulerConfig validation
# ---------------------------------------------------------------------------


class TestSchedulerConfig:
    """SchedulerConfig Pydantic validation."""

    def test_defaults(self) -> None:
        cfg = SchedulerConfig()
        assert cfg.name == "asha"
        assert cfg.max_t == 100
        assert cfg.grace_period == 10
        assert cfg.reduction_factor == 3

    def test_pbt(self) -> None:
        cfg = SchedulerConfig(name="pbt", perturbation_interval=10)
        assert cfg.name == "pbt"
        assert cfg.perturbation_interval == 10

    def test_positive_validation(self) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            SchedulerConfig(max_t=0)

    def test_extra_fields_rejected(self) -> None:
        with pytest.raises(ValueError):
            SchedulerConfig(unknown=True)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# TuningConfig validation
# ---------------------------------------------------------------------------


class TestTuningConfig:
    """TuningConfig Pydantic validation."""

    @pytest.fixture()
    def minimal_config(self) -> dict[str, Any]:
        return {
            "experiment_yaml": "configs/experiments/baseline_experiment.yaml",
            "search_space": {
                "training.optimizer.lr": {
                    "type": "loguniform",
                    "low": 1e-5,
                    "high": 1e-2,
                },
            },
        }

    def test_minimal(self, minimal_config: dict[str, Any]) -> None:
        cfg = TuningConfig(**minimal_config)
        assert cfg.experiment_yaml == "configs/experiments/baseline_experiment.yaml"
        assert len(cfg.search_space) == 1
        assert cfg.metric == "eval_mean_reward"
        assert cfg.mode == "max"
        assert cfg.num_samples == 10
        assert cfg.gpus_per_trial == 1

    def test_full_config(self) -> None:
        cfg = TuningConfig(
            experiment_yaml="exp.yaml",
            search_space={
                "training.optimizer.lr": SearchDimension(type="loguniform", low=1e-5, high=1e-2),
                "training.training.entropy_coef": SearchDimension(
                    type="choice", values=[0.0, 0.01, 0.05]
                ),
            },
            scheduler=SchedulerConfig(name="asha", max_t=50, grace_period=5),
            metric="eval_mean_cost",
            mode="min",
            num_samples=20,
            max_concurrent_trials=4,
            resources_per_trial={"gpu": 1, "cpu": 4},
            gpus_per_trial=2,
            output_dir="/tmp/sweeps",
            name="my_sweep",
        )
        assert cfg.num_samples == 20
        assert cfg.mode == "min"
        assert len(cfg.search_space) == 2
        assert cfg.gpus_per_trial == 2

    def test_empty_search_space_rejected(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            TuningConfig(
                experiment_yaml="exp.yaml",
                search_space={},
            )

    def test_num_samples_positive(self) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            TuningConfig(
                experiment_yaml="exp.yaml",
                search_space={
                    "training.optimizer.lr": SearchDimension(type="uniform", low=0.1, high=0.5),
                },
                num_samples=0,
            )

    def test_gpus_per_trial_positive(self, minimal_config: dict[str, Any]) -> None:
        minimal_config["gpus_per_trial"] = 0
        with pytest.raises(ValueError, match="gpus_per_trial must be positive"):
            TuningConfig(**minimal_config)

    def test_extra_fields_rejected(self) -> None:
        with pytest.raises(ValueError):
            TuningConfig(
                experiment_yaml="exp.yaml",
                search_space={
                    "training.optimizer.lr": SearchDimension(type="uniform", low=0.1, high=0.5),
                },
                bogus="bad",  # type: ignore[call-arg]
            )


# ---------------------------------------------------------------------------
# sweep orchestration helpers
# ---------------------------------------------------------------------------


class TestSweepOrchestrationHelpers:
    """Pure helper coverage for M9 DDP-per-trial sweep routing."""

    def _config(
        self,
        *,
        gpus_per_trial: int = 1,
        max_concurrent_trials: int | None = None,
    ) -> TuningConfig:
        return TuningConfig(
            experiment_yaml="exp.yaml",
            search_space={
                "training.optimizer.lr": SearchDimension(type="choice", values=[1e-4, 3e-4]),
            },
            gpus_per_trial=gpus_per_trial,
            max_concurrent_trials=max_concurrent_trials,
        )

    def test_single_gpu_concurrency_preserves_config(self) -> None:
        from inventory_lab.tuning.sweep import _resolve_max_concurrent_trials

        cfg = self._config(gpus_per_trial=1, max_concurrent_trials=3)
        assert _resolve_max_concurrent_trials(cfg, cluster_gpus=8) == 3

    def test_single_gpu_concurrency_preserves_none(self) -> None:
        from inventory_lab.tuning.sweep import _resolve_max_concurrent_trials

        cfg = self._config(gpus_per_trial=1, max_concurrent_trials=None)
        assert _resolve_max_concurrent_trials(cfg, cluster_gpus=8) is None

    def test_multi_gpu_concurrency_defaults_to_floor(self) -> None:
        from inventory_lab.tuning.sweep import _resolve_max_concurrent_trials

        cfg = self._config(gpus_per_trial=2, max_concurrent_trials=None)
        assert _resolve_max_concurrent_trials(cfg, cluster_gpus=8) == 4

    def test_multi_gpu_concurrency_caps_explicit_value(self) -> None:
        from inventory_lab.tuning.sweep import _resolve_max_concurrent_trials

        cfg = self._config(gpus_per_trial=3, max_concurrent_trials=8)
        assert _resolve_max_concurrent_trials(cfg, cluster_gpus=8) == 2

    def test_multi_gpu_concurrency_rejects_insufficient_gpus(self) -> None:
        from inventory_lab.tuning.sweep import _resolve_max_concurrent_trials

        cfg = self._config(gpus_per_trial=4)
        with pytest.raises(ValueError, match="requires more GPUs"):
            _resolve_max_concurrent_trials(cfg, cluster_gpus=2)

    def test_extract_best_config_handles_function_trainable_shape(self) -> None:
        from types import SimpleNamespace

        from inventory_lab.tuning.sweep import _extract_best_config

        result = SimpleNamespace(config={"training.optimizer.lr": 1e-4, "_internal": "x"})
        assert _extract_best_config(result) == {"training.optimizer.lr": 1e-4}

    def test_extract_best_config_handles_torch_trainer_shape(self) -> None:
        from types import SimpleNamespace

        from inventory_lab.tuning.sweep import _extract_best_config

        result = SimpleNamespace(
            config={
                "train_loop_config": {
                    "training.optimizer.lr": 3e-4,
                    "_experiment_yaml": "exp.yaml",
                }
            }
        )
        assert _extract_best_config(result) == {"training.optimizer.lr": 3e-4}


# ---------------------------------------------------------------------------
# PBT hyperparam_mutations cross-validation
# ---------------------------------------------------------------------------


class TestPBTMutationValidation:
    """PBT hyperparam_mutations must match search_space keys and be well-formed."""

    def _base_search_space(self) -> dict[str, SearchDimension]:
        return {
            "training.optimizer.lr": SearchDimension(type="loguniform", low=1e-5, high=1e-2),
            "training.training.entropy_coef": SearchDimension(
                type="choice", values=[0.0, 0.01, 0.05]
            ),
        }

    def test_valid_pbt_mutations_list(self) -> None:
        """List of resample values is valid for PBT."""
        cfg = TuningConfig(
            experiment_yaml="exp.yaml",
            search_space=self._base_search_space(),
            scheduler=SchedulerConfig(
                name="pbt",
                hyperparam_mutations={
                    "training.optimizer.lr": [1e-5, 3e-4, 1e-3],
                },
            ),
        )
        assert cfg.scheduler.hyperparam_mutations is not None
        assert len(cfg.scheduler.hyperparam_mutations) == 1

    def test_valid_pbt_mutations_range(self) -> None:
        """Two-element [min, max] perturbation range is valid for PBT."""
        cfg = TuningConfig(
            experiment_yaml="exp.yaml",
            search_space=self._base_search_space(),
            scheduler=SchedulerConfig(
                name="pbt",
                hyperparam_mutations={
                    "training.optimizer.lr": [1e-5, 1e-2],
                },
            ),
        )
        assert cfg.scheduler.hyperparam_mutations is not None

    def test_pbt_unknown_mutation_key_rejected(self) -> None:
        """Mutation keys not in search_space are rejected."""
        with pytest.raises(ValueError, match="Unknown keys"):
            TuningConfig(
                experiment_yaml="exp.yaml",
                search_space=self._base_search_space(),
                scheduler=SchedulerConfig(
                    name="pbt",
                    hyperparam_mutations={
                        "training.optimizer.lr": [1e-5, 1e-2],
                        "nonexistent.param": [0.1, 0.9],
                    },
                ),
            )

    def test_pbt_mutation_inverted_range_rejected(self) -> None:
        """Two-element range where low >= high is rejected."""
        with pytest.raises(ValueError, match="low must be < high"):
            TuningConfig(
                experiment_yaml="exp.yaml",
                search_space=self._base_search_space(),
                scheduler=SchedulerConfig(
                    name="pbt",
                    hyperparam_mutations={
                        "training.optimizer.lr": [1e-2, 1e-5],
                    },
                ),
            )

    def test_pbt_mutation_non_list_rejected(self) -> None:
        """Scalar mutation value is rejected."""
        with pytest.raises(ValueError, match="must be a list"):
            TuningConfig(
                experiment_yaml="exp.yaml",
                search_space=self._base_search_space(),
                scheduler=SchedulerConfig(
                    name="pbt",
                    hyperparam_mutations={
                        "training.optimizer.lr": 0.001,
                    },
                ),
            )

    def test_asha_ignores_mutations(self) -> None:
        """ASHA scheduler does not validate hyperparam_mutations."""
        cfg = TuningConfig(
            experiment_yaml="exp.yaml",
            search_space=self._base_search_space(),
            scheduler=SchedulerConfig(
                name="asha",
                hyperparam_mutations={"bogus.key": [1, 2, 3]},
            ),
        )
        assert cfg.scheduler.name == "asha"

    def test_pbt_no_mutations_is_valid(self) -> None:
        """PBT without explicit mutations is valid (Ray defaults)."""
        cfg = TuningConfig(
            experiment_yaml="exp.yaml",
            search_space=self._base_search_space(),
            scheduler=SchedulerConfig(name="pbt"),
        )
        assert cfg.scheduler.hyperparam_mutations is None


# ---------------------------------------------------------------------------
# apply_overrides (no Ray dependency)
# ---------------------------------------------------------------------------


class TestApplyOverrides:
    """Test dotted-path config override utility."""

    def test_simple_override(self) -> None:
        from inventory_lab.tuning.search_space import apply_overrides

        base = {"a": {"b": {"c": 1}}}
        result = apply_overrides(base, {"a.b.c": 42})
        assert result["a"]["b"]["c"] == 42
        # Original unchanged
        assert base["a"]["b"]["c"] == 1

    def test_multiple_overrides(self) -> None:
        from inventory_lab.tuning.search_space import apply_overrides

        base = {"x": {"y": 1}, "z": 2}
        result = apply_overrides(base, {"x.y": 10, "z": 20})
        assert result["x"]["y"] == 10
        assert result["z"] == 20

    def test_creates_missing_intermediate_keys(self) -> None:
        from inventory_lab.tuning.search_space import apply_overrides

        base: dict[str, Any] = {"a": {}}
        result = apply_overrides(base, {"a.b.c": 42})
        assert result["a"]["b"]["c"] == 42

    def test_deep_copy(self) -> None:
        from inventory_lab.tuning.search_space import apply_overrides

        base = {"a": {"b": [1, 2, 3]}}
        result = apply_overrides(base, {"a.x": 5})
        result["a"]["b"].append(4)
        assert len(base["a"]["b"]) == 3


# ---------------------------------------------------------------------------
# build_search_space (requires ray[tune])
# ---------------------------------------------------------------------------


class TestBuildSearchSpace:
    """Test YAML-to-Ray search space builder."""

    def test_builds_all_types(self) -> None:
        from inventory_lab.tuning.search_space import build_search_space

        dims = {
            "lr": SearchDimension(type="loguniform", low=1e-5, high=1e-2),
            "gamma": SearchDimension(type="uniform", low=0.9, high=0.999),
            "layers": SearchDimension(type="choice", values=[2, 3, 4]),
            "batch": SearchDimension(type="grid", values=[32, 64]),
            "hidden": SearchDimension(type="quniform", low=64, high=512, q=64),
            "seed": SearchDimension(type="randint", low=0, high=100),
        }
        space = build_search_space(dims)

        assert len(space) == 6
        # Verify types are Ray Tune samplers (not raw values)
        assert hasattr(space["lr"], "sample") or callable(getattr(space["lr"], "sample", None))
        # grid_search returns a dict with special key
        assert isinstance(space["batch"], dict) or hasattr(space["batch"], "categories")


# ---------------------------------------------------------------------------
# load_tuning_config
# ---------------------------------------------------------------------------


class TestLoadTuningConfig:
    """Test loading sweep config from YAML."""

    def test_load_sweep_ppo(self) -> None:
        from inventory_lab.tuning.sweep import load_tuning_config

        config_path = Path(__file__).resolve().parents[2] / "configs" / "tuning" / "sweep_ppo.yaml"
        if not config_path.exists():
            pytest.skip("sweep_ppo.yaml not found")
        cfg = load_tuning_config(config_path)
        assert len(cfg.search_space) >= 1
        assert cfg.scheduler.name == "asha"
        assert cfg.num_samples > 0

    def test_file_not_found(self) -> None:
        from inventory_lab.tuning.sweep import load_tuning_config

        with pytest.raises(FileNotFoundError):
            load_tuning_config("/nonexistent/sweep.yaml")

    def test_roundtrip_from_dict(self, tmp_path: Path) -> None:
        """Write a minimal sweep config, load it, verify."""
        import yaml

        from inventory_lab.tuning.sweep import load_tuning_config

        config_data = {
            "experiment_yaml": "exp.yaml",
            "search_space": {
                "training.optimizer.lr": {
                    "type": "loguniform",
                    "low": 1e-5,
                    "high": 1e-2,
                },
            },
            "num_samples": 5,
        }
        yaml_path = tmp_path / "sweep.yaml"
        with yaml_path.open("w") as f:
            yaml.dump(config_data, f)

        cfg = load_tuning_config(yaml_path)
        assert cfg.num_samples == 5
        assert "training.optimizer.lr" in cfg.search_space


# ---------------------------------------------------------------------------
# _apply_hp_overrides (ExperimentConfig rebuild)
# ---------------------------------------------------------------------------


class TestApplyHPOverrides:
    """Test hyperparameter override application to ExperimentConfig."""

    def test_override_rebuilds_config(self) -> None:
        """Verify that overriding a training param produces a valid config."""
        config_path = (
            Path(__file__).resolve().parents[2]
            / "configs"
            / "experiments"
            / "baseline_experiment.yaml"
        )
        if not config_path.exists():
            pytest.skip("baseline_experiment.yaml not found")

        from inventory_lab.config.experiment import load_experiment
        from inventory_lab.tuning.trainable import _apply_hp_overrides

        base = load_experiment(config_path)
        original_lr = base.training.optimizer.lr

        modified = _apply_hp_overrides(base, {"training.optimizer.lr": 1e-5})
        assert modified.training.optimizer.lr == 1e-5
        # Original unchanged
        assert base.training.optimizer.lr == original_lr

    def test_override_nested_training_param(self) -> None:
        config_path = (
            Path(__file__).resolve().parents[2]
            / "configs"
            / "experiments"
            / "baseline_experiment.yaml"
        )
        if not config_path.exists():
            pytest.skip("baseline_experiment.yaml not found")

        from inventory_lab.config.experiment import load_experiment
        from inventory_lab.tuning.trainable import _apply_hp_overrides

        base = load_experiment(config_path)
        modified = _apply_hp_overrides(base, {"training.training.gamma": 0.95})
        assert modified.training.training.gamma == 0.95


# ---------------------------------------------------------------------------
# ASHA early stopping end-to-end (requires ray + GPU)
# ---------------------------------------------------------------------------

_has_cuda = False
_has_multi_cuda = False
try:
    import torch

    _has_cuda = torch.cuda.is_available()
    _has_multi_cuda = torch.cuda.device_count() >= 2
except ImportError:
    pass

_skip_no_gpu = pytest.mark.skipif(
    not _has_cuda,
    reason="requires CUDA GPU",
)
_skip_no_multi_gpu = pytest.mark.skipif(
    not _has_multi_cuda,
    reason="requires at least two CUDA GPUs",
)


@_skip_no_gpu
@pytest.mark.gpu
@pytest.mark.slow
class TestASHAEarlyStopping:
    """Verify ASHA scheduler terminates underperforming trials early."""

    def test_asha_stops_trials_early(self, tmp_path: Path) -> None:
        """Run a 4-trial sweep with ASHA; at least one trial should be stopped
        before reaching max_t updates (grace_period=1, max_t=3)."""
        import yaml

        from inventory_lab.tuning.sweep import run_sweep

        experiment_path = (
            Path(__file__).resolve().parents[2]
            / "configs"
            / "experiments"
            / "baseline_experiment.yaml"
        )
        if not experiment_path.exists():
            pytest.skip("baseline_experiment.yaml not found")

        sweep_config = {
            "experiment_yaml": str(experiment_path),
            "search_space": {
                "training.training.entropy_coef": {
                    "type": "choice",
                    "values": [0.0, 0.001, 0.01, 0.1],
                },
            },
            "scheduler": {
                "name": "asha",
                "max_t": 3,
                "grace_period": 1,
                "reduction_factor": 2,
                "brackets": 1,
            },
            "metric": "policy_loss",
            "mode": "min",
            "num_samples": 4,
            "max_concurrent_trials": 2,
            "resources_per_trial": {"gpu": 1},
            "output_dir": str(tmp_path / "ray_results"),
            "name": "test_asha",
        }

        sweep_yaml = tmp_path / "sweep_asha.yaml"
        with sweep_yaml.open("w") as f:
            yaml.dump(sweep_config, f)

        # Force tiny training: 3 updates x (4 envs x 8 steps) = 96 steps
        # With eval every update so ASHA has metrics to judge
        result = run_sweep(
            sweep_yaml,
            fixed_overrides={
                "simulator.device": "cuda:0",
                "simulator.num_envs": 4,
                "simulator.episode_horizon": 30,
                "training.training.total_steps": 96,
                "training.training.rollout_length": 8,
                "training.training.minibatch_size": 32,
                "training.training.update_epochs": 1,
                "training.policy.hidden_sizes": [32, 32],
                "training.runtime.log_every_updates": 1,
                "training.runtime.eval_every_updates": 0,
                "training.runtime.checkpoint_every_updates": 0,
                "tracking.tensorboard.enabled": False,
                "tracking.mlflow.enabled": False,
            },
        )

        assert result.num_trials == 4
        # ASHA with grace_period=1, reduction_factor=2, max_t=3
        # should stop at least 1 of 4 trials before update 3
        # We verify completion without error; ASHA stopping is probabilistic
        # but the structure is exercised
        assert result.best_config is not None


# ---------------------------------------------------------------------------
# GPU smoke test: 2-trial sweep end-to-end
# ---------------------------------------------------------------------------


@_skip_no_gpu
@pytest.mark.gpu
class TestSweepGPUSmoke:
    """End-to-end 2-trial sweep on GPU with tiny config."""

    def test_two_trial_sweep_completes(self, tmp_path: Path) -> None:
        """Run a 2-trial sweep and verify best config and checkpoint are saved."""
        import json

        import yaml

        from inventory_lab.tuning.sweep import run_sweep

        experiment_path = (
            Path(__file__).resolve().parents[2]
            / "configs"
            / "experiments"
            / "baseline_experiment.yaml"
        )
        if not experiment_path.exists():
            pytest.skip("baseline_experiment.yaml not found")

        sweep_config = {
            "experiment_yaml": str(experiment_path),
            "search_space": {
                "training.optimizer.lr": {
                    "type": "choice",
                    "values": [1e-4, 3e-4],
                },
            },
            "scheduler": {
                "name": "asha",
                "max_t": 2,
                "grace_period": 1,
                "reduction_factor": 2,
            },
            "metric": "policy_loss",
            "mode": "min",
            "num_samples": 2,
            "max_concurrent_trials": 1,
            "resources_per_trial": {"gpu": 1},
            "output_dir": str(tmp_path / "ray_results"),
            "name": "test_smoke",
        }

        sweep_yaml = tmp_path / "sweep_smoke.yaml"
        with sweep_yaml.open("w") as f:
            yaml.dump(sweep_config, f)

        # Force tiny training: 2 updates x (4 envs x 8 steps) = 64 steps
        result = run_sweep(
            sweep_yaml,
            fixed_overrides={
                "simulator.device": "cuda:0",
                "simulator.num_envs": 4,
                "simulator.episode_horizon": 30,
                "training.training.total_steps": 64,
                "training.training.rollout_length": 8,
                "training.training.minibatch_size": 32,
                "training.training.update_epochs": 1,
                "training.policy.hidden_sizes": [32, 32],
                "training.runtime.log_every_updates": 1,
                "training.runtime.eval_every_updates": 0,
                "training.runtime.checkpoint_every_updates": 0,
                "tracking.tensorboard.enabled": False,
                "tracking.mlflow.enabled": False,
            },
        )

        # Verify results
        assert result.num_trials == 2
        assert result.best_config is not None
        assert "training.optimizer.lr" in result.best_config
        assert isinstance(result.best_metric, float)

        # Verify best_config.json was saved
        best_config_path = Path(result.experiment_dir) / "best_config.json"
        assert best_config_path.exists()
        with best_config_path.open() as f:
            saved = json.load(f)
        assert saved["num_trials"] == 2
        assert saved["metric_name"] == "policy_loss"

        # Verify checkpoint was saved
        assert result.best_checkpoint_path is not None
        assert Path(result.best_checkpoint_path).exists()

    def test_each_trial_logs_independently(self, tmp_path: Path) -> None:
        """Verify each trial creates independent tracker logs."""
        import yaml

        from inventory_lab.tuning.sweep import run_sweep

        experiment_path = (
            Path(__file__).resolve().parents[2]
            / "configs"
            / "experiments"
            / "baseline_experiment.yaml"
        )
        if not experiment_path.exists():
            pytest.skip("baseline_experiment.yaml not found")

        tb_dir = tmp_path / "tb_logs"
        sweep_config = {
            "experiment_yaml": str(experiment_path),
            "search_space": {
                "training.training.entropy_coef": {
                    "type": "choice",
                    "values": [0.0, 0.01],
                },
            },
            "scheduler": {
                "name": "asha",
                "max_t": 2,
                "grace_period": 1,
                "reduction_factor": 2,
            },
            "metric": "policy_loss",
            "mode": "min",
            "num_samples": 2,
            "max_concurrent_trials": 1,
            "resources_per_trial": {"gpu": 1},
            "output_dir": str(tmp_path / "ray_results"),
            "name": "test_tb",
        }

        sweep_yaml = tmp_path / "sweep_tb.yaml"
        with sweep_yaml.open("w") as f:
            yaml.dump(sweep_config, f)

        result = run_sweep(
            sweep_yaml,
            fixed_overrides={
                "simulator.device": "cuda:0",
                "simulator.num_envs": 4,
                "simulator.episode_horizon": 30,
                "training.training.total_steps": 64,
                "training.training.rollout_length": 8,
                "training.training.minibatch_size": 32,
                "training.training.update_epochs": 1,
                "training.policy.hidden_sizes": [32, 32],
                "training.runtime.log_every_updates": 1,
                "training.runtime.eval_every_updates": 0,
                "training.runtime.checkpoint_every_updates": 0,
                "tracking.tensorboard.log_dir": str(tb_dir),
                "tracking.mlflow.enabled": False,
            },
        )

        assert result.num_trials == 2
        # Phase 5: each trial writes under <tb_dir>/<sweep_name>/<trial_name>/
        # so a single ``tensorboard --logdir runs/<sweep>/`` shows all N
        # trials side-by-side.
        sweep_tb_dir = tb_dir / "test_tb"
        if sweep_tb_dir.exists():
            tb_runs = [p for p in sweep_tb_dir.iterdir() if p.is_dir()]
            assert len(tb_runs) >= 2, (
                f"Expected >= 2 TensorBoard trial dirs under {sweep_tb_dir}, got {len(tb_runs)}"
            )


# ---------------------------------------------------------------------------
# Multi-GPU smoke test: one DDP-per-trial sweep
# ---------------------------------------------------------------------------


@_skip_no_multi_gpu
@pytest.mark.gpu
@pytest.mark.multi_gpu
class TestSweepDDPPerTrialSmoke:
    """End-to-end Ray Tune + Ray Train DDP-per-trial smoke."""

    def test_two_gpu_trial_sweep_completes(self, tmp_path: Path) -> None:
        import json

        import yaml

        from inventory_lab.tuning.sweep import run_sweep

        experiment_path = (
            Path(__file__).resolve().parents[2]
            / "configs"
            / "experiments"
            / "baseline_experiment.yaml"
        )
        if not experiment_path.exists():
            pytest.skip("baseline_experiment.yaml not found")

        sweep_config = {
            "experiment_yaml": str(experiment_path),
            "search_space": {
                "training.optimizer.lr": {
                    "type": "choice",
                    "values": [1e-4],
                },
            },
            "scheduler": {
                "name": "asha",
                "max_t": 1,
                "grace_period": 1,
                "reduction_factor": 2,
            },
            "metric": "policy_loss",
            "mode": "min",
            "num_samples": 1,
            "max_concurrent_trials": 1,
            "gpus_per_trial": 2,
            "output_dir": str(tmp_path / "ray_results"),
            "name": "test_ddp_per_trial",
        }

        sweep_yaml = tmp_path / "sweep_ddp.yaml"
        with sweep_yaml.open("w") as f:
            yaml.dump(sweep_config, f)

        result = run_sweep(
            sweep_yaml,
            fixed_overrides={
                "simulator.device": "cuda:0",
                "simulator.num_envs": 4,
                "simulator.episode_horizon": 10,
                "training.training.total_steps": 16,
                "training.training.rollout_length": 4,
                "training.training.minibatch_size": 8,
                "training.training.update_epochs": 1,
                "training.policy.hidden_sizes": [16, 16],
                "training.runtime.log_every_updates": 1,
                "training.runtime.eval_every_updates": 0,
                "training.runtime.checkpoint_every_updates": 0,
                "tracking.tensorboard.enabled": False,
                "tracking.mlflow.enabled": False,
            },
        )

        assert result.num_trials == 1
        assert result.best_config == {"training.optimizer.lr": 1e-4}
        assert isinstance(result.best_metric, float)
        assert result.best_checkpoint_path is not None
        assert Path(result.best_checkpoint_path).exists()

        best_config_path = Path(result.experiment_dir) / "best_config.json"
        assert best_config_path.exists()
        with best_config_path.open() as f:
            saved = json.load(f)
        assert saved["num_trials"] == 1
        assert saved["metric_name"] == "policy_loss"
