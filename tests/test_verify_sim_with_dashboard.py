"""Tests for the verify_sim_with_dashboard orchestration script."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import verify_sim_with_dashboard as verify_script

from inventory_lab.config.evaluation import EvaluationConfig
from inventory_lab.config.simulator import SimulatorConfig


@dataclass
class _SimpleExperimentConfig:
    """Minimal stand-in for ExperimentConfig used in script tests."""

    simulator: SimulatorConfig
    evaluation: EvaluationConfig

    def model_copy(self, update: dict[str, Any]) -> _SimpleExperimentConfig:
        return _SimpleExperimentConfig(
            simulator=update.get("simulator", self.simulator),
            evaluation=update.get("evaluation", self.evaluation),
        )


def _dummy_config() -> _SimpleExperimentConfig:
    sim = SimulatorConfig(
        name="sim",
        device="cpu",
        dtype="float32",
        num_envs=512,
        episode_horizon=365,
        reset_mode="masked_batched_reset",
        on_device_metrics=True,
        profile_step_timing=False,
        strict_determinism=False,
    )
    eval_cfg = EvaluationConfig(
        name="eval",
        num_episodes=1000,
        seed_mode="explicit_list",
        seeds=[0, 1, 2, 3, 4],
        metrics=["total_cost", "fill_rate"],
    )
    return _SimpleExperimentConfig(simulator=sim, evaluation=eval_cfg)


def test_run_orchestrates_and_launches_dashboard(monkeypatch, tmp_path: Path) -> None:
    call_log: list[tuple[Any, ...]] = []
    run_dir = tmp_path / "runs" / "exp" / "20260329_010101"

    class _FakeApp:
        def run(self, *, debug: bool, port: int) -> None:
            call_log.append(("app.run", debug, port))

    def _fake_repo_root() -> Path:
        return tmp_path

    def _fake_load_experiment(path: Path, base_dir: Path) -> _SimpleExperimentConfig:
        call_log.append(("load_experiment", path, base_dir))
        return _dummy_config()

    def _fake_run_mc(config: Any, store_trajectories: bool) -> object:
        call_log.append(("run_monte_carlo_evaluation", store_trajectories))
        return object()

    def _fake_save_results(result: Any, output_dir: Path) -> Path:
        call_log.append(("save_results", output_dir))
        return run_dir

    def _fake_load_artifacts(path: Path) -> object:
        call_log.append(("load_artifacts", path))
        return object()

    def _fake_create_app(path: Path) -> _FakeApp:
        call_log.append(("create_app", path))
        return _FakeApp()

    monkeypatch.setattr(verify_script, "_repo_root", _fake_repo_root)
    monkeypatch.setattr(verify_script, "load_experiment", _fake_load_experiment)
    monkeypatch.setattr(verify_script, "run_monte_carlo_evaluation", _fake_run_mc)
    monkeypatch.setattr(verify_script, "save_results", _fake_save_results)
    monkeypatch.setattr(verify_script, "load_artifacts", _fake_load_artifacts)
    monkeypatch.setattr(verify_script, "create_app", _fake_create_app)

    out = verify_script.run(["--output-dir", "artifacts", "--port", "8123"])
    assert out == run_dir

    assert [entry[0] for entry in call_log] == [
        "load_experiment",
        "run_monte_carlo_evaluation",
        "save_results",
        "load_artifacts",
        "create_app",
        "app.run",
    ]
    assert call_log[1] == ("run_monte_carlo_evaluation", True)
    assert call_log[5] == ("app.run", False, 8123)


def test_no_launch_skips_dashboard_start(monkeypatch, tmp_path: Path) -> None:
    create_app_called = False
    run_dir = tmp_path / "run"

    def _fake_repo_root() -> Path:
        return tmp_path

    def _fake_load_experiment(path: Path, base_dir: Path) -> _SimpleExperimentConfig:
        return _dummy_config()

    def _fake_run_mc(config: Any, store_trajectories: bool) -> object:
        return object()

    def _fake_save_results(result: Any, output_dir: Path) -> Path:
        return run_dir

    def _fake_load_artifacts(path: Path) -> object:
        return object()

    def _fake_create_app(path: Path) -> object:
        nonlocal create_app_called
        create_app_called = True
        return object()

    monkeypatch.setattr(verify_script, "_repo_root", _fake_repo_root)
    monkeypatch.setattr(verify_script, "load_experiment", _fake_load_experiment)
    monkeypatch.setattr(verify_script, "run_monte_carlo_evaluation", _fake_run_mc)
    monkeypatch.setattr(verify_script, "save_results", _fake_save_results)
    monkeypatch.setattr(verify_script, "load_artifacts", _fake_load_artifacts)
    monkeypatch.setattr(verify_script, "create_app", _fake_create_app)

    out = verify_script.run(["--output-dir", "artifacts", "--no-launch"])
    assert out == run_dir
    assert not create_app_called


def test_quick_mode_applies_in_memory_overrides(monkeypatch, tmp_path: Path) -> None:
    captured_config: _SimpleExperimentConfig | None = None

    def _fake_repo_root() -> Path:
        return tmp_path

    def _fake_load_experiment(path: Path, base_dir: Path) -> _SimpleExperimentConfig:
        return _dummy_config()

    def _fake_run_mc(config: _SimpleExperimentConfig, store_trajectories: bool) -> object:
        nonlocal captured_config
        captured_config = config
        return object()

    def _fake_save_results(result: Any, output_dir: Path) -> Path:
        return tmp_path / "run"

    def _fake_load_artifacts(path: Path) -> object:
        return object()

    monkeypatch.setattr(verify_script, "_repo_root", _fake_repo_root)
    monkeypatch.setattr(verify_script, "load_experiment", _fake_load_experiment)
    monkeypatch.setattr(verify_script, "run_monte_carlo_evaluation", _fake_run_mc)
    monkeypatch.setattr(verify_script, "save_results", _fake_save_results)
    monkeypatch.setattr(verify_script, "load_artifacts", _fake_load_artifacts)

    verify_script.run(
        [
            "--output-dir",
            "artifacts",
            "--quick",
            "--quick-num-episodes",
            "9",
            "--quick-num-envs",
            "7",
            "--quick-episode-horizon",
            "11",
            "--no-launch",
        ]
    )

    assert captured_config is not None
    assert captured_config.simulator.num_envs == 7
    assert captured_config.simulator.episode_horizon == 11
    assert captured_config.evaluation.num_episodes == 9
    assert len(captured_config.evaluation.seeds) == 3


def test_trajectory_flag_passed_to_monte_carlo(monkeypatch, tmp_path: Path) -> None:
    captured_store_trajectories: bool | None = None

    def _fake_repo_root() -> Path:
        return tmp_path

    def _fake_load_experiment(path: Path, base_dir: Path) -> _SimpleExperimentConfig:
        return _dummy_config()

    def _fake_run_mc(config: Any, store_trajectories: bool) -> object:
        nonlocal captured_store_trajectories
        captured_store_trajectories = store_trajectories
        return object()

    def _fake_save_results(result: Any, output_dir: Path) -> Path:
        return tmp_path / "run"

    def _fake_load_artifacts(path: Path) -> object:
        return object()

    monkeypatch.setattr(verify_script, "_repo_root", _fake_repo_root)
    monkeypatch.setattr(verify_script, "load_experiment", _fake_load_experiment)
    monkeypatch.setattr(verify_script, "run_monte_carlo_evaluation", _fake_run_mc)
    monkeypatch.setattr(verify_script, "save_results", _fake_save_results)
    monkeypatch.setattr(verify_script, "load_artifacts", _fake_load_artifacts)

    verify_script.run(
        [
            "--output-dir",
            "artifacts",
            "--no-store-trajectories",
            "--no-launch",
        ]
    )

    assert captured_store_trajectories is False
