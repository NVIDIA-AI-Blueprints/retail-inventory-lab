"""Tests for the verify_sim_with_dashboard orchestration script."""

from __future__ import annotations

import sys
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

    class _FakeProc:
        pid = 424242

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

    def _fake_popen(cmd: list[str], cwd: str | None = None) -> _FakeProc:
        call_log.append(("subprocess.Popen", cmd, cwd))
        return _FakeProc()

    def _fake_subprocess_run(*args: Any, **kwargs: Any) -> object:
        @dataclass
        class _FakeResult:
            returncode: int = 1
            stdout: str = ""
        return _FakeResult()

    monkeypatch.setattr(verify_script, "_repo_root", _fake_repo_root)
    monkeypatch.setattr(verify_script, "load_experiment", _fake_load_experiment)
    monkeypatch.setattr(verify_script, "run_monte_carlo_evaluation", _fake_run_mc)
    monkeypatch.setattr(verify_script, "save_results", _fake_save_results)
    monkeypatch.setattr(verify_script, "load_artifacts", _fake_load_artifacts)
    monkeypatch.setattr(verify_script.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(verify_script.subprocess, "run", _fake_subprocess_run)

    out = verify_script.run(["--output-dir", "artifacts", "--port", "8123"])
    assert out == run_dir

    assert [entry[0] for entry in call_log] == [
        "load_experiment",
        "run_monte_carlo_evaluation",
        "save_results",
        "load_artifacts",
        "subprocess.Popen",
    ]
    assert call_log[1] == ("run_monte_carlo_evaluation", True)
    popen_cmd = call_log[4][1]
    popen_cwd = call_log[4][2]
    assert popen_cmd == [
        sys.executable,
        "-m",
        "inventory_lab.dashboard.app",
        str(run_dir),
        "--port",
        "8123",
    ]
    assert popen_cwd == str(tmp_path)


def test_no_launch_skips_dashboard_start(monkeypatch, tmp_path: Path) -> None:
    popen_called = False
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

    def _fake_popen(cmd: list[str], cwd: str | None = None) -> object:
        nonlocal popen_called
        popen_called = True
        return object()

    monkeypatch.setattr(verify_script, "_repo_root", _fake_repo_root)
    monkeypatch.setattr(verify_script, "load_experiment", _fake_load_experiment)
    monkeypatch.setattr(verify_script, "run_monte_carlo_evaluation", _fake_run_mc)
    monkeypatch.setattr(verify_script, "save_results", _fake_save_results)
    monkeypatch.setattr(verify_script, "load_artifacts", _fake_load_artifacts)
    monkeypatch.setattr(verify_script.subprocess, "Popen", _fake_popen)

    out = verify_script.run(["--output-dir", "artifacts", "--no-launch"])
    assert out == run_dir
    assert not popen_called


def test_debug_flag_forwarded_to_dashboard_subprocess(
    monkeypatch, tmp_path: Path
) -> None:
    captured_cmd: list[str] | None = None

    class _FakeProc:
        pid = 101

    def _fake_repo_root() -> Path:
        return tmp_path

    def _fake_load_experiment(path: Path, base_dir: Path) -> _SimpleExperimentConfig:
        return _dummy_config()

    def _fake_run_mc(config: Any, store_trajectories: bool) -> object:
        return object()

    def _fake_save_results(result: Any, output_dir: Path) -> Path:
        return tmp_path / "run"

    def _fake_load_artifacts(path: Path) -> object:
        return object()

    def _fake_popen(cmd: list[str], cwd: str | None = None) -> _FakeProc:
        nonlocal captured_cmd
        captured_cmd = cmd
        return _FakeProc()

    def _fake_subprocess_run(*args: Any, **kwargs: Any) -> object:
        @dataclass
        class _FakeResult:
            returncode: int = 1
            stdout: str = ""
        return _FakeResult()

    monkeypatch.setattr(verify_script, "_repo_root", _fake_repo_root)
    monkeypatch.setattr(verify_script, "load_experiment", _fake_load_experiment)
    monkeypatch.setattr(verify_script, "run_monte_carlo_evaluation", _fake_run_mc)
    monkeypatch.setattr(verify_script, "save_results", _fake_save_results)
    monkeypatch.setattr(verify_script, "load_artifacts", _fake_load_artifacts)
    monkeypatch.setattr(verify_script.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(verify_script.subprocess, "run", _fake_subprocess_run)

    verify_script.run(["--output-dir", "artifacts", "--debug"])

    assert captured_cmd is not None
    assert "--debug" in captured_cmd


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
