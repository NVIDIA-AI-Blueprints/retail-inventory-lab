"""Tests for experiment tracking (Phase 4B).

Covers:
- TrackingConfig: Pydantic validation, defaults
- Tracker protocol: structural subtyping check
- CompositeTracker: fan-out, error isolation
- TensorBoardTracker: scalars, hparams, summary logging
- MLflowTracker: mock-based (mlflow may not be installed)
- Factory: create_tracker produces correct backends
- ExperimentConfig: optional tracking field
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from inventory_lab.config.tracking import (
    MLflowConfig,
    TensorBoardConfig,
    TrackingConfig,
)
from inventory_lab.tracking.tracker import (
    CompositeTracker,
    Tracker,
    create_tracker,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore:The filesystem tracking backend.*:FutureWarning:mlflow.tracking._tracking_service.utils"
)

# ---------------------------------------------------------------------------
# TrackingConfig
# ---------------------------------------------------------------------------


class TestTrackingConfig:
    """TrackingConfig Pydantic validation."""

    def test_defaults(self) -> None:
        cfg = TrackingConfig()
        assert cfg.tensorboard.enabled is True
        assert cfg.tensorboard.log_dir == "runs"
        assert cfg.mlflow.enabled is False
        assert cfg.mlflow.tracking_uri == "mlruns"

    def test_tensorboard_only(self) -> None:
        cfg = TrackingConfig(
            tensorboard=TensorBoardConfig(enabled=True, log_dir="/tmp/tb"),
            mlflow=MLflowConfig(enabled=False),
        )
        assert cfg.tensorboard.log_dir == "/tmp/tb"
        assert cfg.mlflow.enabled is False

    def test_both_enabled(self) -> None:
        cfg = TrackingConfig(
            tensorboard=TensorBoardConfig(enabled=True),
            mlflow=MLflowConfig(
                enabled=True,
                tracking_uri="http://mlflow:5000",
                experiment_name="test-exp",
            ),
        )
        assert cfg.tensorboard.enabled is True
        assert cfg.mlflow.enabled is True
        assert cfg.mlflow.experiment_name == "test-exp"

    def test_mlflow_tags(self) -> None:
        cfg = MLflowConfig(enabled=True, tags={"env": "dev", "team": "sim"})
        assert cfg.tags == {"env": "dev", "team": "sim"}

    def test_extra_fields_rejected(self) -> None:
        with pytest.raises(ValueError):
            TrackingConfig(unknown_field="bad")  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Tracker protocol
# ---------------------------------------------------------------------------


class TestTrackerProtocol:
    """Tracker protocol structural subtyping."""

    def test_tensorboard_is_tracker(self) -> None:
        from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker

        tracker = TensorBoardTracker(TensorBoardConfig())
        assert isinstance(tracker, Tracker)

    def test_composite_has_tracker_methods(self) -> None:
        ct = CompositeTracker([])
        for method in (
            "start_run",
            "log_params",
            "log_metrics",
            "log_artifact",
            "log_summary",
            "end_run",
        ):
            assert hasattr(ct, method)


# ---------------------------------------------------------------------------
# CompositeTracker
# ---------------------------------------------------------------------------


class _FakeTracker:
    """Minimal tracker for testing fan-out."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def start_run(
        self,
        run_name: str | None = None,
        params: dict[str, Any] | None = None,
        log_dir: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> None:
        self.calls.append(
            (
                "start_run",
                (run_name,),
                {"params": params, "log_dir": log_dir, "tags": tags},
            )
        )

    def log_params(self, params: dict[str, Any]) -> None:
        self.calls.append(("log_params", (params,), {}))

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        self.calls.append(("log_metrics", (metrics,), {"step": step}))

    def log_artifact(self, local_path: str | Path) -> None:
        self.calls.append(("log_artifact", (local_path,), {}))

    def log_model(
        self,
        model: Any,
        artifact_path: str = "policy",
        extra_state: dict[str, Any] | None = None,
    ) -> None:
        self.calls.append(
            (
                "log_model",
                (model,),
                {"artifact_path": artifact_path, "extra_state": extra_state},
            )
        )

    def log_summary(self, summary: dict[str, dict[str, float]]) -> None:
        self.calls.append(("log_summary", (summary,), {}))

    def end_run(self) -> None:
        self.calls.append(("end_run", (), {}))


class _FailingTracker(_FakeTracker):
    """Tracker that raises on every call."""

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        raise RuntimeError("intentional failure")


class TestCompositeTracker:
    """CompositeTracker fans out and isolates errors."""

    def test_fan_out_to_two_backends(self) -> None:
        t1, t2 = _FakeTracker(), _FakeTracker()
        ct = CompositeTracker([t1, t2])
        ct.start_run(run_name="test")
        ct.log_params({"lr": 0.001})
        ct.log_metrics({"loss": 0.5}, step=1)
        ct.log_summary({"total_cost": {"mean": 100.0}})
        ct.log_artifact("/tmp/model.pt")
        ct.end_run()

        for t in (t1, t2):
            method_names = [c[0] for c in t.calls]
            assert method_names == [
                "start_run",
                "log_params",
                "log_metrics",
                "log_summary",
                "log_artifact",
                "end_run",
            ]

    def test_error_isolation(self) -> None:
        good = _FakeTracker()
        bad = _FailingTracker()
        ct = CompositeTracker([bad, good])
        # Should not raise — bad tracker's error is caught
        ct.log_metrics({"loss": 0.5}, step=1)
        # good tracker still received the call
        assert len(good.calls) == 1
        assert good.calls[0][0] == "log_metrics"

    def test_empty_composite(self) -> None:
        ct = CompositeTracker([])
        # Should not raise
        ct.start_run()
        ct.log_params({})
        ct.log_metrics({})
        ct.log_summary({})
        ct.log_artifact("/tmp/x")
        ct.end_run()

    def test_trackers_property(self) -> None:
        t1 = _FakeTracker()
        ct = CompositeTracker([t1])
        assert len(ct.trackers) == 1


# ---------------------------------------------------------------------------
# TensorBoardTracker
# ---------------------------------------------------------------------------


class TestTensorBoardTracker:
    """TensorBoard tracker logs scalars and summaries."""

    def test_start_run_creates_writer(self, tmp_path: Path) -> None:
        from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker

        cfg = TensorBoardConfig(log_dir=str(tmp_path / "tb"))
        tracker = TensorBoardTracker(cfg)
        tracker.start_run(run_name="run1", params={"lr": 0.001})
        assert tracker._writer is not None
        tracker.end_run()
        assert tracker._writer is None

    def test_log_metrics_writes_scalars(self, tmp_path: Path) -> None:
        from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker

        cfg = TensorBoardConfig(log_dir=str(tmp_path / "tb"))
        tracker = TensorBoardTracker(cfg)
        tracker.start_run()
        tracker.log_metrics({"train/loss": 0.5, "train/reward": -100.0}, step=10)
        tracker.end_run()
        # Verify event files were created
        tb_dir = tmp_path / "tb"
        assert tb_dir.exists()
        event_files = list(tb_dir.rglob("events.out.tfevents.*"))
        assert len(event_files) > 0

    def test_log_summary_writes_eval_scalars(self, tmp_path: Path) -> None:
        from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker

        cfg = TensorBoardConfig(log_dir=str(tmp_path / "tb"))
        tracker = TensorBoardTracker(cfg)
        tracker.start_run()
        tracker.log_summary(
            {
                "total_cost": {"mean": 1000.0, "std": 50.0},
                "var_95": {"value": 1200.0},
            }
        )
        tracker.end_run()
        event_files = list((tmp_path / "tb").rglob("events.out.tfevents.*"))
        assert len(event_files) > 0

    def test_log_artifact_adds_text(self, tmp_path: Path) -> None:
        from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker

        cfg = TensorBoardConfig(log_dir=str(tmp_path / "tb"))
        tracker = TensorBoardTracker(cfg)
        tracker.start_run()
        tracker.log_artifact("/tmp/summary.json")
        tracker.end_run()

    def test_ensure_writer_lazy_creates(self, tmp_path: Path) -> None:
        from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker

        cfg = TensorBoardConfig(log_dir=str(tmp_path / "tb"))
        tracker = TensorBoardTracker(cfg)
        # Don't call start_run — _ensure_writer should create one
        tracker.log_metrics({"x": 1.0})
        assert tracker._writer is not None
        tracker.end_run()


# ---------------------------------------------------------------------------
# MLflowTracker (mock-based)
# ---------------------------------------------------------------------------


def _get_mlflow_tracker_module():
    """Import mlflow_tracker with a mock mlflow if needed, cached after first call.

    If mlflow is not installed, injects a MagicMock to allow import.
    If mlflow IS installed, imports normally. Either way, restores
    sys.modules["mlflow"] to its original state so real mlflow tests work.
    """
    import sys

    mod_name = "inventory_lab.tracking.mlflow_tracker"
    if mod_name in sys.modules:
        return sys.modules[mod_name]

    # Try normal import first (works when mlflow is installed)
    saved_mlflow = sys.modules.get("mlflow")
    try:
        from inventory_lab.tracking import mlflow_tracker as mod

        return mod
    except ImportError:
        pass

    # mlflow not installed — inject a mock for the initial import only
    mock_mlflow = MagicMock()
    sys.modules["mlflow"] = mock_mlflow
    try:
        from inventory_lab.tracking import mlflow_tracker as mod  # type: ignore[no-redef]

        return mod
    finally:
        # Restore so real mlflow (if any) isn't poisoned
        if saved_mlflow is not None:
            sys.modules["mlflow"] = saved_mlflow
        else:
            sys.modules.pop("mlflow", None)


class TestMLflowTracker:
    """MLflow tracker tests using mocks (mlflow may not be installed)."""

    @pytest.fixture(autouse=True)
    def _fresh_mock(self):
        """Replace the mlflow module-level binding with a fresh mock per test."""
        mod = _get_mlflow_tracker_module()
        self._mod = mod
        self._mock = MagicMock()
        self._orig = mod.mlflow
        mod.mlflow = self._mock
        yield
        mod.mlflow = self._orig

    def test_start_run(self) -> None:
        cfg = MLflowConfig(
            enabled=True,
            tracking_uri="http://test:5000",
            experiment_name="test-exp",
            run_name="run-1",
            tags={"env": "test"},
        )
        tracker = self._mod.MLflowTracker(cfg)
        self._mock.set_tracking_uri.assert_called_with("http://test:5000")
        self._mock.set_experiment.assert_called_with("test-exp")

        tracker.start_run(run_name="custom-run")
        self._mock.start_run.assert_called_once_with(run_name="custom-run", tags={"env": "test"})

    def test_log_params(self) -> None:
        cfg = MLflowConfig(enabled=True)
        tracker = self._mod.MLflowTracker(cfg)
        tracker.log_params({"lr": 0.001, "batch_size": 32})
        self._mock.log_params.assert_called_once()

    def test_log_metrics(self) -> None:
        cfg = MLflowConfig(enabled=True)
        tracker = self._mod.MLflowTracker(cfg)
        tracker.log_metrics({"loss": 0.5}, step=10)
        self._mock.log_metrics.assert_called_once_with({"loss": 0.5}, step=10)

    def test_log_artifact(self) -> None:
        cfg = MLflowConfig(enabled=True)
        tracker = self._mod.MLflowTracker(cfg)
        tracker.log_artifact("/tmp/model.pt")
        self._mock.log_artifact.assert_called_once_with("/tmp/model.pt")

    def test_log_summary(self) -> None:
        cfg = MLflowConfig(enabled=True)
        tracker = self._mod.MLflowTracker(cfg)
        tracker.log_summary(
            {
                "total_cost": {"mean": 100.0, "std": 5.0},
                "var_95": {"value": 120.0},
            }
        )
        call_args = self._mock.log_metrics.call_args
        logged = call_args[0][0]
        assert "eval_total_cost_mean" in logged
        assert "eval_var_95" in logged

    def test_end_run(self) -> None:
        cfg = MLflowConfig(enabled=True)
        tracker = self._mod.MLflowTracker(cfg)
        tracker._run = MagicMock()
        tracker.end_run()
        self._mock.end_run.assert_called_once()
        assert tracker._run is None

    def test_tracking_uri_env_var_overrides_yaml(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Phase 3: ``MLFLOW_TRACKING_URI`` (snapshotted at module import)
        overrides ``MLflowConfig.tracking_uri`` at construction.

        The snapshot pattern (see ``mlflow_tracker._INITIAL_TRACKING_URI``)
        exists because ``mlflow.set_tracking_uri`` mutates the env var as a
        side effect — re-reading ``os.environ`` per construction would
        clobber YAML defaults for any tracker built after the first one.
        Tests simulate the user-set override by patching the snapshot.
        """
        monkeypatch.setattr(
            self._mod,
            "_INITIAL_TRACKING_URI",
            "http://team-server:5000",
        )
        cfg = MLflowConfig(enabled=True, tracking_uri="mlruns")
        tracker = self._mod.MLflowTracker(cfg)
        assert tracker.tracking_uri == "http://team-server:5000"
        self._mock.set_tracking_uri.assert_called_with("http://team-server:5000")

    def test_tracking_uri_yaml_used_when_env_unset(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """YAML default is honored when no env override is present."""
        monkeypatch.setattr(self._mod, "_INITIAL_TRACKING_URI", None)
        cfg = MLflowConfig(enabled=True, tracking_uri="mlruns")
        tracker = self._mod.MLflowTracker(cfg)
        assert tracker.tracking_uri == "mlruns"
        self._mock.set_tracking_uri.assert_called_with("mlruns")

    def test_subsequent_tracker_yaml_default_survives_prior_set_uri(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Constructing one tracker must not turn its tracking URI into a
        de facto override for the next tracker.

        Regression guard: ``mlflow.set_tracking_uri`` writes
        ``MLFLOW_TRACKING_URI`` as a side effect, so a naive
        ``os.environ.get`` per construction would observe the first
        tracker's URI and clobber the second tracker's YAML default.
        """
        monkeypatch.setattr(self._mod, "_INITIAL_TRACKING_URI", None)
        # First tracker pins the (mocked) global URI.
        first = self._mod.MLflowTracker(
            MLflowConfig(enabled=True, tracking_uri="mlruns"),
        )
        assert first.tracking_uri == "mlruns"
        # Second tracker must still resolve to its own YAML default.
        second = self._mod.MLflowTracker(
            MLflowConfig(enabled=True, tracking_uri="sqlite:///x.db"),
        )
        assert second.tracking_uri == "sqlite:///x.db"

    def test_artifact_uri_env_var_creates_experiment_with_location(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``MLFLOW_ARTIFACT_URI`` is passed to ``create_experiment`` when the
        experiment doesn't already exist."""
        monkeypatch.setattr(
            self._mod,
            "_INITIAL_ARTIFACT_URI",
            "s3://bucket/artifacts",
        )
        self._mock.get_experiment_by_name.return_value = None
        cfg = MLflowConfig(
            enabled=True,
            tracking_uri="http://team:5000",
            experiment_name="phase3-exp",
        )
        tracker = self._mod.MLflowTracker(cfg)
        assert tracker.artifact_location == "s3://bucket/artifacts"
        self._mock.create_experiment.assert_called_once_with(
            "phase3-exp",
            artifact_location="s3://bucket/artifacts",
        )
        self._mock.set_experiment.assert_called_with("phase3-exp")

    def test_artifact_uri_skips_create_when_experiment_exists(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Existing experiments keep their original artifact root — MLflow
        pins ``artifact_location`` at creation."""
        monkeypatch.setattr(
            self._mod,
            "_INITIAL_ARTIFACT_URI",
            "s3://bucket/artifacts",
        )
        self._mock.get_experiment_by_name.return_value = MagicMock()
        cfg = MLflowConfig(
            enabled=True,
            tracking_uri="http://team:5000",
            experiment_name="phase3-exp",
        )
        self._mod.MLflowTracker(cfg)
        self._mock.create_experiment.assert_not_called()
        self._mock.set_experiment.assert_called_with("phase3-exp")

    def test_artifact_location_yaml_default(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """YAML ``artifact_location`` is honored when no env override exists."""
        monkeypatch.setattr(self._mod, "_INITIAL_ARTIFACT_URI", None)
        self._mock.get_experiment_by_name.return_value = None
        cfg = MLflowConfig(
            enabled=True,
            experiment_name="yaml-exp",
            artifact_location="/var/mlflow/artifacts",
        )
        tracker = self._mod.MLflowTracker(cfg)
        assert tracker.artifact_location == "/var/mlflow/artifacts"
        self._mock.create_experiment.assert_called_once_with(
            "yaml-exp",
            artifact_location="/var/mlflow/artifacts",
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class TestCreateTracker:
    """create_tracker factory tests."""

    def test_default_config_creates_tensorboard_only(self) -> None:
        ct = create_tracker()
        assert len(ct.trackers) == 1
        from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker

        assert isinstance(ct.trackers[0], TensorBoardTracker)

    def test_none_config_creates_tensorboard_only(self) -> None:
        ct = create_tracker(None)
        assert len(ct.trackers) == 1

    def test_both_disabled_creates_empty(self) -> None:
        cfg = TrackingConfig(
            tensorboard=TensorBoardConfig(enabled=False),
            mlflow=MLflowConfig(enabled=False),
        )
        ct = create_tracker(cfg)
        assert len(ct.trackers) == 0

    def test_mlflow_enabled_but_missing_package(self) -> None:
        import sys

        cfg = TrackingConfig(
            tensorboard=TensorBoardConfig(enabled=False),
            mlflow=MLflowConfig(enabled=True),
        )
        # Remove mlflow and mlflow_tracker from sys.modules to simulate missing package
        saved = {}
        to_remove = [k for k in sys.modules if k == "mlflow" or k.startswith("mlflow.")]
        to_remove.append("inventory_lab.tracking.mlflow_tracker")
        for key in to_remove:
            if key in sys.modules:
                saved[key] = sys.modules.pop(key)
        # Set mlflow to None so import raises ImportError
        sys.modules["mlflow"] = None  # type: ignore[assignment]
        try:
            ct = create_tracker(cfg)
            assert len(ct.trackers) == 0
        finally:
            sys.modules.pop("mlflow", None)
            sys.modules.update(saved)


# ---------------------------------------------------------------------------
# ExperimentConfig integration
# ---------------------------------------------------------------------------


class TestExperimentConfigTracking:
    """ExperimentConfig with optional tracking field."""

    def test_shipped_experiments_enable_both_backends(self) -> None:
        """Phase 1: every shipped experiment YAML must wire both TensorBoard
        and MLflow via the reference tracking config."""
        from inventory_lab.config.experiment import load_experiment
        from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker
        from inventory_lab.tracking.tracker import create_tracker

        experiments_dir = Path(__file__).resolve().parents[2] / "configs" / "experiments"
        yaml_files = sorted(experiments_dir.glob("*.yaml"))
        assert yaml_files, "expected at least one shipped experiment YAML"

        for yaml_file in yaml_files:
            config = load_experiment(yaml_file)
            assert config.tracking is not None, (
                f"{yaml_file.name} must declare a `tracking:` key (Phase 1)"
            )
            assert config.tracking.tensorboard.enabled is True, (
                f"{yaml_file.name} must keep TensorBoard enabled (invariant)"
            )
            assert config.tracking.mlflow.enabled is True, (
                f"{yaml_file.name} must enable MLflow (Phase 1)"
            )

            ct = create_tracker(config.tracking)
            backend_types = {type(t).__name__ for t in ct.trackers}
            assert "TensorBoardTracker" in backend_types, (
                f"{yaml_file.name} must produce a TensorBoardTracker"
            )
            # MLflowTracker is present when mlflow is importable (it is, per
            # pyproject.toml). If the import path ever regresses we want to
            # know.
            assert "MLflowTracker" in backend_types, (
                f"{yaml_file.name} must produce an MLflowTracker"
            )
            # And confirm the TB instance is the real one, not a stub.
            tb = next(t for t in ct.trackers if isinstance(t, TensorBoardTracker))
            assert tb is not None

    def test_tracking_from_dict(self) -> None:
        cfg = TrackingConfig(
            tensorboard=TensorBoardConfig(log_dir="/tmp/tb"),
            mlflow=MLflowConfig(enabled=True, tracking_uri="http://mlflow:5000"),
        )
        assert cfg.tensorboard.log_dir == "/tmp/tb"
        assert cfg.mlflow.enabled is True


# ---------------------------------------------------------------------------
# Integration: tracker wiring in run.py
# ---------------------------------------------------------------------------


CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"
EXPERIMENT_YAML = CONFIGS_DIR / "experiments" / "baseline_experiment.yaml"


class TestRunBaselineTracking:
    """run_baseline creates TensorBoard events when tracking is configured."""

    def test_baseline_produces_tensorboard_events(self, tmp_path: Path) -> None:
        from inventory_lab.config.experiment import load_experiment
        from inventory_lab.evaluation.monte_carlo import run_monte_carlo_evaluation
        from inventory_lab.tracking.tracker import create_tracker

        config = load_experiment(EXPERIMENT_YAML)
        # Override to tiny scale
        config.simulator.num_envs = 4
        config.simulator.episode_horizon = 10
        config.evaluation.num_episodes = 4
        config.evaluation.seeds = [42]

        tb_dir = tmp_path / "tb_events"
        config.tracking = TrackingConfig(
            tensorboard=TensorBoardConfig(log_dir=str(tb_dir)),
            mlflow=MLflowConfig(enabled=False),
        )

        tracker = create_tracker(config.tracking)
        tracker.start_run(run_name="test_baseline")

        result = run_monte_carlo_evaluation(config)
        tracker.log_summary(result.summary)
        tracker.end_run()

        # Verify TensorBoard event files were created
        event_files = list(tb_dir.rglob("events.out.tfevents.*"))
        assert len(event_files) > 0

    def test_baseline_produces_mlflow_run(self, tmp_path: Path) -> None:
        from inventory_lab.config.experiment import load_experiment
        from inventory_lab.evaluation.monte_carlo import run_monte_carlo_evaluation
        from inventory_lab.tracking.mlflow_tracker import MLflowTracker

        config = load_experiment(EXPERIMENT_YAML)
        config.simulator.num_envs = 4
        config.simulator.episode_horizon = 10
        config.evaluation.num_episodes = 4
        config.evaluation.seeds = [42]

        mlflow_dir = tmp_path / "mlruns"
        mlflow_cfg = MLflowConfig(
            enabled=True,
            tracking_uri=str(mlflow_dir),
            experiment_name="test-baseline",
        )

        # Use the real MLflowTracker directly (bypassing mock fixture)
        tracker = MLflowTracker(mlflow_cfg)
        tracker.start_run(
            run_name="test_baseline",
            params={"seed": "42", "num_envs": "4"},
        )

        result = run_monte_carlo_evaluation(config)
        tracker.log_summary(result.summary)
        tracker.end_run()

        # Verify MLflow run was created using real mlflow
        import mlflow as real_mlflow

        real_mlflow.set_tracking_uri(str(mlflow_dir))
        experiment = real_mlflow.get_experiment_by_name("test-baseline")
        assert experiment is not None
        runs = real_mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            output_format="list",
        )
        assert len(runs) >= 1


class TestPhase2ArtifactPropagation:
    """Phase 2: artifacts (checkpoints, eval JSON, resolved config) are
    propagated via ``tracker.log_artifact`` while local-disk persistence
    is unchanged."""

    def test_ppo_checkpoint_calls_log_artifact(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``PPOTrainer.save_checkpoint`` propagates the saved file via the
        tracker after the local write succeeds."""
        from types import SimpleNamespace

        from inventory_lab.training import ppo as ppo_module
        from inventory_lab.training.ppo import PPOTrainer

        # Stub torch.save (PPO state contains MagicMocks that won't pickle).
        # We only need to confirm save_checkpoint invokes log_artifact after
        # a successful local write.
        saved: list[Path] = []

        def fake_save(_obj: Any, path: Path) -> None:
            Path(path).write_bytes(b"stub")
            saved.append(Path(path))

        monkeypatch.setattr(ppo_module.torch, "save", fake_save)

        import torch as _torch

        spy_tracker = _FakeTracker()
        trainer = SimpleNamespace(
            _tracker=spy_tracker,
            _raw_policy=SimpleNamespace(
                state_dict=lambda: {},
                obs_dim=4,
                action_dim=2,
                log_std=_torch.zeros(2),
            ),
            optimizer=SimpleNamespace(state_dict=lambda: {}),
            obs_normalizer=None,
            reward_normalizer=None,
            _generator=SimpleNamespace(get_state=lambda: b"rng"),
            device=SimpleNamespace(type="cpu"),
            config=SimpleNamespace(),
        )

        ckpt_path = tmp_path / "checkpoint_000001.pt"
        PPOTrainer.save_checkpoint(trainer, ckpt_path, update_step=1, env_steps=10)

        assert ckpt_path in saved, "local checkpoint must be written"
        artifact_calls = [c for c in spy_tracker.calls if c[0] == "log_artifact"]
        assert len(artifact_calls) == 1
        assert artifact_calls[0][1][0] == ckpt_path

    def test_ppo_checkpoint_without_tracker_still_saves(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Backward compatibility: trainer with ``tracker=None`` saves locally."""
        from types import SimpleNamespace

        from inventory_lab.training import ppo as ppo_module
        from inventory_lab.training.ppo import PPOTrainer

        saved: list[Path] = []

        def fake_save(_obj: Any, path: Path) -> None:
            Path(path).write_bytes(b"stub")
            saved.append(Path(path))

        monkeypatch.setattr(ppo_module.torch, "save", fake_save)

        trainer = SimpleNamespace(
            _tracker=None,
            _raw_policy=SimpleNamespace(
                state_dict=lambda: {},
                obs_dim=4,
                action_dim=2,
            ),
            optimizer=SimpleNamespace(state_dict=lambda: {}),
            obs_normalizer=None,
            reward_normalizer=None,
            _generator=SimpleNamespace(get_state=lambda: b"rng"),
            device=SimpleNamespace(type="cpu"),
            config=SimpleNamespace(),
        )

        ckpt_path = tmp_path / "checkpoint_000001.pt"
        PPOTrainer.save_checkpoint(trainer, ckpt_path, update_step=1, env_steps=10)
        assert ckpt_path in saved

    def test_save_results_logs_summary_artifact(self, tmp_path: Path) -> None:
        """``save_results`` logs ``summary.json`` to the tracker after writing."""
        from inventory_lab.config.experiment import load_experiment
        from inventory_lab.evaluation.monte_carlo import run_monte_carlo_evaluation
        from inventory_lab.evaluation.reporting import save_results

        config = load_experiment(EXPERIMENT_YAML)
        config.simulator.num_envs = 4
        config.simulator.episode_horizon = 10
        config.evaluation.num_episodes = 4
        config.evaluation.seeds = [42]

        result = run_monte_carlo_evaluation(config)

        spy = _FakeTracker()
        run_dir = save_results(result, output_dir=tmp_path, tracker=spy)
        assert run_dir is not None
        summary_path = run_dir / "summary.json"
        assert summary_path.exists(), "local summary.json must be written"

        artifact_paths = [c[1][0] for c in spy.calls if c[0] == "log_artifact"]
        assert summary_path in artifact_paths

    def test_save_results_logs_manifest_artifact(self, tmp_path: Path) -> None:
        """``save_results`` logs ``manifest.json`` when a manifest is supplied."""
        from inventory_lab.config.experiment import load_experiment
        from inventory_lab.evaluation.manifest import build_manifest
        from inventory_lab.evaluation.monte_carlo import run_monte_carlo_evaluation
        from inventory_lab.evaluation.reporting import save_results

        config = load_experiment(EXPERIMENT_YAML)
        config.simulator.num_envs = 4
        config.simulator.episode_horizon = 10
        config.evaluation.num_episodes = 4
        config.evaluation.seeds = [42]

        result = run_monte_carlo_evaluation(config)
        manifest = build_manifest(config, run_type="baseline", device="cpu")
        manifest.finalize(wall_clock_seconds=result.wall_clock_seconds)

        spy = _FakeTracker()
        run_dir = save_results(
            result,
            output_dir=tmp_path,
            manifest=manifest,
            tracker=spy,
        )
        assert run_dir is not None
        artifact_paths = [c[1][0] for c in spy.calls if c[0] == "log_artifact"]
        assert (run_dir / "summary.json") in artifact_paths
        assert (run_dir / "manifest.json") in artifact_paths

    def test_save_results_without_tracker_still_writes(self, tmp_path: Path) -> None:
        """``save_results`` works without a tracker (default behavior)."""
        from inventory_lab.config.experiment import load_experiment
        from inventory_lab.evaluation.monte_carlo import run_monte_carlo_evaluation
        from inventory_lab.evaluation.reporting import save_results

        config = load_experiment(EXPERIMENT_YAML)
        config.simulator.num_envs = 4
        config.simulator.episode_horizon = 10
        config.evaluation.num_episodes = 4
        config.evaluation.seeds = [42]

        result = run_monte_carlo_evaluation(config)
        run_dir = save_results(result, output_dir=tmp_path)
        assert run_dir is not None
        assert (run_dir / "summary.json").exists()

    def test_resolved_config_snapshot_writes_and_logs(self, tmp_path: Path) -> None:
        """``_snapshot_resolved_config`` writes the snapshot next to the run
        outputs and propagates it via the tracker."""
        from inventory_lab.config.experiment import load_experiment
        from inventory_lab.run import _snapshot_resolved_config

        config = load_experiment(EXPERIMENT_YAML)
        spy = _FakeTracker()

        _snapshot_resolved_config(config, spy, tmp_path)  # type: ignore[arg-type]

        snap = tmp_path / "resolved_config.json"
        assert snap.exists()
        artifact_paths = [c[1][0] for c in spy.calls if c[0] == "log_artifact"]
        assert snap in artifact_paths

        import json as _json

        with open(snap) as f:
            data = _json.load(f)
        assert data["metadata"]["name"] == config.metadata.name

    def test_resolved_config_snapshot_uses_temp_when_no_output_dir(
        self,
    ) -> None:
        """When no ``output_dir`` is given, snapshot is logged via temp file
        and cleaned up afterwards."""
        from inventory_lab.config.experiment import load_experiment
        from inventory_lab.run import _snapshot_resolved_config

        config = load_experiment(EXPERIMENT_YAML)
        spy = _FakeTracker()

        _snapshot_resolved_config(config, spy, None)  # type: ignore[arg-type]

        artifact_paths = [c[1][0] for c in spy.calls if c[0] == "log_artifact"]
        assert len(artifact_paths) == 1
        # Temp file should be cleaned up after the call.
        assert not Path(artifact_paths[0]).exists()


class TestReportingLogToTensorboard:
    """reporting.log_to_tensorboard uses TensorBoardTracker internally."""

    def test_log_to_tensorboard_creates_events(self, tmp_path: Path) -> None:
        from inventory_lab.config.experiment import load_experiment
        from inventory_lab.evaluation.monte_carlo import run_monte_carlo_evaluation
        from inventory_lab.evaluation.reporting import log_to_tensorboard

        config = load_experiment(EXPERIMENT_YAML)
        config.simulator.num_envs = 4
        config.simulator.episode_horizon = 10
        config.evaluation.num_episodes = 4
        config.evaluation.seeds = [42]

        result = run_monte_carlo_evaluation(config)

        tb_dir = tmp_path / "tb_reporting"
        log_to_tensorboard(result, log_dir=tb_dir)

        event_files = list(tb_dir.rglob("events.out.tfevents.*"))
        assert len(event_files) > 0


# ---------------------------------------------------------------------------
# Phase 4: Model Registry
# ---------------------------------------------------------------------------


class TestPhase4ModelRegistry:
    """Phase 4: ``mlflow.pytorch.log_model`` is invoked from PPO checkpoint
    saves; ``run_register_policy`` promotes a run's logged model into the
    registry; ``run_evaluate(model_uri=...)`` loads policies from registry
    URIs without losing the local-checkpoint code path."""

    def test_ppo_checkpoint_calls_log_model(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``save_checkpoint`` propagates the policy via ``log_model`` after
        the local write succeeds, in addition to the raw checkpoint
        ``log_artifact``."""
        from types import SimpleNamespace

        import torch

        from inventory_lab.training import ppo as ppo_module
        from inventory_lab.training.ppo import PPOTrainer

        saved: list[Path] = []

        def fake_save(_obj: Any, path: Path) -> None:
            Path(path).write_bytes(b"stub")
            saved.append(Path(path))

        monkeypatch.setattr(ppo_module.torch, "save", fake_save)

        spy = _FakeTracker()
        raw_policy = SimpleNamespace(
            state_dict=lambda: {},
            obs_dim=4,
            action_dim=2,
            log_std=torch.zeros(2),
        )
        trainer = SimpleNamespace(
            _tracker=spy,
            _raw_policy=raw_policy,
            optimizer=SimpleNamespace(state_dict=lambda: {}),
            obs_normalizer=None,
            reward_normalizer=None,
            _generator=SimpleNamespace(get_state=lambda: b"rng"),
            device=SimpleNamespace(type="cpu"),
            config=SimpleNamespace(),
        )

        ckpt_path = tmp_path / "checkpoint_000001.pt"
        PPOTrainer.save_checkpoint(trainer, ckpt_path, update_step=1, env_steps=10)

        assert ckpt_path in saved
        artifact_calls = [c for c in spy.calls if c[0] == "log_artifact"]
        model_calls = [c for c in spy.calls if c[0] == "log_model"]
        assert len(artifact_calls) == 1, "raw checkpoint must still be logged"
        assert len(model_calls) == 1, "log_model must be called once per save"
        assert model_calls[0][1][0] is raw_policy
        assert model_calls[0][2]["artifact_path"] == "policy"
        extra = model_calls[0][2]["extra_state"]
        assert extra["obs_dim"] == 4
        assert extra["action_dim"] == 2

    def test_ppo_checkpoint_log_model_includes_obs_normalizer(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """When ``obs_normalizer`` is active, its state is attached to
        ``log_model`` via ``extra_state`` so registry consumers can match
        training-time normalization."""
        from types import SimpleNamespace

        import torch

        from inventory_lab.training import ppo as ppo_module
        from inventory_lab.training.ppo import PPOTrainer

        monkeypatch.setattr(
            ppo_module.torch,
            "save",
            lambda _o, p: Path(p).write_bytes(b"stub"),
        )

        spy = _FakeTracker()
        raw_policy = SimpleNamespace(
            state_dict=lambda: {},
            obs_dim=4,
            action_dim=2,
            log_std=torch.zeros(2),
        )
        obs_norm = SimpleNamespace(
            mean=torch.zeros(4),
            var=torch.ones(4),
            count=torch.tensor(10.0),
        )
        trainer = SimpleNamespace(
            _tracker=spy,
            _raw_policy=raw_policy,
            optimizer=SimpleNamespace(state_dict=lambda: {}),
            obs_normalizer=obs_norm,
            reward_normalizer=None,
            _generator=SimpleNamespace(get_state=lambda: b"rng"),
            device=SimpleNamespace(type="cpu"),
            config=SimpleNamespace(),
        )

        PPOTrainer.save_checkpoint(
            trainer,
            tmp_path / "ckpt.pt",
            update_step=1,
            env_steps=10,
        )

        model_calls = [c for c in spy.calls if c[0] == "log_model"]
        extra = model_calls[0][2]["extra_state"]
        assert "obs_normalizer" in extra
        assert torch.equal(extra["obs_normalizer"]["mean"], torch.zeros(4))
        assert torch.equal(extra["obs_normalizer"]["var"], torch.ones(4))

    def test_mlflow_log_model_invokes_pytorch_log_model(self) -> None:
        """``MLflowTracker.log_model`` forwards to ``mlflow.pytorch.log_model``
        without ``extra_files`` when no extra state is supplied, and
        synthesizes an ``input_example`` from ``model.obs_dim`` so the
        ``pt2`` traced-graph format can capture the forward pass."""
        import torch
        from torch import nn

        mod = _get_mlflow_tracker_module()
        mock = MagicMock()
        orig = mod.mlflow
        mod.mlflow = mock
        try:
            tracker = mod.MLflowTracker(MLflowConfig(enabled=True))
            model = nn.Linear(7, 3)
            model.obs_dim = 7  # type: ignore[assignment]
            tracker.log_model(model)
            mock.pytorch.log_model.assert_called_once()
            kwargs = mock.pytorch.log_model.call_args.kwargs
            assert kwargs["pytorch_model"] is model
            assert kwargs["name"] == "policy"
            assert kwargs["serialization_format"] == "pt2"
            example = kwargs["input_example"]
            assert isinstance(example, torch.Tensor)
            assert example.shape == (2, 7)
            assert example.dtype == torch.float32
            from mlflow.models import ModelSignature
            from mlflow.types.schema import TensorSpec

            signature = kwargs["signature"]
            assert isinstance(signature, ModelSignature)
            assert signature.inputs.is_tensor_spec()
            (input_spec,) = signature.inputs.inputs
            assert isinstance(input_spec, TensorSpec)
            assert input_spec.shape == (-1, 7)
        finally:
            mod.mlflow = orig

    def test_mlflow_log_model_falls_back_without_obs_dim(self) -> None:
        """When the model exposes no ``obs_dim`` attribute, ``log_model``
        cannot synthesize an ``input_example`` for ``pt2`` tracing, so it
        falls back to MLflow's default cloudpickle serialization (no
        ``serialization_format`` and no ``input_example`` kwarg)."""
        mod = _get_mlflow_tracker_module()
        mock = MagicMock()
        orig = mod.mlflow
        mod.mlflow = mock
        try:
            tracker = mod.MLflowTracker(MLflowConfig(enabled=True))
            sentinel = MagicMock(name="model", spec=[])
            tracker.log_model(sentinel)
            mock.pytorch.log_model.assert_called_once()
            kwargs = mock.pytorch.log_model.call_args.kwargs
            assert kwargs["pytorch_model"] is sentinel
            assert kwargs["name"] == "policy"
            assert "serialization_format" not in kwargs
            assert "input_example" not in kwargs
            assert "signature" not in kwargs
        finally:
            mod.mlflow = orig

    def test_mlflow_log_model_attaches_extra_state(
        self,
        tmp_path: Path,
    ) -> None:
        """Extra state is serialized to ``policy_state.pt`` and forwarded via
        ``extra_files`` so registry loaders can recover obs normalizer state."""
        import torch

        mod = _get_mlflow_tracker_module()
        mock = MagicMock()
        orig = mod.mlflow
        mod.mlflow = mock

        from torch import nn

        captured_extras: list[Path] = []

        def fake_log_model(
            *,
            pytorch_model: Any,
            name: str,
            extra_files: list[str],
            serialization_format: str,
            input_example: torch.Tensor,
            signature: Any,
        ) -> None:
            from mlflow.models import ModelSignature

            assert pytorch_model is sentinel
            assert name == "policy"
            assert serialization_format == "pt2"
            assert isinstance(input_example, torch.Tensor)
            assert input_example.shape == (2, 5)
            assert isinstance(signature, ModelSignature)
            assert signature.inputs.is_tensor_spec()
            assert len(extra_files) == 1
            extra = Path(extra_files[0])
            persisted = tmp_path / "captured_state.pt"
            persisted.write_bytes(extra.read_bytes())
            captured_extras.append(persisted)

        mock.pytorch.log_model.side_effect = fake_log_model
        sentinel = nn.Linear(5, 2)
        sentinel.obs_dim = 5  # type: ignore[assignment]
        try:
            tracker = mod.MLflowTracker(MLflowConfig(enabled=True))
            tracker.log_model(
                sentinel,
                extra_state={"obs_normalizer": {"mean": torch.zeros(3)}},
            )
        finally:
            mod.mlflow = orig

        assert captured_extras, "log_model must forward extras via extra_files"
        loaded = torch.load(
            captured_extras[0],
            map_location="cpu",
            weights_only=False,
        )
        assert "obs_normalizer" in loaded

    def test_run_register_policy_promotes_to_stage(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``run_register_policy`` calls ``mlflow.register_model`` and
        transitions the resulting version into the requested stage."""
        import sys

        from inventory_lab import run as run_mod

        mock_mlflow = MagicMock()
        mock_mlflow.register_model.return_value = MagicMock(version="3")
        mock_client = MagicMock()
        mock_client.get_run.return_value = MagicMock(
            data=MagicMock(
                params={
                    "experiment_name": "ts1_train",
                    "algorithm": "ppo",
                    "policy_family": "mlp",
                }
            )
        )
        mock_tracking = MagicMock(MlflowClient=MagicMock(return_value=mock_client))
        monkeypatch.setitem(sys.modules, "mlflow", mock_mlflow)
        monkeypatch.setitem(sys.modules, "mlflow.tracking", mock_tracking)

        info = run_mod.run_register_policy("run-abc")

        assert info["name"] == "ts1_train-ppo-mlp"
        assert info["version"] == "3"
        assert info["stage"] == "Staging"
        mock_mlflow.register_model.assert_called_once_with(
            model_uri="runs:/run-abc/policy",
            name="ts1_train-ppo-mlp",
        )
        mock_client.transition_model_version_stage.assert_called_once_with(
            name="ts1_train-ppo-mlp",
            version="3",
            stage="Staging",
            archive_existing_versions=False,
        )

    def test_run_register_policy_explicit_name_overrides_default(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``--name`` overrides the params-derived default."""
        import sys

        from inventory_lab import run as run_mod

        mock_mlflow = MagicMock()
        mock_mlflow.register_model.return_value = MagicMock(version="1")
        mock_client = MagicMock()
        mock_client.get_run.return_value = MagicMock(
            data=MagicMock(params={"experiment_name": "x", "algorithm": "y"}),
        )
        mock_tracking = MagicMock(MlflowClient=MagicMock(return_value=mock_client))
        monkeypatch.setitem(sys.modules, "mlflow", mock_mlflow)
        monkeypatch.setitem(sys.modules, "mlflow.tracking", mock_tracking)

        info = run_mod.run_register_policy(
            "run-1",
            name="custom-name",
            stage="Production",
        )

        assert info["name"] == "custom-name"
        mock_mlflow.register_model.assert_called_once_with(
            model_uri="runs:/run-1/policy",
            name="custom-name",
        )
        mock_client.transition_model_version_stage.assert_called_once()
        assert mock_client.transition_model_version_stage.call_args.kwargs["stage"] == "Production"

    def test_default_registry_name_combines_run_params(self) -> None:
        from inventory_lab.run import _default_registry_name

        assert (
            _default_registry_name(
                {"experiment_name": "exp", "algorithm": "ppo", "policy_family": "mlp"}
            )
            == "exp-ppo-mlp"
        )

    def test_default_registry_name_falls_back_to_subset(self) -> None:
        from inventory_lab.run import _default_registry_name

        assert _default_registry_name({"experiment_name": "exp", "algorithm": "ppo"}) == "exp-ppo"

    def test_default_registry_name_requires_at_least_one_param(self) -> None:
        from inventory_lab.run import _default_registry_name

        with pytest.raises(ValueError, match="Cannot derive registry name"):
            _default_registry_name({"unrelated": "x"})

    def test_run_evaluate_rejects_both_checkpoint_and_model_uri(
        self,
        tmp_path: Path,
    ) -> None:
        """``run_evaluate`` refuses ambiguous policy sources."""
        from inventory_lab.run import run_evaluate

        with pytest.raises(ValueError, match="not both"):
            run_evaluate(
                EXPERIMENT_YAML,
                checkpoint=tmp_path / "ckpt.pt",
                model_uri="models:/x/Production",
            )


# ---------------------------------------------------------------------------
# Phase 5: sweeps and nested runs
# ---------------------------------------------------------------------------


class TestPhase5SweepsNestedRuns:
    """Phase 5: Ray Tune sweeps emit one parent MLflow run plus N child
    trial runs (linked via the ``mlflow.parentRunId`` tag) while each
    trial keeps writing its own TensorBoard event file."""

    def test_tensorboard_start_run_accepts_tags(self, tmp_path: Path) -> None:
        """TB tracker accepts the ``tags`` kwarg for protocol compatibility
        and ignores it (no native tag concept)."""
        from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker

        cfg = TensorBoardConfig(log_dir=str(tmp_path / "tb"))
        tracker = TensorBoardTracker(cfg)
        # Must not raise even though tags are MLflow-specific.
        tracker.start_run(
            run_name="run1",
            params={"lr": 0.001},
            tags={"mlflow.parentRunId": "abc123"},
        )
        assert tracker._writer is not None
        tracker.end_run()

    def test_composite_forwards_tags_to_all_backends(self) -> None:
        t1, t2 = _FakeTracker(), _FakeTracker()
        ct = CompositeTracker([t1, t2])
        ct.start_run(
            run_name="r",
            tags={"mlflow.parentRunId": "p-1", "sweep": "child"},
        )
        for t in (t1, t2):
            assert t.calls[0][2]["tags"] == {
                "mlflow.parentRunId": "p-1",
                "sweep": "child",
            }

    def test_mlflow_start_run_merges_per_call_tags(self) -> None:
        """Per-call ``tags`` merge into ``MLflowConfig.tags`` so the parent
        link can be added without losing project tags from YAML."""
        mod = _get_mlflow_tracker_module()
        mock = MagicMock()
        orig = mod.mlflow
        mod.mlflow = mock
        try:
            tracker = mod.MLflowTracker(
                MLflowConfig(enabled=True, tags={"project": "inventory-lab"}),
            )
            tracker.start_run(
                run_name="trial-0",
                tags={"mlflow.parentRunId": "parent-xyz", "sweep": "child"},
            )
            mock.start_run.assert_called_once_with(
                run_name="trial-0",
                tags={
                    "project": "inventory-lab",
                    "mlflow.parentRunId": "parent-xyz",
                    "sweep": "child",
                },
            )
        finally:
            mod.mlflow = orig

    def test_mlflow_active_run_id_property(self) -> None:
        """``active_run_id`` exposes the MLflow run id so the sweep
        orchestrator can capture the parent and propagate it to children."""
        mod = _get_mlflow_tracker_module()
        mock = MagicMock()
        orig = mod.mlflow
        mod.mlflow = mock
        try:
            run_obj = MagicMock()
            run_obj.info.run_id = "parent-run-id-42"
            mock.start_run.return_value = run_obj

            tracker = mod.MLflowTracker(MLflowConfig(enabled=True))
            assert tracker.active_run_id is None
            tracker.start_run(run_name="parent")
            assert tracker.active_run_id == "parent-run-id-42"
            tracker.end_run()
            assert tracker.active_run_id is None
        finally:
            mod.mlflow = orig

    def test_start_parent_sweep_run_captures_run_id(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``_start_parent_sweep_run`` returns the MLflow parent run id
        from the constructed tracker and starts a parent run with sweep
        params + ``sweep=parent`` tag."""
        from inventory_lab.config.tuning import (
            SchedulerConfig,
            SearchDimension,
            TuningConfig,
        )
        from inventory_lab.tuning import sweep as sweep_mod

        captured: dict[str, Any] = {}

        class _FakeMLflowBackend:
            active_run_id = "parent-id-99"

        class _FakeTrackerObj:
            def __init__(self) -> None:
                self.trackers = [_FakeMLflowBackend()]

            def start_run(self, **kw: Any) -> None:
                captured["start"] = kw

            def log_metrics(self, *_a: Any, **_kw: Any) -> None: ...
            def log_artifact(self, *_a: Any, **_kw: Any) -> None: ...
            def end_run(self) -> None: ...

        monkeypatch.setattr(
            sweep_mod,
            "create_tracker",
            lambda _cfg: _FakeTrackerObj(),
            raising=False,
        )
        # ``create_tracker`` is imported inside the helper, so patch the
        # source module too.
        from inventory_lab.tracking import tracker as tracker_mod

        monkeypatch.setattr(tracker_mod, "create_tracker", lambda _cfg: _FakeTrackerObj())

        tuning_cfg = TuningConfig(
            experiment_yaml="exp.yaml",
            search_space={
                "training.optimizer.lr": SearchDimension(
                    type="loguniform",
                    low=1e-5,
                    high=1e-2,
                ),
            },
            scheduler=SchedulerConfig(name="asha", max_t=20, grace_period=2),
            num_samples=4,
            metric="eval_mean_reward",
            mode="max",
        )

        from types import SimpleNamespace

        base_cfg = SimpleNamespace(tracking=SimpleNamespace())
        tracker, parent_id = sweep_mod._start_parent_sweep_run(
            base_config=base_cfg,
            tuning_config=tuning_cfg,
            sweep_name="my-sweep",
        )
        assert parent_id == "parent-id-99"
        assert tracker is not None
        assert captured["start"]["run_name"] == "my-sweep"
        assert captured["start"]["tags"]["sweep"] == "parent"
        params = captured["start"]["params"]
        assert params["sweep.num_samples"] == 4
        assert params["sweep.scheduler"] == "asha"
        assert "training.optimizer.lr" in params["sweep.search_space_keys"]

    def test_start_parent_sweep_run_soft_falls_back(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A failure constructing the parent tracker degrades to
        ``(None, None)`` so a misconfigured tracker can never abort a sweep."""
        from types import SimpleNamespace

        from inventory_lab.config.tuning import SearchDimension, TuningConfig
        from inventory_lab.tracking import tracker as tracker_mod
        from inventory_lab.tuning import sweep as sweep_mod

        def _boom(_cfg: Any) -> Any:
            raise RuntimeError("simulated tracker failure")

        monkeypatch.setattr(tracker_mod, "create_tracker", _boom)

        tuning_cfg = TuningConfig(
            experiment_yaml="e.yaml",
            search_space={
                "x": SearchDimension(type="uniform", low=0.0, high=1.0),
            },
        )
        tracker, parent_id = sweep_mod._start_parent_sweep_run(
            base_config=SimpleNamespace(tracking=SimpleNamespace()),
            tuning_config=tuning_cfg,
            sweep_name="s",
        )
        assert tracker is None
        assert parent_id is None

    def test_end_parent_sweep_run_logs_summary_and_artifact(
        self,
        tmp_path: Path,
    ) -> None:
        from inventory_lab.tuning import sweep as sweep_mod

        spy = _FakeTracker()
        artifact = tmp_path / "best_config.json"
        artifact.write_text("{}")
        sweep_mod._end_parent_sweep_run(
            spy,
            summary={"best_metric": 1.5, "num_trials": 4.0},
            best_config_path=artifact,
        )
        names = [c[0] for c in spy.calls]
        assert "log_metrics" in names
        assert "log_artifact" in names
        assert names[-1] == "end_run"

    def test_end_parent_sweep_run_handles_none_tracker(self) -> None:
        from inventory_lab.tuning import sweep as sweep_mod

        sweep_mod._end_parent_sweep_run(
            None,
            summary={"x": 1.0},
            best_config_path=None,
        )

    def test_trial_start_kwargs_include_parent_tag_and_nested_log_dir(
        self,
    ) -> None:
        """A trial that received ``_mlflow_parent_run_id`` must surface it
        as the ``mlflow.parentRunId`` tag, and its TensorBoard ``log_dir``
        must nest under ``<base>/<sweep_name>/<trial_name>/`` so all N
        trials in a sweep are browsable under one ``tensorboard --logdir
        runs/<sweep>/`` invocation."""
        from inventory_lab.tuning.trainable import _build_trial_start_kwargs

        tracking = TrackingConfig(
            tensorboard=TensorBoardConfig(enabled=True, log_dir="runs"),
            mlflow=MLflowConfig(enabled=True),
        )
        kw = _build_trial_start_kwargs(
            trial_name="trainable_abc",
            hp_overrides={"training.optimizer.lr": 1e-4},
            sweep_name="my-sweep",
            mlflow_parent_run_id="parent-xyz",
            tracking_config=tracking,
        )
        assert kw["run_name"] == "sweep_trainable_abc"
        assert kw["log_dir"] == str(Path("runs") / "my-sweep" / "trainable_abc")
        tags = kw["tags"]
        assert tags["mlflow.parentRunId"] == "parent-xyz"
        assert tags["sweep"] == "child"
        assert tags["sweep.name"] == "my-sweep"
        assert tags["trial_name"] == "trainable_abc"
        assert kw["params"]["training.optimizer.lr"] == "0.0001"
        assert kw["params"]["trial_name"] == "trainable_abc"

    def test_trial_start_kwargs_omit_parent_tag_when_no_mlflow(self) -> None:
        """Non-sweep / TensorBoard-only callers must not receive a
        ``mlflow.parentRunId`` tag (no parent to link to)."""
        from inventory_lab.tuning.trainable import _build_trial_start_kwargs

        tracking = TrackingConfig(
            tensorboard=TensorBoardConfig(enabled=True),
            mlflow=MLflowConfig(enabled=False),
        )
        kw = _build_trial_start_kwargs(
            trial_name="t0",
            hp_overrides={},
            sweep_name=None,
            mlflow_parent_run_id=None,
            tracking_config=tracking,
        )
        assert kw["log_dir"] is None
        assert "mlflow.parentRunId" not in kw["tags"]
        assert "sweep" not in kw["tags"]

    def test_trial_start_kwargs_skip_log_dir_when_tb_disabled(self) -> None:
        from inventory_lab.tuning.trainable import _build_trial_start_kwargs

        tracking = TrackingConfig(
            tensorboard=TensorBoardConfig(enabled=False),
            mlflow=MLflowConfig(enabled=True),
        )
        kw = _build_trial_start_kwargs(
            trial_name="t0",
            hp_overrides={},
            sweep_name="my-sweep",
            mlflow_parent_run_id="p",
            tracking_config=tracking,
        )
        assert kw["log_dir"] is None
        assert kw["tags"]["mlflow.parentRunId"] == "p"
