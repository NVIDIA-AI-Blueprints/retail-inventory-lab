"""Tests for experiment tracking.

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
        # SQLite default — see ``MLflowConfig.tracking_uri`` docstring.
        # The prior ``mlruns`` filesystem store is deprecated upstream.
        assert cfg.mlflow.tracking_uri == "sqlite:///mlflow.db"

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
        """``MLFLOW_TRACKING_URI`` (snapshotted at module import)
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
            experiment_name="tracking-exp",
        )
        tracker = self._mod.MLflowTracker(cfg)
        assert tracker.artifact_location == "s3://bucket/artifacts"
        self._mock.create_experiment.assert_called_once_with(
            "tracking-exp",
            artifact_location="s3://bucket/artifacts",
        )
        self._mock.set_experiment.assert_called_with("tracking-exp")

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
            experiment_name="tracking-exp",
        )
        self._mod.MLflowTracker(cfg)
        self._mock.create_experiment.assert_not_called()
        self._mock.set_experiment.assert_called_with("tracking-exp")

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
        """Every shipped experiment YAML must wire both TensorBoard
        and MLflow via the reference tracking config."""
        from inventory_lab.config.experiment import load_experiment
        from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker
        from inventory_lab.tracking.tracker import create_tracker

        experiments_dir = Path(__file__).resolve().parents[2] / "configs" / "experiments"
        yaml_files = sorted(experiments_dir.glob("*.yaml"))
        assert yaml_files, "expected at least one shipped experiment YAML"

        for yaml_file in yaml_files:
            config = load_experiment(yaml_file)
            assert config.tracking is not None, f"{yaml_file.name} must declare a `tracking:` key"
            assert config.tracking.tensorboard.enabled is True, (
                f"{yaml_file.name} must keep TensorBoard enabled (invariant)"
            )
            assert config.tracking.mlflow.enabled is True, f"{yaml_file.name} must enable MLflow"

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
# Integration: tracker wiring in evaluation/reporting
# ---------------------------------------------------------------------------


CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"
EXPERIMENT_YAML = CONFIGS_DIR / "experiments" / "baseline_experiment.yaml"


def _load_cpu_experiment():
    from inventory_lab.config.experiment import load_experiment

    config = load_experiment(EXPERIMENT_YAML)
    config.simulator.device = "cpu"
    return config


def _run_ss_monte_carlo(config):
    """Run Monte Carlo with the configured dynamic policy."""
    from inventory_lab.envs import load_experiment_components
    from inventory_lab.evaluation.monte_carlo import run_monte_carlo_evaluation
    from inventory_lab.policies import build_policy

    components = load_experiment_components(config, device=config.simulator.device)
    policy = build_policy(components.experiment.policy, components.graph)
    return run_monte_carlo_evaluation(
        components.experiment,
        policy=policy,
        graph=components.graph,
        device=components.device,
    )


class TestBaselineTracking:
    """Baseline evaluation creates TensorBoard events when tracking is configured."""

    def test_baseline_produces_tensorboard_events(self, tmp_path: Path) -> None:
        from inventory_lab.tracking.tracker import create_tracker

        config = _load_cpu_experiment()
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

        result = _run_ss_monte_carlo(config)
        tracker.log_summary(result.summary)
        tracker.end_run()

        # Verify TensorBoard event files were created
        event_files = list(tb_dir.rglob("events.out.tfevents.*"))
        assert len(event_files) > 0

    def test_baseline_produces_mlflow_run(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from inventory_lab.tracking.mlflow_tracker import MLflowTracker

        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")

        config = _load_cpu_experiment()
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

        result = _run_ss_monte_carlo(config)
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


class TestArtifactPropagation:
    """Artifacts are propagated via ``tracker.log_artifact`` while
    local-disk persistence is unchanged."""

    def test_save_results_logs_summary_artifact(self, tmp_path: Path) -> None:
        """``save_results`` logs ``summary.json`` to the tracker after writing."""
        from inventory_lab.evaluation.reporting import save_results

        config = _load_cpu_experiment()
        config.simulator.num_envs = 4
        config.simulator.episode_horizon = 10
        config.evaluation.num_episodes = 4
        config.evaluation.seeds = [42]

        result = _run_ss_monte_carlo(config)

        spy = _FakeTracker()
        run_dir = save_results(result, output_dir=tmp_path, tracker=spy)
        assert run_dir is not None
        summary_path = run_dir / "summary.json"
        assert summary_path.exists(), "local summary.json must be written"

        artifact_paths = [c[1][0] for c in spy.calls if c[0] == "log_artifact"]
        assert summary_path in artifact_paths

    def test_save_results_logs_manifest_artifact(self, tmp_path: Path) -> None:
        """``save_results`` logs ``manifest.json`` when a manifest is supplied."""
        from inventory_lab.evaluation.manifest import build_manifest
        from inventory_lab.evaluation.reporting import save_results

        config = _load_cpu_experiment()
        config.simulator.num_envs = 4
        config.simulator.episode_horizon = 10
        config.evaluation.num_episodes = 4
        config.evaluation.seeds = [42]

        result = _run_ss_monte_carlo(config)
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
        from inventory_lab.evaluation.reporting import save_results

        config = _load_cpu_experiment()
        config.simulator.num_envs = 4
        config.simulator.episode_horizon = 10
        config.evaluation.num_episodes = 4
        config.evaluation.seeds = [42]

        result = _run_ss_monte_carlo(config)
        run_dir = save_results(result, output_dir=tmp_path)
        assert run_dir is not None
        assert (run_dir / "summary.json").exists()


class TestReportingLogToTensorboard:
    """reporting.log_to_tensorboard uses TensorBoardTracker internally."""

    def test_log_to_tensorboard_creates_events(self, tmp_path: Path) -> None:
        from inventory_lab.evaluation.reporting import log_to_tensorboard

        config = _load_cpu_experiment()
        config.simulator.num_envs = 4
        config.simulator.episode_horizon = 10
        config.evaluation.num_episodes = 4
        config.evaluation.seeds = [42]

        result = _run_ss_monte_carlo(config)

        tb_dir = tmp_path / "tb_reporting"
        log_to_tensorboard(result, log_dir=tb_dir)

        event_files = list(tb_dir.rglob("events.out.tfevents.*"))
        assert len(event_files) > 0


# ---------------------------------------------------------------------------
# Model Registry
# ---------------------------------------------------------------------------


class TestModelRegistry:
    """``mlflow.pytorch.log_model`` tracker integration."""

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

# ---------------------------------------------------------------------------
# Sweeps and nested runs
# ---------------------------------------------------------------------------


class TestNestedRunTags:
    """Trackers accept nested-run tags without requiring sweep orchestration."""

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
