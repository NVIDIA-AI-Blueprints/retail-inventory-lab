"""Tests for experiment manifests.

Covers:
- ExperimentManifest: creation, finalization, serialization, round-trip
- build_manifest: config snapshot, git info, tracker metadata extraction
- save_results integration: manifest.json written alongside summary.json
- Manifest loading from disk
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from inventory_lab.evaluation.manifest import (
    ExperimentManifest,
    _config_to_snapshot,
    _extract_tracker_metadata,
    _get_git_info,
    build_manifest,
)

# ---------------------------------------------------------------------------
# ExperimentManifest dataclass
# ---------------------------------------------------------------------------


class TestExperimentManifest:
    """Core dataclass behavior."""

    def test_create_minimal(self) -> None:
        m = ExperimentManifest(
            experiment_name="test_exp",
            run_type="baseline",
            config_snapshot={"metadata": {"name": "test_exp"}},
        )
        assert m.experiment_name == "test_exp"
        assert m.run_type == "baseline"
        assert m.git_sha == "unknown"
        assert m.git_dirty is False
        assert m.seeds == []
        assert m.device == "cpu"
        assert m.mlflow_run_id is None
        assert m.tensorboard_log_dir is None
        assert m.ray_tune_experiment_id is None
        assert m.extra == {}

    def test_finalize_sets_end_time(self) -> None:
        m = ExperimentManifest(
            experiment_name="test",
            run_type="train",
            config_snapshot={},
            start_time="2026-01-01T00:00:00+00:00",
        )
        m.finalize(wall_clock_seconds=42.5)
        assert m.end_time != ""
        assert m.wall_clock_seconds == 42.5

    def test_finalize_computes_wall_clock(self) -> None:
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc)
        m = ExperimentManifest(
            experiment_name="test",
            run_type="evaluate",
            config_snapshot={},
            start_time=now.isoformat(),
        )
        time.sleep(0.01)
        m.finalize()
        assert m.wall_clock_seconds >= 0.0
        assert m.end_time != ""

    def test_to_dict(self) -> None:
        m = ExperimentManifest(
            experiment_name="test",
            run_type="baseline",
            config_snapshot={"key": "value"},
            seeds=[42, 43],
            extra={"checkpoint": "/path/to/ckpt"},
        )
        d = m.to_dict()
        assert isinstance(d, dict)
        assert d["experiment_name"] == "test"
        assert d["run_type"] == "baseline"
        assert d["config_snapshot"] == {"key": "value"}
        assert d["seeds"] == [42, 43]
        assert d["extra"]["checkpoint"] == "/path/to/ckpt"

    def test_save_and_load_round_trip(self, tmp_path: Path) -> None:
        m = ExperimentManifest(
            experiment_name="round_trip",
            run_type="train",
            config_snapshot={"metadata": {"seed": 42}},
            git_sha="abc123",
            git_dirty=True,
            seeds=[42, 100, 200],
            device="cuda:0",
            start_time="2026-01-01T00:00:00+00:00",
            end_time="2026-01-01T01:00:00+00:00",
            wall_clock_seconds=3600.0,
            mlflow_run_id="run_123",
            mlflow_experiment_name="my_experiment",
            tensorboard_log_dir="/tmp/runs/train_test",
            extra={"total_updates": 100},
        )
        saved_path = m.save(tmp_path)
        assert saved_path == tmp_path / "manifest.json"
        assert saved_path.exists()

        loaded = ExperimentManifest.load(tmp_path)
        assert loaded.experiment_name == "round_trip"
        assert loaded.run_type == "train"
        assert loaded.git_sha == "abc123"
        assert loaded.git_dirty is True
        assert loaded.seeds == [42, 100, 200]
        assert loaded.device == "cuda:0"
        assert loaded.mlflow_run_id == "run_123"
        assert loaded.mlflow_experiment_name == "my_experiment"
        assert loaded.tensorboard_log_dir == "/tmp/runs/train_test"
        assert loaded.wall_clock_seconds == 3600.0
        assert loaded.extra["total_updates"] == 100

    def test_save_to_explicit_file(self, tmp_path: Path) -> None:
        m = ExperimentManifest(
            experiment_name="test",
            run_type="baseline",
            config_snapshot={},
        )
        explicit = tmp_path / "custom_manifest.json"
        result = m.save(explicit)
        assert result == explicit
        assert explicit.exists()

    def test_save_creates_parent_dirs(self, tmp_path: Path) -> None:
        m = ExperimentManifest(
            experiment_name="test",
            run_type="baseline",
            config_snapshot={},
        )
        nested = tmp_path / "a" / "b" / "c" / "manifest.json"
        result = m.save(nested)
        assert result == nested
        assert result.exists()

    def test_load_from_file_path(self, tmp_path: Path) -> None:
        m = ExperimentManifest(
            experiment_name="direct",
            run_type="evaluate",
            config_snapshot={"x": 1},
        )
        path = m.save(tmp_path / "manifest.json")
        loaded = ExperimentManifest.load(path)
        assert loaded.experiment_name == "direct"

    def test_save_json_is_valid(self, tmp_path: Path) -> None:
        m = ExperimentManifest(
            experiment_name="json_check",
            run_type="baseline",
            config_snapshot={"nested": {"list": [1, 2, 3]}},
        )
        path = m.save(tmp_path)
        with open(path) as f:
            data = json.load(f)
        assert data["experiment_name"] == "json_check"
        assert data["config_snapshot"]["nested"]["list"] == [1, 2, 3]


# ---------------------------------------------------------------------------
# Git info helper
# ---------------------------------------------------------------------------


class TestGetGitInfo:
    """Git SHA and dirty-flag detection."""

    def test_returns_sha_and_dirty(self) -> None:
        sha, dirty = _get_git_info()
        # We're in a git repo, so sha should be a hex string
        assert len(sha) == 40
        assert all(c in "0123456789abcdef" for c in sha)
        assert isinstance(dirty, bool)

    def test_fallback_on_error(self) -> None:
        with patch(
            "inventory_lab.evaluation.manifest.subprocess.check_output",
            side_effect=FileNotFoundError,
        ):
            sha, dirty = _get_git_info()
            assert sha == "unknown"
            assert dirty is False


# ---------------------------------------------------------------------------
# Config snapshot
# ---------------------------------------------------------------------------


class TestConfigToSnapshot:
    """Config serialization to dict."""

    def test_pydantic_model(self) -> None:
        from pydantic import BaseModel

        class DummyConfig(BaseModel):
            name: str = "test"
            value: int = 42

        snapshot = _config_to_snapshot(DummyConfig())
        assert snapshot["name"] == "test"
        assert snapshot["value"] == 42

    def test_non_pydantic_fallback(self) -> None:
        snapshot = _config_to_snapshot({"key": "value"})
        assert "repr" in snapshot


# ---------------------------------------------------------------------------
# Tracker metadata extraction
# ---------------------------------------------------------------------------


class TestExtractTrackerMetadata:
    """Extract MLflow run ID and TensorBoard log dir from CompositeTracker."""

    def test_no_trackers(self) -> None:
        tracker = MagicMock()
        tracker.trackers = []
        meta = _extract_tracker_metadata(tracker)
        assert meta["mlflow_run_id"] is None
        assert meta["tensorboard_log_dir"] is None

    def test_mlflow_tracker(self) -> None:
        mlflow_backend = MagicMock()
        type(mlflow_backend).__name__ = "MLflowTracker"
        mlflow_backend._run = MagicMock()
        mlflow_backend._run.info.run_id = "abc-run-123"
        mlflow_backend._config = MagicMock()
        mlflow_backend._config.experiment_name = "my_exp"

        tracker = MagicMock()
        tracker.trackers = [mlflow_backend]
        meta = _extract_tracker_metadata(tracker)
        assert meta["mlflow_run_id"] == "abc-run-123"
        assert meta["mlflow_experiment_name"] == "my_exp"

    def test_tensorboard_tracker_with_writer(self) -> None:
        tb_backend = MagicMock()
        type(tb_backend).__name__ = "TensorBoardTracker"
        tb_backend._writer = MagicMock()
        tb_backend._writer.log_dir = "/tmp/runs/test"

        tracker = MagicMock()
        tracker.trackers = [tb_backend]
        meta = _extract_tracker_metadata(tracker)
        assert meta["tensorboard_log_dir"] == "/tmp/runs/test"

    def test_tensorboard_tracker_without_writer(self) -> None:
        tb_backend = MagicMock()
        type(tb_backend).__name__ = "TensorBoardTracker"
        tb_backend._writer = None
        tb_backend._config = MagicMock()
        tb_backend._config.log_dir = "/tmp/runs/fallback"

        tracker = MagicMock()
        tracker.trackers = [tb_backend]
        meta = _extract_tracker_metadata(tracker)
        assert meta["tensorboard_log_dir"] == "/tmp/runs/fallback"

    def test_both_trackers(self) -> None:
        mlflow_backend = MagicMock()
        type(mlflow_backend).__name__ = "MLflowTracker"
        mlflow_backend._run = MagicMock()
        mlflow_backend._run.info.run_id = "run-xyz"
        mlflow_backend._config = MagicMock()
        mlflow_backend._config.experiment_name = "exp_1"

        tb_backend = MagicMock()
        type(tb_backend).__name__ = "TensorBoardTracker"
        tb_backend._writer = MagicMock()
        tb_backend._writer.log_dir = "/tmp/tb"

        tracker = MagicMock()
        tracker.trackers = [tb_backend, mlflow_backend]
        meta = _extract_tracker_metadata(tracker)
        assert meta["mlflow_run_id"] == "run-xyz"
        assert meta["tensorboard_log_dir"] == "/tmp/tb"


# ---------------------------------------------------------------------------
# build_manifest
# ---------------------------------------------------------------------------


class TestBuildManifest:
    """End-to-end manifest builder."""

    @pytest.fixture()
    def mock_config(self) -> MagicMock:
        config = MagicMock()
        config.metadata.name = "test_experiment"
        config.metadata.seed = 42
        config.evaluation.seeds = [42, 100, 200]
        config.simulator.device = "cpu"
        config.model_dump.return_value = {"metadata": {"name": "test_experiment", "seed": 42}}
        return config

    def test_basic_build(self, mock_config: MagicMock) -> None:
        m = build_manifest(mock_config, run_type="baseline", device="cpu")
        assert m.experiment_name == "test_experiment"
        assert m.run_type == "baseline"
        assert m.device == "cpu"
        assert 42 in m.seeds
        assert 100 in m.seeds
        assert 200 in m.seeds
        assert m.start_time != ""
        assert m.end_time == ""
        assert m.mlflow_run_id is None

    def test_with_tracker(self, mock_config: MagicMock) -> None:
        mlflow_backend = MagicMock()
        type(mlflow_backend).__name__ = "MLflowTracker"
        mlflow_backend._run = MagicMock()
        mlflow_backend._run.info.run_id = "mlflow-run-42"
        mlflow_backend._config = MagicMock()
        mlflow_backend._config.experiment_name = "my_mlflow_exp"

        tracker = MagicMock()
        tracker.trackers = [mlflow_backend]

        m = build_manifest(
            mock_config,
            run_type="train",
            device="cuda:0",
            tracker=tracker,
        )
        assert m.mlflow_run_id == "mlflow-run-42"
        assert m.mlflow_experiment_name == "my_mlflow_exp"
        assert m.device == "cuda:0"

    def test_with_extra(self, mock_config: MagicMock) -> None:
        m = build_manifest(
            mock_config,
            run_type="evaluate",
            extra={"checkpoint": "/path/to/ckpt.pt"},
        )
        assert m.extra["checkpoint"] == "/path/to/ckpt.pt"

    def test_seeds_deduplication(self, mock_config: MagicMock) -> None:
        # Master seed is already in evaluation seeds
        mock_config.evaluation.seeds = [42, 42, 100]
        m = build_manifest(mock_config, run_type="baseline")
        # Master seed appears once, then only non-duplicate eval seeds
        assert m.seeds == [42, 100]

    def test_no_eval_seeds(self, mock_config: MagicMock) -> None:
        mock_config.evaluation.seeds = None
        m = build_manifest(mock_config, run_type="baseline")
        assert m.seeds == [42]


# ---------------------------------------------------------------------------
# Integration with save_results
# ---------------------------------------------------------------------------


class TestSaveResultsManifestIntegration:
    """Manifest is saved alongside results when provided."""

    def test_manifest_saved_in_results_dir(self, tmp_path: Path) -> None:
        from inventory_lab.evaluation.reporting import save_results

        # Build a minimal mock MonteCarloResult
        result = MagicMock()
        result.config.metadata.name = "integration_test"
        result.config.evaluation.output_dir = None
        result.metadata = {"num_episodes": 10, "num_seeds": 1}
        result.wall_clock_seconds = 1.5
        result.summary = {"total_cost": {"mean": 100.0, "std": 10.0}}
        result.episode_records = [{"episode_id": 0, "total_cost": 100.0}]
        result.node_sku_records = []
        result.rollout_results = []

        manifest = ExperimentManifest(
            experiment_name="integration_test",
            run_type="baseline",
            config_snapshot={"test": True},
            start_time="2026-01-01T00:00:00+00:00",
        )
        manifest.finalize(wall_clock_seconds=1.5)

        run_dir = save_results(result, output_dir=tmp_path, manifest=manifest)
        assert run_dir is not None
        manifest_path = run_dir / "manifest.json"
        assert manifest_path.exists()

        loaded = ExperimentManifest.load(manifest_path)
        assert loaded.experiment_name == "integration_test"
        assert loaded.run_type == "baseline"

    def test_no_manifest_no_error(self, tmp_path: Path) -> None:
        from inventory_lab.evaluation.reporting import save_results

        result = MagicMock()
        result.config.metadata.name = "no_manifest"
        result.config.evaluation.output_dir = None
        result.metadata = {"num_episodes": 1, "num_seeds": 1}
        result.wall_clock_seconds = 0.5
        result.summary = {"total_cost": {"mean": 50.0}}
        result.episode_records = [{"episode_id": 0, "total_cost": 50.0}]
        result.node_sku_records = []
        result.rollout_results = []

        run_dir = save_results(result, output_dir=tmp_path)
        assert run_dir is not None
        assert not (run_dir / "manifest.json").exists()


# ---------------------------------------------------------------------------
# Sweep manifest fields
# ---------------------------------------------------------------------------


class TestSweepManifestFields:
    """Verify sweep-specific manifest fields."""

    def test_ray_tune_fields(self) -> None:
        m = ExperimentManifest(
            experiment_name="sweep_test",
            run_type="sweep",
            config_snapshot={},
            ray_tune_experiment_id="sweep_exp_001",
            ray_tune_trial_id="trial_00003",
            extra={
                "best_config": {"lr": 0.001},
                "best_metric": 42.0,
                "num_trials": 10,
            },
        )
        assert m.ray_tune_experiment_id == "sweep_exp_001"
        assert m.ray_tune_trial_id == "trial_00003"
        assert m.extra["best_config"]["lr"] == 0.001
        assert m.extra["num_trials"] == 10

    def test_sweep_round_trip(self, tmp_path: Path) -> None:
        m = ExperimentManifest(
            experiment_name="sweep_rt",
            run_type="sweep",
            config_snapshot={"tuning": {"num_samples": 10}},
            ray_tune_experiment_id="exp_42",
            ray_tune_trial_id="trial_7",
        )
        m.save(tmp_path)
        loaded = ExperimentManifest.load(tmp_path)
        assert loaded.ray_tune_experiment_id == "exp_42"
        assert loaded.ray_tune_trial_id == "trial_7"
