"""Experiment manifest for reproducibility.

An ``ExperimentManifest`` captures everything needed to reconstruct or
understand a completed experiment run: the full config snapshot, code
revision, runtime environment, seeds, device, wall-clock timestamps,
and pointers to tracking backends (MLflow run ID, TensorBoard log
directory, Ray Tune experiment ID).

The manifest is saved as ``manifest.json`` alongside other result
artifacts (``summary.json``, ``episodes.parquet``, etc.).
"""

from __future__ import annotations

import json
import logging
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from inventory_lab.config.evaluation import EvaluationProtocol
from inventory_lab.config.runtime import RuntimeConfig
from inventory_lab.config.scenario import LoadedScenario

_log = logging.getLogger(__name__)


@dataclass
class ExperimentManifest:
    """Immutable record of a completed experiment run.

    Attributes
    ----------
    experiment_name:
        Human-readable experiment name (from ``MetadataConfig.name``).
    run_type:
        One of ``"baseline"``, ``"train"``, ``"evaluate"``, ``"sweep"``.
    config_snapshot:
        Full experiment config serialized as a dict.
    git_sha:
        Git commit hash at run time, or ``"unknown"`` if not in a repo.
    git_dirty:
        Whether the working tree had uncommitted changes.
    seeds:
        All seeds used (master seed + per-episode seeds if applicable).
    device:
        PyTorch device string (e.g. ``"cuda:0"``, ``"cpu"``).
    python_version:
        Python interpreter version.
    platform_info:
        OS / architecture string.
    start_time:
        ISO-8601 UTC timestamp when the run began.
    end_time:
        ISO-8601 UTC timestamp when the run completed (set by ``finalize``).
    wall_clock_seconds:
        Elapsed wall time in seconds (set by ``finalize``).
    mlflow_run_id:
        MLflow run ID if MLflow tracking was active, else ``None``.
    mlflow_experiment_name:
        MLflow experiment name if MLflow tracking was active, else ``None``.
    tensorboard_log_dir:
        TensorBoard log directory path, or ``None``.
    ray_tune_experiment_id:
        Ray Tune experiment name/ID for sweep runs, or ``None``.
    ray_tune_trial_id:
        Ray Tune trial ID for individual sweep trials, or ``None``.
    extra:
        Arbitrary additional metadata (e.g. checkpoint path, sweep best config).
    """

    experiment_name: str
    run_type: str
    config_snapshot: dict[str, Any]
    git_sha: str = "unknown"
    git_dirty: bool = False
    seeds: list[int] = field(default_factory=list)
    device: str = "cpu"
    python_version: str = field(default_factory=platform.python_version)
    platform_info: str = field(default_factory=platform.platform)
    start_time: str = ""
    end_time: str = ""
    wall_clock_seconds: float = 0.0
    mlflow_run_id: str | None = None
    mlflow_experiment_name: str | None = None
    tensorboard_log_dir: str | None = None
    ray_tune_experiment_id: str | None = None
    ray_tune_trial_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def finalize(self, wall_clock_seconds: float | None = None) -> None:
        """Set end_time and wall_clock_seconds.

        If ``wall_clock_seconds`` is not provided, it is computed from
        ``start_time`` and the current UTC time.
        """
        now = datetime.now(UTC)
        self.end_time = now.isoformat()
        if wall_clock_seconds is not None:
            self.wall_clock_seconds = wall_clock_seconds
        elif self.start_time:
            start = datetime.fromisoformat(self.start_time)
            self.wall_clock_seconds = (now - start).total_seconds()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)

    def save(self, path: Path | str) -> Path:
        """Write manifest to a JSON file.

        Parameters
        ----------
        path:
            File path (must end in ``.json``) or directory. If a directory,
            writes ``manifest.json`` inside it.

        Returns
        -------
        The path to the written file.
        """
        path = Path(path)
        if path.is_dir():
            path = path / "manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
        _log.info("Manifest saved to %s", path)
        return path

    @classmethod
    def load(cls, path: Path | str) -> ExperimentManifest:
        """Load a manifest from a JSON file.

        Parameters
        ----------
        path:
            Path to ``manifest.json`` file or directory containing one.

        Returns
        -------
        Deserialized ExperimentManifest.
        """
        path = Path(path)
        if path.is_dir():
            path = path / "manifest.json"
        with path.open() as f:
            data = json.load(f)
        return cls(**data)


# ---------------------------------------------------------------------------
# Builder helpers
# ---------------------------------------------------------------------------


def _get_git_info() -> tuple[str, bool]:
    """Return (git_sha, git_dirty) for the current working directory."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown", False

    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = len(status) > 0
    except (subprocess.CalledProcessError, FileNotFoundError):
        dirty = False

    return sha, dirty


def _config_to_snapshot(config: Any) -> dict[str, Any]:
    """Serialize an ExperimentConfig to a JSON-safe dict."""
    if hasattr(config, "model_dump"):
        result: dict[str, Any] = config.model_dump(mode="json")
        return result
    # Fallback for non-Pydantic objects
    return {"repr": repr(config)}


def _extract_tracker_metadata(tracker: Any) -> dict[str, str | None]:
    """Extract MLflow run ID and TensorBoard log dir from a CompositeTracker.

    Returns a dict with keys ``mlflow_run_id``, ``mlflow_experiment_name``,
    and ``tensorboard_log_dir``.
    """
    result: dict[str, str | None] = {
        "mlflow_run_id": None,
        "mlflow_experiment_name": None,
        "tensorboard_log_dir": None,
    }

    backends = getattr(tracker, "trackers", [])
    for backend in backends:
        cls_name = type(backend).__name__

        if cls_name == "MLflowTracker":
            run = getattr(backend, "_run", None)
            if run is not None:
                info = getattr(run, "info", None)
                if info is not None:
                    result["mlflow_run_id"] = getattr(info, "run_id", None)
            cfg = getattr(backend, "_config", None)
            if cfg is not None:
                result["mlflow_experiment_name"] = getattr(cfg, "experiment_name", None)

        elif cls_name == "TensorBoardTracker":
            writer = getattr(backend, "_writer", None)
            if writer is not None:
                result["tensorboard_log_dir"] = getattr(writer, "log_dir", None)
            else:
                cfg = getattr(backend, "_config", None)
                if cfg is not None:
                    result["tensorboard_log_dir"] = getattr(cfg, "log_dir", None)

    return result


def build_manifest(
    config: Any,
    run_type: str,
    device: str = "cpu",
    tracker: Any | None = None,
    extra: dict[str, Any] | None = None,
) -> ExperimentManifest:
    """Build an ExperimentManifest from an ExperimentConfig and runtime state.

    This is the main entry point for creating manifests. Call it after
    ``tracker.start_run()`` so that MLflow run IDs are available.

    Parameters
    ----------
    config:
        :class:`~inventory_lab.config.experiment.ExperimentConfig`.
    run_type:
        One of ``"baseline"``, ``"train"``, ``"evaluate"``, ``"sweep"``.
    device:
        PyTorch device string.
    tracker:
        :class:`~inventory_lab.tracking.tracker.CompositeTracker` (optional).
    extra:
        Additional metadata to include in the manifest.

    Returns
    -------
    ExperimentManifest with start_time set. Call ``finalize()`` when the
    run completes.
    """
    git_sha, git_dirty = _get_git_info()
    config_snapshot = _config_to_snapshot(config)

    # Gather seeds
    seeds: list[int] = [config.metadata.seed]
    eval_seeds = getattr(config.evaluation, "seeds", None)
    if eval_seeds:
        seeds.extend(s for s in eval_seeds if s != config.metadata.seed)

    # Tracker metadata
    tracker_meta: dict[str, str | None] = {
        "mlflow_run_id": None,
        "mlflow_experiment_name": None,
        "tensorboard_log_dir": None,
    }
    if tracker is not None:
        tracker_meta = _extract_tracker_metadata(tracker)

    return ExperimentManifest(
        experiment_name=config.metadata.name,
        run_type=run_type,
        config_snapshot=config_snapshot,
        git_sha=git_sha,
        git_dirty=git_dirty,
        seeds=seeds,
        device=device,
        start_time=datetime.now(UTC).isoformat(),
        mlflow_run_id=tracker_meta["mlflow_run_id"],
        mlflow_experiment_name=tracker_meta["mlflow_experiment_name"],
        tensorboard_log_dir=tracker_meta["tensorboard_log_dir"],
        extra=extra or {},
    )


def build_scenario_manifest(
    *,
    scenario: LoadedScenario,
    runtime: RuntimeConfig,
    evaluation_protocol: EvaluationProtocol,
    base_seed: int,
    horizon: int,
    tracker: Any | None = None,
    extra: dict[str, Any] | None = None,
) -> ExperimentManifest:
    """Build a standalone evaluation manifest from the public model boundary."""
    evaluation_protocol.validate_for_execution(
        horizon=horizon, world_size=runtime.world_size
    )
    git_sha, git_dirty = _get_git_info()
    tracker_meta = _extract_tracker_metadata(tracker) if tracker is not None else {
        "mlflow_run_id": None,
        "mlflow_experiment_name": None,
        "tensorboard_log_dir": None,
    }
    name = scenario.reference.id or Path(scenario.reference.path or "scenario").name
    return ExperimentManifest(
        experiment_name=name,
        run_type="evaluate",
        config_snapshot={
            "scenario": {
                "reference": scenario.reference.model_dump(mode="json", exclude_none=True),
                "digest": scenario.digest,
            },
            "runtime": runtime.model_dump(mode="json"),
            "evaluation_protocol": evaluation_protocol.model_dump(mode="json"),
            "base_seed": base_seed,
            "horizon": horizon,
        },
        git_sha=git_sha,
        git_dirty=git_dirty,
        seeds=[base_seed, *[seed for seed in evaluation_protocol.episode_seeds if seed != base_seed]],
        device=runtime.device,
        start_time=datetime.now(UTC).isoformat(),
        mlflow_run_id=tracker_meta["mlflow_run_id"],
        mlflow_experiment_name=tracker_meta["mlflow_experiment_name"],
        tensorboard_log_dir=tracker_meta["tensorboard_log_dir"],
        extra=extra or {},
    )


__all__ = [
    "ExperimentManifest",
    "build_manifest",
    "build_scenario_manifest",
]
