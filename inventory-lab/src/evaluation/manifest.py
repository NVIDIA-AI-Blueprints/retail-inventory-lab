# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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
import re
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from inventory_lab.config.evaluation import EvaluationProtocol
from inventory_lab.config.runtime import RuntimeConfig
from inventory_lab.config.scenario import ScenarioComponents, scenario_components_digest

_log = logging.getLogger(__name__)

EXECUTION_IDENTITY_SCHEMA_VERSION = 1
EXECUTION_IDENTITY_ALGORITHM = "sha256"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ExecutionIdentity:
    """Strict identity shared by one evaluation and all of its artifacts."""

    schema_version: int
    algorithm: str
    source_scenario_digest: str
    execution_digest: str

    def __post_init__(self) -> None:
        if self.schema_version != EXECUTION_IDENTITY_SCHEMA_VERSION:
            raise ValueError(
                "execution identity schema_version must be "
                f"{EXECUTION_IDENTITY_SCHEMA_VERSION}"
            )
        if self.algorithm != EXECUTION_IDENTITY_ALGORITHM:
            raise ValueError(
                f"execution identity algorithm must be {EXECUTION_IDENTITY_ALGORITHM!r}"
            )
        for name in ("source_scenario_digest", "execution_digest"):
            if not _SHA256_RE.fullmatch(getattr(self, name)):
                raise ValueError(f"execution identity {name} must be lowercase SHA-256")

    def to_dict(self) -> dict[str, Any]:
        """Return the exact schema-1 JSON object."""
        return asdict(self)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> ExecutionIdentity:
        """Validate and construct an identity without accepting extra fields."""
        expected = {
            "schema_version",
            "algorithm",
            "source_scenario_digest",
            "execution_digest",
        }
        if set(value) != expected:
            raise ValueError(f"execution identity must contain exactly {sorted(expected)!r}")
        if not isinstance(value["schema_version"], int) or isinstance(
            value["schema_version"], bool
        ):
            raise ValueError("execution identity schema_version must be an integer")
        if not all(
            isinstance(value[name], str)
            for name in ("algorithm", "source_scenario_digest", "execution_digest")
        ):
            raise ValueError("execution identity digest and algorithm values must be strings")
        return cls(**dict(value))


def completed_execution_identity(
    *, source_scenario_digest: str, execution_digest: str
) -> ExecutionIdentity:
    """Build the schema-1 identity for a successfully verified evaluation."""
    return ExecutionIdentity(
        schema_version=EXECUTION_IDENTITY_SCHEMA_VERSION,
        algorithm=EXECUTION_IDENTITY_ALGORITHM,
        source_scenario_digest=source_scenario_digest,
        execution_digest=execution_digest,
    )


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
    execution_identity: ExecutionIdentity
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
        data["execution_identity"] = ExecutionIdentity.from_mapping(
            data["execution_identity"]
        )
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


def build_scenario_manifest(
    *,
    scenario_components: ScenarioComponents,
    execution_identity: Mapping[str, Any] | ExecutionIdentity,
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
    identity = (
        execution_identity
        if isinstance(execution_identity, ExecutionIdentity)
        else ExecutionIdentity.from_mapping(execution_identity)
    )
    scenario = scenario_components.scenario
    if identity.source_scenario_digest != scenario.digest:
        raise ValueError("execution identity source digest does not match scenario components")
    if identity.execution_digest != scenario_components_digest(scenario_components):
        raise ValueError("execution identity digest does not match scenario components")
    name = scenario.reference.id or Path(scenario.reference.path or "scenario").name
    return ExperimentManifest(
        experiment_name=name,
        run_type="evaluate",
        execution_identity=identity,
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
    "EXECUTION_IDENTITY_ALGORITHM",
    "EXECUTION_IDENTITY_SCHEMA_VERSION",
    "ExecutionIdentity",
    "ExperimentManifest",
    "build_scenario_manifest",
    "completed_execution_identity",
]
