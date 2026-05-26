"""Experiment tracking configuration.

Defines backend selection and parameters for TensorBoard and MLflow.
TensorBoard is always available (already a dependency).
MLflow is opt-in; the tracker gracefully degrades if the package is missing.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class TensorBoardConfig(BaseModel):
    """TensorBoard backend settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    log_dir: str = "runs"


class MLflowConfig(BaseModel):
    """MLflow backend settings.

    MLflow is opt-in: if the ``mlflow`` package is not installed,
    the tracker logs a warning and skips MLflow logging.

    The ``tracking_uri`` and ``artifact_location`` fields are the YAML
    defaults; they are overridden at tracker construction by the
    ``MLFLOW_TRACKING_URI`` and ``MLFLOW_ARTIFACT_URI`` environment
    variables when those are set. This lets the same shipped config
    target a local file store on a developer laptop and a remote
    tracking server in CI / a shared deployment without a config edit.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # SQLite default: the file store (``./mlruns``) was deprecated by
    # MLflow in February 2026. Switching the default to a SQLAlchemy
    # URI silences the upstream FutureWarning and requires no extra
    # daemon (MLflow auto-creates ``mlflow.db`` in CWD on first use).
    tracking_uri: str = "sqlite:///mlflow.db"
    artifact_location: str | None = None
    experiment_name: str | None = None
    run_name: str | None = None
    tags: dict[str, str] = {}


class TrackingConfig(BaseModel):
    """Unified experiment tracking configuration.

    When ``None`` on ``ExperimentConfig``, defaults to TensorBoard-only
    (backward compatible).
    """

    model_config = ConfigDict(extra="forbid")

    tensorboard: TensorBoardConfig = TensorBoardConfig()
    mlflow: MLflowConfig = MLflowConfig()


__all__ = [
    "MLflowConfig",
    "TensorBoardConfig",
    "TrackingConfig",
]
