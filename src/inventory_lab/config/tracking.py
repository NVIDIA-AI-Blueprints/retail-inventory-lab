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
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    tracking_uri: str = "mlruns"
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
