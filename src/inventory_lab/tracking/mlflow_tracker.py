"""MLflow tracking backend.

Wraps the ``mlflow`` client behind the ``Tracker`` protocol.
This module imports ``mlflow`` at the top level — the factory in
``tracker.py`` catches ``ImportError`` so the rest of the system
works without MLflow installed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import mlflow

from inventory_lab.config.tracking import MLflowConfig

_log = logging.getLogger(__name__)


class MLflowTracker:
    """MLflow implementation of the Tracker protocol."""

    def __init__(self, config: MLflowConfig) -> None:
        self._config = config
        mlflow.set_tracking_uri(config.tracking_uri)
        if config.experiment_name:
            mlflow.set_experiment(config.experiment_name)
        self._run: mlflow.ActiveRun | None = None

    def start_run(
        self,
        run_name: str | None = None,
        params: dict[str, Any] | None = None,
        log_dir: str | None = None,
    ) -> None:
        name = run_name or self._config.run_name
        tags = dict(self._config.tags) if self._config.tags else None
        self._run = mlflow.start_run(run_name=name, tags=tags)
        if params:
            self.log_params(params)
        _log.debug("MLflow run started: %s", self._run.info.run_id)

    def log_params(self, params: dict[str, Any]) -> None:
        flat = _flatten_params(params)
        mlflow.log_params(flat)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, local_path: str | Path) -> None:
        mlflow.log_artifact(str(local_path))

    def log_summary(self, summary: dict[str, dict[str, float]]) -> None:
        flat_metrics: dict[str, float] = {}
        for metric, stats in summary.items():
            if "value" in stats:
                flat_metrics[f"eval_{metric}"] = stats["value"]
            else:
                for stat_name, stat_value in stats.items():
                    flat_metrics[f"eval_{metric}_{stat_name}"] = stat_value
        mlflow.log_metrics(flat_metrics)

    def end_run(self) -> None:
        if self._run is not None:
            mlflow.end_run()
            _log.debug("MLflow run ended")
            self._run = None


def _flatten_params(params: dict[str, Any], prefix: str = "") -> dict[str, str]:
    """Flatten nested param dicts to dot-delimited string values for MLflow."""
    flat: dict[str, str] = {}
    for key, value in params.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(_flatten_params(value, full_key))
        else:
            flat[full_key] = str(value)
    return flat


__all__ = ["MLflowTracker"]
