# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tracker protocol, CompositeTracker, and factory.

The ``Tracker`` protocol defines the interface that all tracking backends
must implement. ``CompositeTracker`` fans out calls to multiple backends.
``create_tracker`` builds the appropriate tracker from a ``TrackingConfig``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from inventory_lab.config.tracking import TrackingConfig

if TYPE_CHECKING:
    import torch.nn as nn

_log = logging.getLogger(__name__)


@runtime_checkable
class Tracker(Protocol):
    """Experiment tracking protocol.

    All backends (TensorBoard, MLflow, etc.) implement this interface.
    """

    def start_run(
        self,
        run_name: str | None = None,
        params: dict[str, Any] | None = None,
        log_dir: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> None:
        """Start a tracking run, optionally logging initial parameters.

        ``tags`` is forwarded to backends that support tagging (e.g.
        MLflow). Backends without a native tag concept (e.g. TensorBoard)
        accept the argument and ignore it. The reserved MLflow tag
        ``"mlflow.parentRunId"`` is honored to express parent/child run
        relationships across processes. The Ray Tune sweep orchestrator
        uses this so each trial appears as a nested run
        under a single parent sweep run.
        """
        ...

    def log_params(self, params: dict[str, Any]) -> None:
        """Log hyperparameters / config values."""
        ...

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log scalar metrics at an optional step."""
        ...

    def log_artifact(self, local_path: str | Path) -> None:
        """Log a file artifact (e.g. checkpoint, summary JSON)."""
        ...

    def log_model(
        self,
        model: nn.Module,
        artifact_path: str = "policy",
        extra_state: dict[str, Any] | None = None,
    ) -> None:
        """Log a PyTorch model so it is loadable as ``runs:/<id>/<artifact_path>``.

        Backends that have no native model-logging concept (e.g. TensorBoard)
        should treat this as a no-op. Optional ``extra_state`` is serialized
        via ``torch.save`` and attached alongside the model so callers can
        recover auxiliary objects (observation/reward normalizer state,
        action-decoder settings) that are not part of ``state_dict``.
        """
        ...

    def log_summary(self, summary: dict[str, dict[str, float]]) -> None:
        """Log an evaluation summary (metric → {stat → value})."""
        ...

    def end_run(self) -> None:
        """Finalize and close the tracking run."""
        ...


class CompositeTracker:
    """Fan-out tracker that delegates to multiple backends.

    If a backend raises an exception, it is logged as a warning and
    the remaining backends still receive the call.
    """

    def __init__(self, trackers: list[Tracker]) -> None:
        self._trackers = list(trackers)

    def start_run(
        self,
        run_name: str | None = None,
        params: dict[str, Any] | None = None,
        log_dir: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> None:
        for t in self._trackers:
            try:
                t.start_run(
                    run_name=run_name,
                    params=params,
                    log_dir=log_dir,
                    tags=tags,
                )
            except Exception:
                _log.warning("Tracker %s failed on start_run", type(t).__name__, exc_info=True)

    def log_params(self, params: dict[str, Any]) -> None:
        for t in self._trackers:
            try:
                t.log_params(params)
            except Exception:
                _log.warning("Tracker %s failed on log_params", type(t).__name__, exc_info=True)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        for t in self._trackers:
            try:
                t.log_metrics(metrics, step=step)
            except Exception:
                _log.warning("Tracker %s failed on log_metrics", type(t).__name__, exc_info=True)

    def log_artifact(self, local_path: str | Path) -> None:
        for t in self._trackers:
            try:
                t.log_artifact(local_path)
            except Exception:
                _log.warning("Tracker %s failed on log_artifact", type(t).__name__, exc_info=True)

    def log_model(
        self,
        model: nn.Module,
        artifact_path: str = "policy",
        extra_state: dict[str, Any] | None = None,
    ) -> None:
        for t in self._trackers:
            log_model = getattr(t, "log_model", None)
            if log_model is None:
                continue
            try:
                log_model(model, artifact_path=artifact_path, extra_state=extra_state)
            except Exception:
                _log.warning(
                    "Tracker %s failed on log_model",
                    type(t).__name__,
                    exc_info=True,
                )

    def log_summary(self, summary: dict[str, dict[str, float]]) -> None:
        for t in self._trackers:
            try:
                t.log_summary(summary)
            except Exception:
                _log.warning("Tracker %s failed on log_summary", type(t).__name__, exc_info=True)

    def end_run(self) -> None:
        for t in self._trackers:
            try:
                t.end_run()
            except Exception:
                _log.warning("Tracker %s failed on end_run", type(t).__name__, exc_info=True)

    @property
    def trackers(self) -> list[Tracker]:
        """Return the list of active backend trackers."""
        return list(self._trackers)


def create_tracker(config: TrackingConfig | None = None) -> CompositeTracker:
    """Build a CompositeTracker from a TrackingConfig.

    Parameters
    ----------
    config:
        Tracking configuration. If ``None``, returns a TensorBoard-only
        tracker with default settings (backward compatible).

    Returns
    -------
    CompositeTracker with the enabled backends.
    """
    if config is None:
        config = TrackingConfig()

    backends: list[Tracker] = []

    if config.tensorboard.enabled:
        from inventory_lab.tracking.tensorboard_tracker import TensorBoardTracker

        backends.append(TensorBoardTracker(config.tensorboard))
        _log.info("TensorBoard tracker enabled (log_dir=%s)", config.tensorboard.log_dir)

    if config.mlflow.enabled:
        try:
            from inventory_lab.tracking.mlflow_tracker import MLflowTracker

            mlflow_tracker = MLflowTracker(config.mlflow)
            backends.append(mlflow_tracker)
            _log.info(
                "MLflow tracker enabled (uri=%s, experiment=%s, artifact_location=%s)",
                mlflow_tracker.tracking_uri,
                config.mlflow.experiment_name,
                mlflow_tracker.artifact_location,
            )
        except ImportError:
            _log.warning(
                "MLflow tracking is enabled in config but the 'mlflow' package "
                "is not installed. Skipping MLflow backend. "
                "Install inventory-lab[mlflow] (package consumers), or run: "
                "uv sync --directory inventory-lab --extra mlflow"
            )

    return CompositeTracker(backends)


__all__ = ["CompositeTracker", "Tracker", "create_tracker"]
