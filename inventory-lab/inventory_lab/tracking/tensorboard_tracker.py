# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorBoard tracking backend.

Wraps ``torch.utils.tensorboard.SummaryWriter`` behind the ``Tracker``
protocol. Logs scalars, hparams, and evaluation summaries.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

# Import from the underlying writer module — torch's __init__ stubs don't
# explicitly re-export ``SummaryWriter`` (mypy attr-defined error otherwise).
from torch.utils.tensorboard.writer import SummaryWriter

from inventory_lab.config.tracking import TensorBoardConfig

_log = logging.getLogger(__name__)


class TensorBoardTracker:
    """TensorBoard implementation of the Tracker protocol."""

    def __init__(self, config: TensorBoardConfig) -> None:
        self._config = config
        self._log_dir = config.log_dir
        self._writer: SummaryWriter | None = None
        self._run_name: str | None = None
        self._params: dict[str, Any] = {}

    def start_run(
        self,
        run_name: str | None = None,
        params: dict[str, Any] | None = None,
        log_dir: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> None:
        # ``tags`` are MLflow-specific; TensorBoard has no native tag
        # concept. Accepted for protocol compatibility (CompositeTracker
        # fan-out) and intentionally ignored here.
        del tags
        if log_dir is not None:
            resolved_dir = log_dir
        elif run_name:
            resolved_dir = str(Path(self._log_dir) / run_name)
        else:
            resolved_dir = self._log_dir
        self._run_name = run_name
        self._writer = SummaryWriter(log_dir=resolved_dir)
        if params:
            self._params.update(params)
        _log.debug("TensorBoard run started: %s", resolved_dir)

    def log_params(self, params: dict[str, Any]) -> None:
        self._params.update(params)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        writer = self._ensure_writer()
        for key, value in metrics.items():
            writer.add_scalar(key, value, global_step=step)
        writer.flush()

    def log_artifact(self, local_path: str | Path) -> None:
        # TensorBoard doesn't have native artifact logging;
        # log the path as text for reference.
        writer = self._ensure_writer()
        writer.add_text("artifacts", str(local_path))
        writer.flush()

    def log_model(
        self,
        model: Any,
        artifact_path: str = "policy",
        extra_state: dict[str, Any] | None = None,
    ) -> None:
        # TensorBoard has no native model-logging concept; the registry
        # lives only in MLflow. Record the request as text for traceability
        # without attempting to serialize the model.
        writer = self._ensure_writer()
        writer.add_text(
            "model",
            f"log_model(artifact_path={artifact_path!r}, class={type(model).__name__})",
        )
        writer.flush()

    def log_summary(self, summary: dict[str, dict[str, float]]) -> None:
        writer = self._ensure_writer()
        for metric, stats in summary.items():
            if "value" in stats:
                writer.add_scalar(f"eval/{metric}", stats["value"])
            else:
                for stat_name, stat_value in stats.items():
                    writer.add_scalar(f"eval/{metric}/{stat_name}", stat_value)
        # Log hparams if we collected any
        if self._params:
            # Flatten params to scalar values for hparams logging
            flat_params = _flatten_params(self._params)
            flat_metrics = {}
            for metric, stats in summary.items():
                if "value" in stats:
                    flat_metrics[f"eval/{metric}"] = stats["value"]
                elif "mean" in stats:
                    flat_metrics[f"eval/{metric}/mean"] = stats["mean"]
            if flat_metrics:
                writer.add_hparams(flat_params, flat_metrics)
        writer.flush()

    def end_run(self) -> None:
        if self._writer is not None:
            self._writer.flush()
            self._writer.close()
            self._writer = None
            _log.debug("TensorBoard run ended")

    def _ensure_writer(self) -> SummaryWriter:
        if self._writer is None:
            self._writer = SummaryWriter(log_dir=self._log_dir)
        return self._writer


def _flatten_params(params: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested param dicts for TensorBoard hparams."""
    flat: dict[str, Any] = {}
    for key, value in params.items():
        full_key = f"{prefix}{key}" if not prefix else f"{prefix}/{key}"
        if isinstance(value, dict):
            flat.update(_flatten_params(value, full_key))
        elif isinstance(value, (int, float, str, bool)):
            flat[full_key] = value
        else:
            flat[full_key] = str(value)
    return flat


__all__ = ["TensorBoardTracker"]
