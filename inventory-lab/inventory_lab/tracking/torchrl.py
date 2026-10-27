# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TorchRL logger helpers for examples that use TorchRL Trainer directly."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, cast

import torch
from torchrl.record.loggers import Logger, MLFlowLogger, TensorboardLogger

from inventory_lab.config.tracking import TrackingConfig

_log = logging.getLogger(__name__)


class MultiLogger:
    """Broadcast TorchRL logger calls to multiple logger backends."""

    def __init__(self, loggers: Sequence[Logger]) -> None:
        self.loggers = list(loggers)
        if not self.loggers:
            raise ValueError("MultiLogger requires at least one logger.")

    def log_scalar(self, name: str, value: float, step: int | None = None) -> None:
        for logger in self.loggers:
            logger.log_scalar(name, value, step=step)

    def log_metrics(
        self,
        metrics: dict[str, Any],
        step: int | None = None,
        *,
        keys_sep: str = "/",
    ) -> dict[str, Any]:
        result: dict[str, Any] | None = None
        for logger in self.loggers:
            logged = logger.log_metrics(metrics, step=step, keys_sep=keys_sep)
            if isinstance(logged, dict):
                result = logged
        return metrics if result is None else result

    def log_hparams(self, cfg: dict[str, Any]) -> None:
        for logger in self.loggers:
            logger.log_hparams(cfg)

    def log_video(
        self,
        name: str,
        video: torch.Tensor,
        step: int | None = None,
        **kwargs: Any,
    ) -> None:
        for logger in self.loggers:
            logger.log_video(name, video, step=step, **kwargs)

    def log_histogram(self, name: str, values: torch.Tensor, **kwargs: Any) -> None:
        for logger in self.loggers:
            logger.log_histogram(name, values, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.loggers[0], name)

    def __repr__(self) -> str:
        return f"MultiLogger(loggers={self.loggers!r})"


def create_torchrl_logger(
    *,
    config: TrackingConfig,
    run_name: str,
    log_dir: str | None = None,
    rank: int = 0,
) -> Logger | None:
    """Create the TorchRL logger requested by the tracking config."""
    if rank != 0:
        return None

    loggers: list[Logger] = []
    if config.mlflow.enabled:
        try:
            loggers.append(
                MLFlowLogger(
                    exp_name=config.mlflow.experiment_name or run_name,
                    tracking_uri=config.mlflow.tracking_uri,
                    tags=config.mlflow.tags or None,
                )
            )
        except ImportError:
            _log.warning("MLflow is enabled but unavailable; falling back if possible.")

    if config.tensorboard.enabled:
        loggers.append(
            TensorboardLogger(
                exp_name=run_name,
                log_dir=log_dir or config.tensorboard.log_dir,
            )
        )

    if not loggers:
        return None
    if len(loggers) == 1:
        return loggers[0]
    return cast(Logger, MultiLogger(loggers))


__all__ = ["MultiLogger", "create_torchrl_logger"]
