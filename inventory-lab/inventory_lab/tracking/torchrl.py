# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TorchRL TensorBoard logger helper for training examples."""

from __future__ import annotations

from torchrl.record.loggers import Logger, TensorboardLogger

from inventory_lab.config.tracking import TrackingConfig


def create_torchrl_logger(
    *,
    config: TrackingConfig,
    run_name: str,
    log_dir: str | None = None,
    rank: int = 0,
) -> Logger | None:
    """Create a TensorBoard logger on rank zero when tracking is enabled."""
    if rank != 0 or not config.tensorboard.enabled:
        return None

    return TensorboardLogger(
        exp_name=run_name,
        log_dir=log_dir or config.tensorboard.log_dir,
    )


__all__ = ["create_torchrl_logger"]
