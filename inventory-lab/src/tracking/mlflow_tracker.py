# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MLflow tracking backend.

Wraps the ``mlflow`` client behind the ``Tracker`` protocol.
This module imports ``mlflow`` at the top level — the factory in
``tracker.py`` catches ``ImportError`` so the rest of the system
works without MLflow installed.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlflow
import mlflow.pytorch

from inventory_lab.config.tracking import MLflowConfig

if TYPE_CHECKING:
    import torch.nn as nn

_log = logging.getLogger(__name__)

#: Environment variable that overrides ``MLflowConfig.tracking_uri`` at
#: tracker construction. Honored by the official MLflow client too.
ENV_TRACKING_URI = "MLFLOW_TRACKING_URI"

#: Environment variable that overrides ``MLflowConfig.artifact_location``
#: at tracker construction. Used as the ``artifact_location`` argument to
#: ``mlflow.create_experiment`` for new experiments. It does NOT migrate
#: an existing experiment's artifact root — MLflow pins that at creation.
ENV_ARTIFACT_URI = "MLFLOW_ARTIFACT_URI"

# Snapshot the env-var values at module import time. ``mlflow.set_tracking_uri``
# mutates ``os.environ[MLFLOW_TRACKING_URI]`` as a side effect, so reading
# the env var fresh on every ``MLflowTracker.__init__`` call would treat
# the previous tracker's URI as a user-set override and clobber the YAML
# default of subsequent trackers in the same process. Snapshotting once
# captures the user's actual override (set on the shell before launching
# training process and is immune to MLflow's own writes. Tests
# that need to simulate a user-set override should ``monkeypatch.setattr``
# these module attributes (see ``tests/regression/test_tracking.py``).
_INITIAL_TRACKING_URI: str | None = os.environ.get(ENV_TRACKING_URI) or None
_INITIAL_ARTIFACT_URI: str | None = os.environ.get(ENV_ARTIFACT_URI) or None


class MLflowTracker:
    """MLflow implementation of the Tracker protocol."""

    def __init__(self, config: MLflowConfig) -> None:
        self._config = config
        self._tracking_uri = _INITIAL_TRACKING_URI or config.tracking_uri
        self._artifact_location = _INITIAL_ARTIFACT_URI or config.artifact_location
        mlflow.set_tracking_uri(self._tracking_uri)
        if config.experiment_name:
            if self._artifact_location:
                existing = mlflow.get_experiment_by_name(config.experiment_name)
                if existing is None:
                    mlflow.create_experiment(
                        config.experiment_name,
                        artifact_location=self._artifact_location,
                    )
            mlflow.set_experiment(config.experiment_name)
        self._run: mlflow.ActiveRun | None = None

    @property
    def tracking_uri(self) -> str:
        """Resolved tracking URI (env-var override applied)."""
        return self._tracking_uri

    @property
    def artifact_location(self) -> str | None:
        """Resolved artifact location (env-var override applied)."""
        return self._artifact_location

    def start_run(
        self,
        run_name: str | None = None,
        params: dict[str, Any] | None = None,
        log_dir: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> None:
        name = run_name or self._config.run_name
        merged_tags: dict[str, str] = dict(self._config.tags or {})
        if tags:
            merged_tags.update(tags)
        self._run = mlflow.start_run(
            run_name=name,
            tags=merged_tags or None,
        )
        if params:
            self.log_params(params)
        _log.debug("MLflow run started: %s", self._run.info.run_id)

    @property
    def active_run_id(self) -> str | None:
        """Return the active MLflow run id, or ``None`` if no run is active.

        Used by the sweep orchestrator to capture a parent run id and
        propagate it as ``mlflow.parentRunId`` to child trial runs running
        in separate Ray worker processes.
        """
        if self._run is None:
            return None
        # mlflow's stubs return Any from RunInfo.run_id; the runtime value
        # is always a str.
        run_id: str = self._run.info.run_id
        return run_id

    def log_params(self, params: dict[str, Any]) -> None:
        flat = _flatten_params(params)
        mlflow.log_params(flat)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, local_path: str | Path) -> None:
        mlflow.log_artifact(str(local_path))

    def log_model(
        self,
        model: nn.Module,
        artifact_path: str = "policy",
        extra_state: dict[str, Any] | None = None,
    ) -> None:
        """Log ``model`` so it is loadable as ``runs:/<id>/<artifact_path>``.

        The raw checkpoint is still propagated separately by
        :meth:`log_artifact`; ``log_model`` adds an MLflow PyFunc-flavored
        package suitable for the Model Registry and ``mlflow.pytorch.load_model``.

        ``extra_state`` is serialized to ``policy_state.pt`` and attached
        via ``extra_files`` so observation/reward normalizer state and
        other non-``state_dict`` metadata travel with the registered
        model. Loaders should resolve the model dir via
        ``mlflow.artifacts.download_artifacts`` and read the sibling file.
        """
        import torch

        # ``serialization_format="pt2"`` (the Registry-friendly traced-graph
        # format) requires an ``input_example`` so MLflow can virtually run
        # ``model.forward`` to capture the graph. Synthesize a zero tensor
        # of shape ``(1, obs_dim)`` on the model's device. If the model
        # does not expose ``obs_dim`` we cannot trace, so fall back to the
        # default cloudpickle serialization which has no example requirement.
        obs_dim = getattr(model, "obs_dim", None)
        log_kwargs: dict[str, Any] = {
            "pytorch_model": model,
            "name": artifact_path,
        }
        if obs_dim is not None:
            import numpy as np
            from mlflow.models import ModelSignature
            from mlflow.types.schema import Schema, TensorSpec

            try:
                example_device = next(model.parameters()).device
            except StopIteration:
                example_device = torch.device("cpu")
            log_kwargs["serialization_format"] = "pt2"
            # Use batch size 2 (not 1) so ``torch.export``'s shape env keeps
            # the batch dimension dynamic. With batch=1 the exporter infers
            # the dim must be constant 1 and raises ConstraintViolationError
            # against the ``(-1, obs_dim)`` TensorSpec we declare below.
            log_kwargs["input_example"] = torch.zeros(
                2,
                int(obs_dim),
                dtype=torch.float32,
                device=example_device,
            )
            # ``pt2`` additionally requires the input signature to be a
            # ``TensorSpec`` (MLflow's auto-inferred schema from a torch
            # tensor example otherwise falls back to ``ColSpec`` and trips
            # the ``signature.inputs.is_tensor_spec()`` guard inside
            # ``mlflow.pytorch.save_model``). Specify it explicitly.
            log_kwargs["signature"] = ModelSignature(
                inputs=Schema(
                    [TensorSpec(np.dtype(np.float32), (-1, int(obs_dim)))],
                ),
            )

        if extra_state is None:
            mlflow.pytorch.log_model(**log_kwargs)
            return

        with tempfile.TemporaryDirectory(prefix="il_log_model_") as tmpdir:
            extra_path = Path(tmpdir) / "policy_state.pt"
            torch.save(extra_state, extra_path)
            mlflow.pytorch.log_model(
                **log_kwargs,
                extra_files=[str(extra_path)],
            )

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
