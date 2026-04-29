"""Sweep orchestrator for Ray Tune hyperparameter optimization.

Provides ``run_sweep()`` which:
1. Loads and validates the sweep config
2. Builds the Ray Tune search space from YAML definitions
3. Configures the scheduler (ASHA or PBT)
4. Launches trials wrapping the PPO training loop
5. Saves the best trial config and checkpoint

``ray[tune]`` is required at runtime. A clear error is raised if missing.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Force pure-Python protobuf to avoid incompatibility with older compiled
# protobuf extensions that can be left behind by mixed environment installs.
# Those extensions may expose FieldDescriptor objects without attributes like
# ``is_repeated`` that Ray's result serialisation requires.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
# Ray 2.49.x emits migration notices for the still-supported Ray Train +
# Ray Tune integration used by DDP-per-trial sweeps. Keep test and CLI output
# focused on actionable warnings until this repo moves to Ray's next Tune API.
os.environ.setdefault("RAY_TRAIN_ENABLE_V2_MIGRATION_WARNINGS", "0")

from inventory_lab.config.tuning import TuningConfig

logger = logging.getLogger(__name__)


@dataclass
class SweepResult:
    """Results from a completed hyperparameter sweep."""

    best_config: dict[str, Any] = field(default_factory=dict)
    best_metric: float = 0.0
    best_checkpoint_path: str | None = None
    num_trials: int = 0
    experiment_dir: str = ""


def load_tuning_config(path: Path | str) -> TuningConfig:
    """Load and validate a tuning config from a YAML file.

    Parameters
    ----------
    path:
        Path to the sweep YAML file.

    Returns
    -------
    Validated TuningConfig.
    """
    import yaml

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Sweep config not found: {path}")

    with path.open() as f:
        raw = yaml.safe_load(f)

    return TuningConfig(**raw)


def _build_scheduler(config: TuningConfig) -> Any:
    """Build a Ray Tune scheduler from the tuning config."""
    sched = config.scheduler

    if sched.name == "asha":
        from ray.tune.schedulers import ASHAScheduler

        return ASHAScheduler(
            metric=config.metric,
            mode=config.mode,
            max_t=sched.max_t,
            grace_period=sched.grace_period,
            reduction_factor=sched.reduction_factor,
            brackets=sched.brackets,
        )
    elif sched.name == "pbt":
        from ray.tune.schedulers import PopulationBasedTraining

        mutations = sched.hyperparam_mutations or {}
        return PopulationBasedTraining(
            metric=config.metric,
            mode=config.mode,
            perturbation_interval=sched.perturbation_interval,
            hyperparam_mutations=mutations,
        )
    else:
        raise ValueError(f"Unknown scheduler: {sched.name}")


def _fit_with_pg_workaround(tuner: Any) -> Any:
    """Run ``tuner.fit()`` with a workaround for a Ray 2.49.x bug.

    Ray 2.49.x has a known issue where placement-group cleanup raises
    ``KeyError`` after all trials complete successfully.  This patches
    the faulty ``cancel_resource_request`` to tolerate missing keys.
    """
    try:
        from ray.air.execution.resources.placement_group import (
            PlacementGroupResourceManager,
        )

        _orig = PlacementGroupResourceManager.cancel_resource_request

        def _safe_cancel(self: Any, resource_request: Any) -> None:
            try:
                _orig(self, resource_request)
            except KeyError:
                logger.debug(
                    "Suppressed KeyError in PlacementGroup cleanup (known Ray 2.49.x bug)."
                )

        PlacementGroupResourceManager.cancel_resource_request = _safe_cancel  # type: ignore[method-assign]
        try:
            return tuner.fit()
        finally:
            PlacementGroupResourceManager.cancel_resource_request = _orig  # type: ignore[method-assign]
    except ImportError:
        # If the internal module path changes, fall back to unpatched fit
        return tuner.fit()


def _resolve_max_concurrent_trials(
    config: TuningConfig,
    *,
    cluster_gpus: int | float | None,
) -> int | None:
    """Resolve Tune concurrency for single- or multi-GPU trials."""
    if config.gpus_per_trial <= 1:
        return config.max_concurrent_trials

    if cluster_gpus is None:
        raise ValueError("cluster_gpus is required when gpus_per_trial > 1")
    available_gpus = int(cluster_gpus)
    if available_gpus < config.gpus_per_trial:
        raise ValueError(
            "gpus_per_trial requires more GPUs than the Ray cluster exposes "
            f"(gpus_per_trial={config.gpus_per_trial}, available_gpus={available_gpus})."
        )

    computed = max(available_gpus // config.gpus_per_trial, 1)
    if config.max_concurrent_trials is None:
        return computed
    return min(config.max_concurrent_trials, computed)


def _extract_best_config(best_result: Any) -> dict[str, Any]:
    """Return public hyperparameters from a Tune result config."""
    raw_config = best_result.config or {}
    if isinstance(raw_config.get("train_loop_config"), dict):
        raw_config = raw_config["train_loop_config"]
    return {k: v for k, v in raw_config.items() if not k.startswith("_")}


def run_sweep(
    sweep_yaml: Path | str,
    output_dir: str | None = None,
    fixed_overrides: dict[str, Any] | None = None,
) -> SweepResult:
    """Run a hyperparameter sweep using Ray Tune.

    Parameters
    ----------
    sweep_yaml:
        Path to the sweep config YAML file.
    output_dir:
        Override for the output directory (default from config).
    fixed_overrides:
        Dotted-path config overrides applied to every trial (not part of
        the search space). Useful for forcing tiny configs in tests.

    Returns
    -------
    SweepResult with best trial info.

    Raises
    ------
    ImportError
        If ``ray[tune]`` is not installed.
    """
    try:
        import ray
        from ray import tune
    except ImportError as exc:
        raise ImportError(
            "Ray Tune is required for hyperparameter sweeps. Install with: uv sync"
        ) from exc

    # Load and validate config
    tuning_config = load_tuning_config(sweep_yaml)
    logger.info(
        "Sweep config loaded: %d search dimensions, %d samples",
        len(tuning_config.search_space),
        tuning_config.num_samples,
    )

    # Resolve experiment YAML path relative to sweep config
    sweep_path = Path(sweep_yaml).resolve()
    experiment_path = (sweep_path.parent / tuning_config.experiment_yaml).resolve()
    if not experiment_path.exists():
        raise FileNotFoundError(
            f"Experiment config not found: {experiment_path} "
            f"(resolved from '{tuning_config.experiment_yaml}' relative to sweep config)"
        )

    # Validate the base experiment config loads correctly
    from inventory_lab.config.experiment import ExperimentConfig, load_experiment

    base_config = load_experiment(experiment_path)
    logger.info("Base experiment: %s", base_config.metadata.name)

    # Build search space
    from inventory_lab.tuning.search_space import apply_overrides, build_search_space

    search_space = build_search_space(tuning_config.search_space)

    # Inject internal keys into search space
    search_space["_experiment_yaml"] = str(experiment_path)
    search_space["_tuning_metric"] = tuning_config.metric
    search_space["_tuning_mode"] = tuning_config.mode
    if fixed_overrides:
        search_space["_fixed_overrides"] = fixed_overrides

    # Build scheduler
    scheduler = _build_scheduler(tuning_config)

    # Output directory
    storage_path = output_dir or tuning_config.output_dir
    experiment_name = tuning_config.name or f"sweep_{base_config.metadata.name}"

    # Phase 5: start a parent MLflow run that summarizes the sweep, so
    # the N child trial runs (each in its own Ray worker process) can
    # nest under it via the ``mlflow.parentRunId`` tag. The parent run
    # also captures the search-space spec, scheduler config, and
    # selection criteria as params so the sweep is reproducible from
    # the registry alone.
    parent_config = base_config
    if fixed_overrides:
        parent_config = ExperimentConfig.model_validate(
            apply_overrides(base_config.model_dump(), fixed_overrides)
        )
    parent_tracker, parent_run_id = _start_parent_sweep_run(
        base_config=parent_config,
        tuning_config=tuning_config,
        sweep_name=experiment_name,
    )
    search_space["_sweep_name"] = experiment_name
    if parent_run_id is not None:
        search_space["_mlflow_parent_run_id"] = parent_run_id

    # Initialize Ray if not already running
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)

    cluster_gpus = ray.cluster_resources().get("GPU", 0)
    max_concurrent_trials = _resolve_max_concurrent_trials(
        tuning_config,
        cluster_gpus=cluster_gpus,
    )

    # Configure and run the sweep
    if tuning_config.gpus_per_trial <= 1:
        from inventory_lab.tuning.trainable import ppo_trainable

        resources = tuning_config.resources_per_trial or {"gpu": 1}
        trainable: Any = tune.with_resources(ppo_trainable, resources=resources)
        param_space: dict[str, Any] = search_space
    else:
        from ray.train import ScalingConfig
        from ray.train.torch import TorchTrainer

        from inventory_lab.tuning.trainable import ppo_train_ddp_worker

        search_space["_gpus_per_trial"] = tuning_config.gpus_per_trial
        trainable = TorchTrainer(
            train_loop_per_worker=ppo_train_ddp_worker,
            scaling_config=ScalingConfig(
                num_workers=tuning_config.gpus_per_trial,
                use_gpu=True,
            ),
        )
        param_space = {"train_loop_config": search_space}

    tuner = tune.Tuner(
        trainable,
        param_space=param_space,
        tune_config=tune.TuneConfig(
            scheduler=scheduler,
            num_samples=tuning_config.num_samples,
            max_concurrent_trials=max_concurrent_trials,
        ),
        run_config=tune.RunConfig(
            name=experiment_name,
            storage_path=storage_path,
        ),
    )

    try:
        results = _fit_with_pg_workaround(tuner)
    except BaseException:
        _end_parent_sweep_run(parent_tracker, summary=None)
        raise

    # Extract best trial
    best_result = results.get_best_result(
        metric=tuning_config.metric,
        mode=tuning_config.mode,
    )

    best_config = _extract_best_config(best_result)

    best_checkpoint_path = None
    if best_result.checkpoint:
        best_checkpoint_path = str(best_result.checkpoint.path)

    best_metric_value = 0.0
    if best_result.metrics:
        best_metric_value = best_result.metrics.get(tuning_config.metric, 0.0)

    result = SweepResult(
        best_config=best_config,
        best_metric=best_metric_value,
        best_checkpoint_path=best_checkpoint_path,
        num_trials=len(results),
        experiment_dir=str(Path(storage_path) / experiment_name),
    )

    # Save best config to output directory
    output_path = Path(result.experiment_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    best_config_path = output_path / "best_config.json"
    with best_config_path.open("w") as f:
        json.dump(
            {
                "best_config": result.best_config,
                "best_metric": result.best_metric,
                "metric_name": tuning_config.metric,
                "metric_mode": tuning_config.mode,
                "num_trials": result.num_trials,
                "best_checkpoint_path": result.best_checkpoint_path,
            },
            f,
            indent=2,
        )
    logger.info("Best config saved to %s", best_config_path)
    logger.info(
        "Sweep complete: %d trials, best %s=%.4f",
        result.num_trials,
        tuning_config.metric,
        result.best_metric,
    )

    # Close out the parent MLflow run with best-trial metrics + the
    # saved best_config.json as an artifact. End-of-run is wrapped in
    # try/except by the tracker contract; failures here cannot mask
    # the SweepResult that callers depend on.
    _end_parent_sweep_run(
        parent_tracker,
        summary={
            "best_metric": float(result.best_metric),
            "num_trials": float(result.num_trials),
        },
        best_config_path=best_config_path,
    )

    return result


def _start_parent_sweep_run(
    base_config: Any,
    tuning_config: TuningConfig,
    sweep_name: str,
) -> tuple[Any, str | None]:
    """Start a parent tracker run for the sweep and return ``(tracker, run_id)``.

    The returned ``run_id`` is the MLflow run id of the parent run when
    an ``MLflowTracker`` is enabled in the base experiment's tracking
    config; ``None`` otherwise (TensorBoard-only deployments still get
    a parent tracker but no nested-run linkage to propagate).

    On any failure we fall back to ``(None, None)`` so a misconfigured
    tracker can never abort an otherwise-healthy sweep — matching the
    plan's standing soft-fallback contract.
    """
    from inventory_lab.tracking.tracker import create_tracker

    try:
        tracker = create_tracker(base_config.tracking)
        sched = tuning_config.scheduler
        params: dict[str, Any] = {
            "sweep.name": sweep_name,
            "sweep.num_samples": tuning_config.num_samples,
            "sweep.metric": tuning_config.metric,
            "sweep.mode": tuning_config.mode,
            "sweep.scheduler": sched.name,
            "sweep.scheduler.max_t": sched.max_t,
            "sweep.scheduler.grace_period": sched.grace_period,
            "sweep.scheduler.reduction_factor": sched.reduction_factor,
            "sweep.experiment_yaml": tuning_config.experiment_yaml,
            "sweep.search_space_keys": ",".join(sorted(tuning_config.search_space.keys())),
        }
        tracker.start_run(
            run_name=sweep_name,
            params=params,
            tags={"sweep": "parent", "sweep.name": sweep_name},
        )
    except Exception:
        logger.warning(
            "Failed to start parent sweep tracker; trials will run without nested-run linkage.",
            exc_info=True,
        )
        return None, None

    parent_run_id: str | None = None
    for backend in getattr(tracker, "trackers", []):
        run_id = getattr(backend, "active_run_id", None)
        if run_id:
            parent_run_id = run_id
            break

    return tracker, parent_run_id


def _end_parent_sweep_run(
    tracker: Any,
    summary: dict[str, float] | None,
    best_config_path: Path | None = None,
) -> None:
    """Finalize the parent sweep run, logging summary metrics + artifact."""
    if tracker is None:
        return
    try:
        if summary:
            tracker.log_metrics(summary)
        if best_config_path is not None and best_config_path.exists():
            tracker.log_artifact(best_config_path)
    except Exception:
        logger.warning("Parent sweep tracker failed during finalization", exc_info=True)
    finally:
        try:
            tracker.end_run()
        except Exception:
            logger.warning("Parent sweep tracker failed on end_run", exc_info=True)


__all__ = ["SweepResult", "load_tuning_config", "run_sweep"]
