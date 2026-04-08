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

# Force pure-Python protobuf to avoid incompatibility between the conda
# C extension (libprotobuf 3.x) and the pip protobuf package (6.x).
# The C extension's FieldDescriptor is missing attributes like
# ``is_repeated`` that Ray's result serialisation requires.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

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
                    "Suppressed KeyError in PlacementGroup cleanup "
                    "(known Ray 2.49.x bug)."
                )

        PlacementGroupResourceManager.cancel_resource_request = _safe_cancel  # type: ignore[method-assign]
        try:
            return tuner.fit()
        finally:
            PlacementGroupResourceManager.cancel_resource_request = _orig  # type: ignore[method-assign]
    except ImportError:
        # If the internal module path changes, fall back to unpatched fit
        return tuner.fit()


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
            "Ray Tune is required for hyperparameter sweeps. "
            "Install with: pip install 'ray[tune]'"
        ) from exc

    # Load and validate config
    tuning_config = load_tuning_config(sweep_yaml)
    logger.info("Sweep config loaded: %d search dimensions, %d samples",
                len(tuning_config.search_space), tuning_config.num_samples)

    # Resolve experiment YAML path relative to sweep config
    sweep_path = Path(sweep_yaml).resolve()
    experiment_path = (sweep_path.parent / tuning_config.experiment_yaml).resolve()
    if not experiment_path.exists():
        raise FileNotFoundError(
            f"Experiment config not found: {experiment_path} "
            f"(resolved from '{tuning_config.experiment_yaml}' relative to sweep config)"
        )

    # Validate the base experiment config loads correctly
    from inventory_lab.config.experiment import load_experiment

    base_config = load_experiment(experiment_path)
    logger.info("Base experiment: %s", base_config.metadata.name)

    # Build search space
    from inventory_lab.tuning.search_space import build_search_space

    search_space = build_search_space(tuning_config.search_space)

    # Inject internal keys into search space
    search_space["_experiment_yaml"] = str(experiment_path)
    search_space["_tuning_metric"] = tuning_config.metric
    search_space["_tuning_mode"] = tuning_config.mode
    if fixed_overrides:
        search_space["_fixed_overrides"] = fixed_overrides

    # Build scheduler
    scheduler = _build_scheduler(tuning_config)

    # Configure resources per trial
    resources = tuning_config.resources_per_trial or {"gpu": 1}

    # Output directory
    storage_path = output_dir or tuning_config.output_dir
    experiment_name = tuning_config.name or f"sweep_{base_config.metadata.name}"

    # Initialize Ray if not already running
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)

    # Import trainable
    from inventory_lab.tuning.trainable import ppo_trainable

    # Configure and run the sweep
    tuner = tune.Tuner(
        tune.with_resources(ppo_trainable, resources=resources),
        param_space=search_space,
        tune_config=tune.TuneConfig(
            scheduler=scheduler,
            num_samples=tuning_config.num_samples,
            max_concurrent_trials=tuning_config.max_concurrent_trials,
        ),
        run_config=tune.RunConfig(
            name=experiment_name,
            storage_path=storage_path,
        ),
    )

    results = _fit_with_pg_workaround(tuner)

    # Extract best trial
    best_result = results.get_best_result(
        metric=tuning_config.metric,
        mode=tuning_config.mode,
    )

    best_config = {
        k: v for k, v in (best_result.config or {}).items()
        if not k.startswith("_")
    }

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

    return result


__all__ = ["SweepResult", "load_tuning_config", "run_sweep"]
