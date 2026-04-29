"""Hyperparameter tuning configuration.

Defines the search space, scheduler, and sweep settings for Ray Tune
hyperparameter optimization over the PPO training loop.

``ray[tune]`` is an optional dependency — the config model itself is
always importable, but the sweep orchestrator requires Ray at runtime.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class SearchDimension(BaseModel):
    """A single hyperparameter search dimension.

    Maps to Ray Tune sampling primitives:
    - ``uniform``: ``tune.uniform(low, high)``
    - ``loguniform``: ``tune.loguniform(low, high)``
    - ``choice``: ``tune.choice(values)``
    - ``grid``: ``tune.grid_search(values)``
    - ``quniform``: ``tune.quniform(low, high, q)``
    - ``randint``: ``tune.randint(low, high)``
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["uniform", "loguniform", "choice", "grid", "quniform", "randint"]
    low: float | None = None
    high: float | None = None
    q: float | None = None
    values: list[Any] | None = None

    @model_validator(mode="after")
    def validate_dimension(self) -> SearchDimension:
        if self.type in ("uniform", "loguniform"):
            if self.low is None or self.high is None:
                raise ValueError(f"'{self.type}' requires 'low' and 'high'")
            if self.low >= self.high:
                raise ValueError(f"'low' ({self.low}) must be < 'high' ({self.high})")
        elif self.type == "quniform":
            if self.low is None or self.high is None or self.q is None:
                raise ValueError("'quniform' requires 'low', 'high', and 'q'")
            if self.low >= self.high:
                raise ValueError(f"'low' ({self.low}) must be < 'high' ({self.high})")
        elif self.type == "randint":
            if self.low is None or self.high is None:
                raise ValueError("'randint' requires 'low' and 'high'")
        elif self.type in ("choice", "grid"):
            if not self.values:
                raise ValueError(f"'{self.type}' requires non-empty 'values'")
        return self


class SchedulerConfig(BaseModel):
    """Ray Tune scheduler configuration.

    Supports ASHA (AsyncHyperBandScheduler) and PBT (PopulationBasedTraining).
    """

    model_config = ConfigDict(extra="forbid")

    name: Literal["asha", "pbt"] = "asha"

    # ASHA parameters
    max_t: int = 100
    grace_period: int = 10
    reduction_factor: int = 3
    brackets: int = 1

    # PBT parameters
    perturbation_interval: int = 5
    hyperparam_mutations: dict[str, Any] | None = None

    @field_validator(
        "max_t",
        "grace_period",
        "reduction_factor",
        "brackets",
        "perturbation_interval",
    )
    @classmethod
    def must_be_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Value must be positive, got {v}")
        return v


class TuningConfig(BaseModel):
    """Full hyperparameter tuning configuration.

    Defines the search space, scheduler, and execution settings for a
    Ray Tune sweep over the PPO training loop.
    """

    model_config = ConfigDict(extra="forbid")

    # Experiment reference
    experiment_yaml: str

    # Search space: dotted config paths → search dimensions
    # e.g. "training.training.gamma": {type: uniform, low: 0.95, high: 0.999}
    search_space: dict[str, SearchDimension]

    # Scheduler
    scheduler: SchedulerConfig = SchedulerConfig()

    # Execution
    metric: str = "eval_mean_reward"
    mode: Literal["min", "max"] = "max"
    num_samples: int = 10
    max_concurrent_trials: int | None = None
    resources_per_trial: dict[str, float] | None = None
    gpus_per_trial: int = 1

    # Output
    output_dir: str = "ray_results"
    name: str | None = None

    @field_validator("num_samples")
    @classmethod
    def num_samples_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"num_samples must be positive, got {v}")
        return v

    @field_validator("gpus_per_trial")
    @classmethod
    def gpus_per_trial_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"gpus_per_trial must be positive, got {v}")
        return v

    @field_validator("search_space")
    @classmethod
    def search_space_not_empty(cls, v: dict[str, SearchDimension]) -> dict[str, SearchDimension]:
        if not v:
            raise ValueError("search_space must not be empty")
        return v

    @model_validator(mode="after")
    def validate_pbt_mutations(self) -> TuningConfig:
        """Cross-validate PBT hyperparam_mutations against search_space."""
        sched = self.scheduler
        if sched.name != "pbt" or not sched.hyperparam_mutations:
            return self

        unknown = set(sched.hyperparam_mutations) - set(self.search_space)
        if unknown:
            raise ValueError(
                f"PBT hyperparam_mutations keys must be a subset of search_space keys. "
                f"Unknown keys: {sorted(unknown)}"
            )

        for key, mutation in sched.hyperparam_mutations.items():
            if not isinstance(mutation, (list, tuple, dict)):
                raise ValueError(
                    f"PBT hyperparam_mutations['{key}'] must be a list "
                    f"(resample values) or a two-element list [min, max] "
                    f"(perturbation range), got {type(mutation).__name__}"
                )
            if isinstance(mutation, (list, tuple)) and len(mutation) == 2:
                lo, hi = mutation
                if not (isinstance(lo, (int, float)) and isinstance(hi, (int, float))):
                    continue  # non-numeric pair, treat as choice list
                if lo >= hi:
                    raise ValueError(
                        f"PBT hyperparam_mutations['{key}'] range [{lo}, {hi}]: low must be < high"
                    )

        return self


__all__ = [
    "SchedulerConfig",
    "SearchDimension",
    "TuningConfig",
]
