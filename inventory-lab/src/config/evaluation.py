"""Evaluation configuration.

Defines Monte Carlo evaluation settings: episode count, seed strategy,
metrics, tail-risk settings, and aggregation.
Evaluation config must preserve reproducibility through explicit seeds.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator, model_validator

SUPPORTED_METRICS = frozenset(
    {
        "total_cost",
        "holding_cost",
        "fill_rate",
        "lost_sales",
        "stockout_events",
        "service_level",
        "inventory_turns",
        "var_95",
        "cvar_95",
    }
)


class AggregationConfig(BaseModel):
    """Statistical aggregation settings for episode KPIs."""

    model_config = ConfigDict(extra="forbid")

    compute_mean: bool = True
    compute_std: bool = True
    compute_quantiles: list[float] = []

    @field_validator("compute_quantiles")
    @classmethod
    def quantiles_in_unit_interval(cls, v: list[float]) -> list[float]:
        for q in v:
            if not (0.0 <= q <= 1.0):
                raise ValueError(f"Quantile values must be in [0, 1], got {q}")
        return v


class StressTestConfig(BaseModel):
    """Stress-test scenario settings (reserved for future use)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    scenarios: list[str] = []


class EvaluationConfig(BaseModel):
    """Full evaluation configuration.

    Controls episode count, seeds, metrics, and tail-risk aggregation.
    Seeds must be explicit when seed_mode='explicit_list' to ensure
    reproducibility across runs.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    num_episodes: int
    seed_mode: Literal["explicit_list"]
    seeds: list[int]
    warmup_steps: int | None = None
    measurement_steps: int | None = None
    gamma: float | None = None  # FUTURE: not yet consumed by evaluation code
    compare_against: list[str] = []  # FUTURE: not yet consumed
    metrics: list[str]

    @field_validator("metrics")
    @classmethod
    def metrics_must_be_supported(cls, v: list[str]) -> list[str]:
        unknown = [m for m in v if m not in SUPPORTED_METRICS]
        if unknown:
            raise ValueError(f"Unknown metric(s): {unknown}. Supported: {sorted(SUPPORTED_METRICS)}")
        return v

    aggregation: AggregationConfig = AggregationConfig()
    stress_tests: StressTestConfig | None = None  # FUTURE: not yet consumed
    output_dir: str | None = None
    notes: Any | None = None

    @field_validator("num_episodes")
    @classmethod
    def num_episodes_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"num_episodes must be positive, got {v}")
        return v

    @field_validator("seeds")
    @classmethod
    def seeds_not_empty(cls, v: list[int]) -> list[int]:
        if not v:
            raise ValueError("seeds list must not be empty")
        return v

    @field_validator("warmup_steps")
    @classmethod
    def warmup_steps_nonnegative(cls, v: int | None) -> int | None:
        if v is not None and v < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {v}")
        return v

    @field_validator("measurement_steps")
    @classmethod
    def measurement_steps_positive(cls, v: int | None) -> int | None:
        if v is not None and v <= 0:
            raise ValueError(f"measurement_steps must be positive, got {v}")
        return v


class EvaluationProtocol(BaseModel):
    """Caller-owned Monte Carlo protocol independent of training configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    num_episodes: PositiveInt
    episode_seeds: list[int] = Field(min_length=1)
    warmup_steps: int = 0
    measurement_steps: PositiveInt | None = None
    metrics: list[str] = Field(min_length=1)
    aggregation: AggregationConfig = Field(default_factory=AggregationConfig)

    @field_validator("episode_seeds")
    @classmethod
    def episode_seeds_are_unique(cls, value: list[int]) -> list[int]:
        if len(value) != len(set(value)):
            raise ValueError("episode_seeds must not contain duplicates")
        return value

    @field_validator("warmup_steps")
    @classmethod
    def warmup_is_nonnegative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("warmup_steps must be non-negative")
        return value

    @field_validator("metrics")
    @classmethod
    def protocol_metrics_supported(cls, value: list[str]) -> list[str]:
        unknown = sorted(set(value) - SUPPORTED_METRICS)
        if unknown:
            raise ValueError(
                f"Unknown metric(s): {unknown}. Supported: {sorted(SUPPORTED_METRICS)}"
            )
        if len(value) != len(set(value)):
            raise ValueError("metrics must not contain duplicates")
        return value

    @model_validator(mode="after")
    def assignments_can_cover_every_rank(self) -> EvaluationProtocol:
        if len(self.episode_seeds) != self.num_episodes:
            raise ValueError(
                "episode_seeds must contain exactly one seed per evaluation episode"
            )
        return self

    def validate_for_execution(self, *, horizon: int, world_size: int) -> None:
        """Validate window and sharding constraints known at execution time."""
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        if world_size <= 0:
            raise ValueError("world_size must be positive")
        if self.warmup_steps >= horizon:
            raise ValueError("warmup_steps must be less than horizon")
        measured = self.measurement_steps or (horizon - self.warmup_steps)
        if self.warmup_steps + measured != horizon:
            raise ValueError(
                "warmup_steps + measurement_steps must equal horizon"
            )
        if self.num_episodes < world_size:
            raise ValueError(
                "num_episodes must be at least world_size so every rank receives an episode"
            )


__all__ = [
    "AggregationConfig",
    "EvaluationConfig",
    "EvaluationProtocol",
    "StressTestConfig",
]
