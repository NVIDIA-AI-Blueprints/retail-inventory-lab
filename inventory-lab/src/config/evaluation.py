"""Evaluation configuration.

Defines Monte Carlo evaluation settings: episode count, seed strategy,
metrics, tail-risk settings, and aggregation.
Evaluation config must preserve reproducibility through explicit seeds.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

SUPPORTED_METRICS = frozenset(
    {
        "total_cost",
        "holding_cost",
        "fill_rate",
        "lost_sales",
        "stockout_events",
        "service_level",
        "inventory_turns",
        "working_capital_proxy",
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
            raise ValueError(
                f"Unknown metric(s): {unknown}. Supported: {sorted(SUPPORTED_METRICS)}"
            )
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


__all__ = ["AggregationConfig", "EvaluationConfig", "StressTestConfig"]
