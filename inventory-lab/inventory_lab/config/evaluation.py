# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluation configuration.

Defines Monte Carlo evaluation settings: episode count, seed strategy,
metrics, tail-risk settings, and aggregation.
Evaluation config must preserve reproducibility through explicit seeds.
"""

from __future__ import annotations

from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    TypeAdapter,
    field_validator,
    model_validator,
)

SUPPORTED_METRICS = frozenset(
    {
        "total_cost",
        "holding_cost",
        "fill_rate",
        "lost_sales_units",
        "lost_sales_cost",
        "stockout_events",
        "service_level",
        "inventory_turns",
        "var_95",
        "cvar_95",
    }
)

_MAX_EPISODE_SEED = 2**63 - 1
_EPISODE_SEED_LIST_ADAPTER = TypeAdapter(list[Any])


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


class EvaluationProtocol(BaseModel):
    """Caller-owned Monte Carlo protocol independent of training configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    num_episodes: PositiveInt
    episode_seeds: list[int] = Field(min_length=1)
    warmup_steps: int = 0
    measurement_steps: PositiveInt | None = None
    metrics: list[str] = Field(min_length=1)
    aggregation: AggregationConfig = Field(default_factory=AggregationConfig)

    @field_validator("episode_seeds", mode="before")
    @classmethod
    def episode_seeds_are_strict_signed_int64_labels(cls, value: Any) -> list[Any]:
        seeds = _EPISODE_SEED_LIST_ADAPTER.validate_python(value)
        if any(type(seed) is not int for seed in seeds):
            raise ValueError("episode_seeds must contain only strict integers")
        if any(seed < 0 or seed > _MAX_EPISODE_SEED for seed in seeds):
            raise ValueError(
                "episode_seeds must be in the signed 64-bit label domain "
                f"[0, {_MAX_EPISODE_SEED}]"
            )
        if len(seeds) != len(set(seeds)):
            raise ValueError("episode_seeds must not contain duplicates")
        return seeds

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
    "EvaluationProtocol",
]
