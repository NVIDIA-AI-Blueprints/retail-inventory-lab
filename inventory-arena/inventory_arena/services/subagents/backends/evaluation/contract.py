# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Describe process invocations and the evaluation results consumed by experiments."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Literal, cast

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, JsonValue, field_validator


def _json_number(value: object) -> float:
    """Reject coercible values and nonfinite numbers in reported metrics."""
    if type(value) not in (int, float):
        raise ValueError("Metric values must be finite JSON numbers")
    try:
        number = float(cast(int | float, value))
    except OverflowError:
        raise ValueError("Metric values must be finite JSON numbers") from None
    if not math.isfinite(number):
        raise ValueError("Metric values must be finite JSON numbers")
    return number


MetricValue = Annotated[float, BeforeValidator(_json_number)]


class EvaluationRequest(BaseModel):
    """Snapshot the command and experiment paths for one process invocation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(min_length=1)
    run_dir_path: Path
    src_dir_path: Path
    runner: list[str] = Field(min_length=1)
    log_path: Path

    @field_validator("runner")
    @classmethod
    def validate_runner_arguments(cls, value: list[str]) -> list[str]:
        """Keep command arguments literal, nonblank, and subprocess-compatible."""
        if any(not argument.strip() or "\x00" in argument for argument in value):
            raise ValueError("Evaluation runner arguments must be nonblank and contain no NUL bytes.")
        return value

    @property
    def response_path(self) -> Path:
        """Locate the captured stdout returned as the worker's final message."""
        return self.log_path.with_suffix(".response.txt")


class EvaluationResult(BaseModel):
    """Read a completed runner's metrics without interpreting its input files."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    status: Literal["complete"]
    request_id: str = Field(min_length=1)
    metrics: dict[str, MetricValue]
    result_path: Path | None = None
    input_hashes: dict[str, str] = Field(default_factory=dict)
    artifacts: dict[str, Path] = Field(default_factory=dict)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
