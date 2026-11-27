# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Describe an evaluation process invocation and the result it must print."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Literal, cast

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError, field_validator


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
    """The fields Arena reads from an evaluation's JSON final response.

    Runner-specific provenance remains in the saved response and is ignored
    here. Metric names and ranges are checked against the catalog by the
    experiment service.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    status: Literal["complete"]
    request_id: str = Field(min_length=1)
    metrics: dict[str, MetricValue]


def parse_evaluation_metrics(output: str, request_id: str) -> dict[str, float]:
    """Return the metrics of a valid final response for one request.

    Raises ``ValueError`` with a short reason when the response is not a
    complete result for ``request_id`` with finite numeric metrics.
    """
    try:
        result = EvaluationResult.model_validate_json(output)
    except ValidationError as error:
        details = "; ".join(
            f"{'.'.join(str(part) for part in item['loc']) or 'output'}: {item['msg']}" for item in error.errors()
        )
        raise ValueError(f"stdout is not a complete JSON evaluation result ({details})") from None
    if result.request_id != request_id:
        raise ValueError(f"the result is for request {result.request_id!r}, not {request_id!r}")
    return dict(result.metrics)
