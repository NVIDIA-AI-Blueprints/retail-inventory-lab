# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pydantic models for Arena-managed experiments."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, ClassVar, Literal, Self, TypeAlias, cast
from uuid import uuid4

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from ..subagents.backends.evaluation.contract import EvaluationRequest
from .conversation import ConversationMessage as ConversationMessage

ExperimentStatusTone: TypeAlias = Literal["neutral", "info", "warning", "success", "danger"]
ExperimentSubagent: TypeAlias = Literal["developer", "evaluator"]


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


class EvaluationResult(BaseModel):
    """Validate the evaluation fields needed to finalize an experiment.

    Runner-specific provenance remains in the job's saved JSON response and is
    ignored here. The runner owns its format and validation.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    status: Literal["complete"]
    request_id: str = Field(min_length=1)
    metrics: dict[str, MetricValue]


class ExperimentStatus(StrEnum):
    """Lifecycle status for a policy discovery experiment."""

    description: str
    tone: ExperimentStatusTone

    def __new__(cls, value: str, description: str, tone: ExperimentStatusTone) -> Self:
        """Create a status with its manager-facing lifecycle description."""
        member = str.__new__(cls, value)
        member._value_ = value
        member.description = description
        member.tone = tone
        return member

    DRAFT = (
        "DRAFT",
        "Plan the experiment goal, approach, evaluation criteria, and expected artifacts.",
        "neutral",
    )
    DEVELOP = ("DEVELOP", "Implement or train the approach described by the experiment plan.", "warning")
    EVALUATE = ("EVALUATE", "Evaluate the frozen candidate with the configured runner and persist its results.", "info")
    SUCCESS = (
        "SUCCESS",
        "Terminal state: the experiment goal was met and the final report is written.",
        "success",
    )
    FAIL = ("FAIL", "Terminal state: the experiment goal was not met and the final report is written.", "danger")


class Experiment(BaseModel):
    """Policy discovery experiment record."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", validate_assignment=True)

    id: str = Field(default_factory=lambda: f"experiment-{uuid4()}", min_length=1)
    name: str = Field(min_length=1)
    status: ExperimentStatus = ExperimentStatus.DRAFT
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    parent_id: str | None = Field(default=None, min_length=1)
    plan_md_path: Path | None = Field(default=None, description="Plan path relative to the project root.")
    src_dir_path: Path | None = Field(default=None, description="Source directory relative to the project root.")
    run_dir_path: Path | None = Field(default=None, description="Run directory relative to the project root.")
    report_md_path: Path | None = Field(default=None, description="Report path relative to the project root.")
    metrics: dict[str, MetricValue] = Field(default_factory=dict)
    evaluation: EvaluationRequest | None = None
    messages: list[ConversationMessage] = Field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """Return the JSON-compatible experiment representation."""
        return self.model_dump(mode="json")


class ExperimentStatusDetail(BaseModel):
    """Dashboard metadata for an experiment lifecycle status."""

    status: ExperimentStatus
    label: str
    description: str
    terminal: bool
    tone: ExperimentStatusTone
