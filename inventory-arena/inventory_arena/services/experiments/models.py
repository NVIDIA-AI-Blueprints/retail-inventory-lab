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

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

from ..subagents.backends.evaluation.contract import EvaluationRequest
from .conversation import ConversationMessage as ConversationMessage

ExperimentStatusTone: TypeAlias = Literal["neutral", "info", "warning", "success", "danger"]
# Managers dispatch these roles. The judge is an internal role started by Arena.
ExperimentSubagent: TypeAlias = Literal["developer", "evaluator"]
ExperimentStageRole: TypeAlias = Literal["developer", "evaluator", "judge"]
JudgeLifecycleTool: TypeAlias = Literal[
    "finish_experiment", "cancel_experiment", "dispatch_experiment", "block_experiment"
]
JudgeActionOutcome: TypeAlias = Literal["finished", "cancelled", "blocked", "sent_back", "failed"]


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
    JUDGE = (
        "JUDGE",
        "Review the evaluated candidate's integrity before its provisional metrics become official.",
        "info",
    )
    SUCCESS = (
        "SUCCESS",
        "Terminal state: the experiment goal was met and the final report is written.",
        "success",
    )
    FAIL = ("FAIL", "Terminal state: the experiment goal was not met and the final report is written.", "danger")


_BLOCKABLE_STAGES = (ExperimentStatus.DEVELOP, ExperimentStatus.EVALUATE, ExperimentStatus.JUDGE)


class ExperimentBlock(BaseModel):
    """A stage that waits for a person before automatic progression continues."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    stage: ExperimentStatus
    reason: str = Field(min_length=1)
    retry_role: ExperimentStageRole = Field(description="Worker role that a retry dispatches.")
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("stage")
    @classmethod
    def _active_stage(cls, stage: ExperimentStatus) -> ExperimentStatus:
        if stage not in _BLOCKABLE_STAGES:
            raise ValueError("only the Develop, Evaluate, and Judge stages can be blocked")
        return stage


class JudgeAction(BaseModel):
    """The lifecycle tool most recently applied by a judge run."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1)
    tool: JudgeLifecycleTool
    applied_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    outcome: JudgeActionOutcome | None = Field(
        default=None,
        description=(
            "What the action did: a dispatch_experiment call either sent the experiment back "
            "(sent_back) or, with no send-backs left, failed it (failed). Older records have none."
        ),
    )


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
    metrics: dict[str, MetricValue] = Field(
        default_factory=dict, description="Official metrics promoted when the experiment finished successfully."
    )
    provisional_metrics: dict[str, MetricValue] = Field(
        default_factory=dict, description="Catalog metrics from the latest valid evaluation, pending review."
    )
    evaluation: EvaluationRequest | None = None
    generation: int = Field(default=0, ge=0, description="Incremented by restart; older runs are ignored.")
    current_run_id: str | None = Field(
        default=None, min_length=1, description="Run whose completion advances the experiment."
    )
    block: ExperimentBlock | None = None
    evaluation_send_backs: int = Field(default=0, ge=0)
    review_send_backs: int = Field(default=0, ge=0)
    judge_reruns: int = Field(default=0, ge=0)
    judge_action: JudgeAction | None = None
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
