# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pydantic models for Arena-managed experiments."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import ClassVar, Literal, Self, TypeAlias
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from ..subagents.backends.evaluation.contract import EvaluationRequest
from ..subagents.backends.evaluation.contract import MetricValue as MetricValue
from .conversation import ConversationMessage as ConversationMessage

ExperimentStatusTone: TypeAlias = Literal["neutral", "info", "warning", "success", "danger"]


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
        "Review the evaluated candidate's integrity and evidence, then move it on or send it back.",
        "info",
    )
    SUCCESS = (
        "SUCCESS",
        "Terminal state: the experiment goal was met and the final report is written.",
        "success",
    )
    FAIL = ("FAIL", "Terminal state: the experiment goal was not met and the final report is written.", "danger")


class ExperimentBlock(BaseModel):
    """Why automatic progression stopped in a stage until someone moves the experiment."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    stage: ExperimentStatus
    reason: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Experiment(BaseModel):
    """Policy discovery experiment record.

    An experiment run starts at Draft. ``current_run_id`` is the subagent run
    Arena started for the current stage; only its end advances the experiment.
    ``returns`` counts automatic returns to Develop and ``judge_reruns`` the
    judge reviews Arena repeated in this experiment run. ``metrics`` and
    ``evaluation`` hold this run's validated evaluation result.
    """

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
    current_run_id: str | None = Field(default=None, min_length=1)
    block: ExperimentBlock | None = None
    returns: int = Field(default=0, ge=0)
    judge_reruns: int = Field(default=0, ge=0)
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
