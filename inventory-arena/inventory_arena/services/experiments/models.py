# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pydantic models for Arena-managed experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import ClassVar, Literal, TypeAlias
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from ..subagents import ConversationMessage
from ..subagents.models import EvaluationRequest, MetricValue, SessionOptions

ExperimentStatusTone: TypeAlias = Literal["neutral", "info", "warning", "success", "danger"]


class ExperimentStatus(StrEnum):
    """Lifecycle status for a policy discovery experiment; ``STAGES`` describes each one."""

    DRAFT = "DRAFT"
    DEVELOP = "DEVELOP"
    EVALUATE = "EVALUATE"
    JUDGE = "JUDGE"
    SUCCESS = "SUCCESS"
    FAIL = "FAIL"


@dataclass(frozen=True, slots=True)
class Stage:
    """One board column, how the Dashboard describes it, and the rules the engine applies to it.

    ``description`` and ``tone`` describe the column to people and the Dashboard.
    ``subagent`` names the ``subagents`` configuration entry the stage runs. A
    successful run moves the experiment to ``on_success``; without one, the
    agent must move the experiment itself. A failed run moves the experiment to
    ``on_failure``, counted as an automatic return, or blocks the stage without one.
    Entering a stage that ``clears_results`` discards this run's evaluation.
    ``follow_up`` names the entry that answers a user message sent to a stage
    that runs no subagent. Its run leaves the experiment where it is and may
    only send it to Develop.
    ``session`` says how the stage's runs open their sessions, whichever agent
    the configuration names.
    """

    description: str
    tone: ExperimentStatusTone
    subagent: str | None = None
    follow_up: str | None = None
    on_success: ExperimentStatus | None = None
    on_failure: ExperimentStatus | None = None
    clears_results: bool = False
    requires_evaluation: bool = False
    resets_counters: bool = False
    terminal: bool = False
    session: SessionOptions = field(default_factory=SessionOptions)


_JUDGE_SESSION = SessionOptions(read_only=True, isolated=True, arena_mcp="judge")

STAGES: dict[ExperimentStatus, Stage] = {
    ExperimentStatus.DRAFT: Stage(
        description="Plan the experiment goal, approach, evaluation criteria, and expected artifacts.",
        tone="neutral", clears_results=True, resets_counters=True,
    ),
    ExperimentStatus.DEVELOP: Stage(
        description="Implement or train the approach described by the experiment plan.",
        tone="warning", subagent="developer", on_success=ExperimentStatus.EVALUATE, clears_results=True,
    ),
    ExperimentStatus.EVALUATE: Stage(
        description="Evaluate the frozen candidate with the configured runner and persist its results.",
        tone="info", subagent="evaluator", on_success=ExperimentStatus.JUDGE, on_failure=ExperimentStatus.DEVELOP,
        clears_results=True,
    ),
    ExperimentStatus.JUDGE: Stage(
        description="Review the evaluated candidate's integrity and evidence, then move it on or send it back.",
        tone="info", subagent="judge", requires_evaluation=True, session=_JUDGE_SESSION,
    ),
    ExperimentStatus.SUCCESS: Stage(
        description="Terminal state: the experiment goal was met and the final report is written.",
        tone="success", terminal=True, requires_evaluation=True, follow_up="judge", session=_JUDGE_SESSION,
    ),
    ExperimentStatus.FAIL: Stage(
        description="Terminal state: the experiment goal was not met and the final report is written.",
        tone="danger", terminal=True, follow_up="judge", session=_JUDGE_SESSION,
    ),
}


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
    ``returns`` counts automatic returns to Develop and ``reruns`` the agent
    runs Arena repeated in this experiment run because they ended without
    moving the experiment. ``metrics`` and
    ``evaluation`` hold this run's validated evaluation result.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", validate_assignment=True)

    id: str = Field(default_factory=lambda: f"experiment-{uuid4()}", min_length=1)
    name: str = Field(min_length=1)
    status: ExperimentStatus = ExperimentStatus.DRAFT
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    parent_id: str | None = Field(default=None, min_length=1)
    plan_md_path: Path = Field(description="Plan path relative to the project root.")
    src_dir_path: Path = Field(description="Source directory relative to the project root.")
    run_dir_path: Path = Field(description="Run directory relative to the project root.")
    report_md_path: Path = Field(description="Report path relative to the project root.")
    metrics: dict[str, MetricValue] = Field(default_factory=dict)
    evaluation: EvaluationRequest | None = None
    current_run_id: str | None = Field(default=None, min_length=1)
    block: ExperimentBlock | None = None
    returns: int = Field(default=0, ge=0)
    reruns: int = Field(default=0, ge=0)
    messages: list[ConversationMessage] = Field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """Return the JSON-compatible experiment representation."""
        return self.model_dump(mode="json")


class ExperimentStatusDetail(BaseModel):
    """Dashboard metadata for an experiment lifecycle status, with the rules of its stage."""

    status: ExperimentStatus
    label: str
    description: str
    subagent: str | None
    follow_up: str | None
    requires_evaluation: bool
    clears_results: bool
    resets_counters: bool
    terminal: bool
    tone: ExperimentStatusTone
