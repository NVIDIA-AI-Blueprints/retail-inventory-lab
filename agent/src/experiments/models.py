"""Pydantic models for assistant-managed experiments."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from ..subagents.models import SubagentJob
from ..utilities.time import utc_now


class ExperimentStatus(StrEnum):
    """Lifecycle status for a policy discovery experiment."""

    description: str

    def __new__(cls, value: str, description: str) -> Self:
        """Create a status with its manager-facing lifecycle description."""
        member = str.__new__(cls, value)
        member._value_ = value
        member.description = description
        return member

    DRAFT = ("DRAFT", "Plan the experiment goal, approach, evaluation criteria, and expected artifacts.")
    RESEARCH = ("RESEARCH", "Gather optional evidence needed to make the experiment plan credible.")
    DEVELOP = ("DEVELOP", "Implement or train the approach described by the experiment plan.")
    EVALUATE = ("EVALUATE", "Evaluate the implementation and evidence against the experiment goal.")
    SUCCESS = ("SUCCESS", "Terminal state: the experiment goal was met and the final report is written.")
    FAIL = ("FAIL", "Terminal state: the experiment goal was not met and the final report is written.")


class Experiment(BaseModel):
    """Policy discovery experiment record."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    id: str = Field(default_factory=lambda: f"experiment-{uuid4()}", min_length=1)
    name: str = Field(min_length=1)
    status: ExperimentStatus = ExperimentStatus.DRAFT
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    parent_id: str | None = Field(default=None, min_length=1)
    plan_md_path: Path | None = None
    src_dir_path: Path | None = None
    run_dir_path: Path | None = None
    report_md_path: Path | None = None


class ExperimentActivity(BaseModel):
    """Experiment state with its resolved researcher and developer jobs."""

    experiment: Experiment
    researcher_jobs: list[SubagentJob]
    developer_jobs: list[SubagentJob]
