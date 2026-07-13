"""Pydantic models for assistant-managed experiments."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from ..subagents.models import SubagentJob


class ExperimentStatus(StrEnum):
    """Lifecycle status for a policy discovery experiment."""

    DRAFT = "DRAFT"
    RESEARCH = "RESEARCH"
    DEVELOP = "DEVELOP"
    EVALUATE = "EVALUATE"
    SUCCESS = "SUCCESS"
    FAIL = "FAIL"


class Experiment(BaseModel):
    """Policy discovery experiment record."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    id: str = Field(default_factory=lambda: f"experiment-{uuid4()}", min_length=1)
    name: str = Field(min_length=1)
    status: ExperimentStatus = ExperimentStatus.DRAFT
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
