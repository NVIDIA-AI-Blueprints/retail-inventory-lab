"""Shared data models for Inventory Lab Assistant."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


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

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    status: ExperimentStatus = ExperimentStatus.DRAFT
    parent_id: str | None = Field(default=None, min_length=1)
    researcher_jobs: list[str] = Field(default_factory=list)
    developer_job: str | None = Field(default=None, min_length=1)
    plan_md_path: Path | None = None
    src_dir_path: Path | None = None
    run_dir_path: Path | None = None
    report_md_path: Path | None = None
