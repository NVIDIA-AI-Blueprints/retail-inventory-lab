"""Pydantic models for assistant-managed experiments."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self, TypeAlias
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from ..subagents.models import SubagentJob
from ..utilities.time import utc_now
from .run_claim import RunClaim
from .run_receipt import RunReceipt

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
    RESEARCH = ("RESEARCH", "Gather optional evidence needed to make the experiment plan credible.", "info")
    DEVELOP = ("DEVELOP", "Implement or train the approach described by the experiment plan.", "warning")
    EVALUATE = ("EVALUATE", "Evaluate the implementation and evidence against the experiment goal.", "info")
    SUCCESS = (
        "SUCCESS",
        "Terminal state: the experiment goal was met and the final report is written.",
        "success",
    )
    FAIL = ("FAIL", "Terminal state: the experiment goal was not met and the final report is written.", "danger")


class ExperimentKPIs(BaseModel):
    """Promoted evaluation KPIs for an experiment."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    mean_total_cost: float | None = Field(default=None, ge=0)
    mean_fill_rate_percentage: float | None = Field(default=None, ge=0, le=100)
    mean_service_level_percentage: float | None = Field(default=None, ge=0, le=100)
    total_cost_std: float | None = Field(default=None, ge=0)
    cvar_95_total_cost: float | None = Field(default=None, ge=0)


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
    workspace_path: Path | None = None
    run_spec_path: Path | None = None
    run_claims: dict[str, RunClaim] = Field(default_factory=dict)
    run_receipts: dict[str, RunReceipt] = Field(default_factory=dict)
    kpis: ExperimentKPIs = Field(default_factory=ExperimentKPIs)


class ExperimentStatusDetail(BaseModel):
    """Dashboard metadata for an experiment lifecycle status."""

    status: ExperimentStatus
    label: str
    description: str
    terminal: bool
    tone: ExperimentStatusTone


class ExperimentSummary(Experiment):
    """Experiment record with current linked-job activity."""

    is_running: bool = False


class ExperimentActivity(BaseModel):
    """Experiment state with its resolved researcher and developer jobs."""

    experiment: Experiment
    researcher_jobs: list[SubagentJob]
    developer_jobs: list[SubagentJob]
    plan_markdown: str | None = None
    report_markdown: str | None = None
