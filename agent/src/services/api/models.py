"""Dashboard read models composed from owning services."""

from pydantic import BaseModel, Field

from ..experiments import Experiment
from ..inbox import JudgeInboxItem
from ..subagents import SubagentActivity, SubagentJob


class ServiceStatus(BaseModel):
    """Health or readiness state returned by the API service."""

    status: str


class ExperimentSummary(Experiment):
    """Experiment record with current worker and judge activity."""

    is_running: bool = False
    is_judging: bool = False
    is_blocked: bool = False


class ExperimentActivity(BaseModel):
    """Experiment state with its resolved researcher and developer jobs."""

    experiment: ExperimentSummary
    researcher_jobs: list[SubagentJob]
    developer_jobs: list[SubagentJob]
    blocked_judge_items: list[JudgeInboxItem]
    plan_markdown: str | None = None
    report_markdown: str | None = None


class SubagentJobDetail(BaseModel):
    """Persisted subagent execution and its judge decision state."""

    job: SubagentJob
    judge: JudgeInboxItem | None = None
    activity: list[SubagentActivity] = Field(default_factory=list)
