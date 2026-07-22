"""Read models composed from authoritative application services."""

from pydantic import BaseModel

from ..experiments.models import Experiment
from ..subagents.models import SubagentJob


class ExperimentSummary(Experiment):
    """Experiment record with current worker and judge activity."""

    is_running: bool = False
    is_judging: bool = False


class ExperimentActivity(BaseModel):
    """Experiment state with its resolved researcher and developer jobs."""

    experiment: ExperimentSummary
    researcher_jobs: list[SubagentJob]
    developer_jobs: list[SubagentJob]
    plan_markdown: str | None = None
    report_markdown: str | None = None
