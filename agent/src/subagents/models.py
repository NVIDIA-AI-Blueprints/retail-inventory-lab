"""Pydantic models for managed subagent jobs."""

from __future__ import annotations

from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class SubagentJobStatus(StrEnum):
    """Execution status for a subagent job."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    INTERRUPTED = "INTERRUPTED"
    CANCELLED = "CANCELLED"
    DONE = "DONE"
    FAIL = "FAIL"


TERMINAL_SUBAGENT_JOB_STATUSES = {
    SubagentJobStatus.INTERRUPTED,
    SubagentJobStatus.CANCELLED,
    SubagentJobStatus.DONE,
    SubagentJobStatus.FAIL,
}


class SubagentJob(BaseModel):
    """Persisted subagent job state."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    subagent: str = Field(min_length=1)
    thread_id: str | None = Field(default=None, min_length=1)
    run_id: str = Field(default_factory=lambda: f"subagent-run-{uuid4()}", min_length=1)
    status: SubagentJobStatus = SubagentJobStatus.PENDING
    submission_started: bool = True
    prompt: str = Field(min_length=1)
    response: str | None = None
    launch_metadata: dict[str, object] = Field(default_factory=dict)
    parent_run_id: str | None = Field(default=None, min_length=1)
    resolution_run_id: str | None = Field(default=None, min_length=1)
    remote_job_id: str | None = Field(default=None, min_length=1)
    response_path: str | None = Field(default=None, min_length=1)
