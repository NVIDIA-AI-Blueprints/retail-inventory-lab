# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pydantic models for managed subagent jobs."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import ClassVar, Literal, TypeAlias
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from ..experiments.conversation import ConversationMessage

EXPERIMENT_JOB_ROLE_METADATA_KEY = "experiment_job_role"
ExperimentJobRole: TypeAlias = Literal["developer", "evaluator"]
SubagentPermissionOptionKind: TypeAlias = Literal[
    "allow_once", "allow_always", "reject_once", "reject_always"
]


class SubagentPermissionOption(BaseModel):
    """One user-selectable response to a subagent permission request."""

    model_config: ClassVar[ConfigDict]  = ConfigDict(extra="forbid")

    option_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    kind: SubagentPermissionOptionKind


class SubagentJobStatus(StrEnum):
    """Execution status for a subagent job."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    WAITING = "WAITING"
    INTERRUPTED = "INTERRUPTED"
    CANCELLED = "CANCELLED"
    DONE = "DONE"
    FAIL = "FAIL"


class SubagentActivityKind(StrEnum):
    """User-visible category for one live subagent update."""

    ASSISTANT = "assistant"
    PROGRESS = "progress"
    TOOL = "tool"
    PERMISSION = "permission"


TERMINAL_SUBAGENT_JOB_STATUSES = {
    SubagentJobStatus.INTERRUPTED,
    SubagentJobStatus.CANCELLED,
    SubagentJobStatus.DONE,
    SubagentJobStatus.FAIL,
}


class SubagentJob(BaseModel):
    """Persisted subagent job state."""

    model_config: ClassVar[ConfigDict]  = ConfigDict(extra="forbid", validate_assignment=True)

    subagent: str = Field(min_length=1)
    thread_id: str | None = Field(default=None, min_length=1)
    run_id: str = Field(default_factory=lambda: f"subagent-run-{uuid4()}", min_length=1)
    status: SubagentJobStatus = SubagentJobStatus.PENDING
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    started_at: datetime | None = None
    finished_at: datetime | None = None
    submission_started: bool = True
    prompt: str = ""
    messages: list[ConversationMessage] = Field(default_factory=list)
    response: str | None = None
    launch_metadata: dict[str, object] = Field(default_factory=dict)
    parent_run_id: str | None = Field(default=None, min_length=1)
    resolution_run_id: str | None = Field(default=None, min_length=1)
    remote_job_id: str | None = Field(default=None, min_length=1)
    response_path: str | None = Field(
        default=None, min_length=1, description="Cached response path relative to the project root."
    )

    @property
    def experiment_role(self) -> ExperimentJobRole:
        """Return and validate the persisted experiment role metadata."""
        role = self.launch_metadata.get(EXPERIMENT_JOB_ROLE_METADATA_KEY)
        if role in ("developer", "evaluator"):
            return role  # pyright: ignore[reportReturnType]
        raise ValueError(f"Subagent job {self.run_id} has invalid experiment role metadata: {role!r}.")


class SubagentActivity(BaseModel):
    """Ephemeral, job-scoped activity shown while a subagent runs."""

    model_config: ClassVar[ConfigDict]  = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    thread_id: str = Field(min_length=1)
    sequence: int = Field(ge=1)
    kind: SubagentActivityKind
    message: str = Field(min_length=1)
    tool_call_id: str | None = Field(default=None, min_length=1)
    tool_status: str | None = Field(default=None, min_length=1)
    permission_id: str | None = Field(default=None, min_length=1)
    permission_options: list[SubagentPermissionOption] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
