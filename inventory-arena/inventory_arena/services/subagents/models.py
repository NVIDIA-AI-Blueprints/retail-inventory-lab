# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pydantic models for managed subagent jobs."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import ClassVar, Literal, Self, TypeAlias
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..experiments.conversation import ConversationMessage

SubagentPermissionOptionKind: TypeAlias = Literal[
    "allow_once", "allow_always", "reject_once", "reject_always"
]


class SubagentPermissionOption(BaseModel):
    """One user-selectable response to a subagent permission request."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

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
    # A run-level notice, such as a fallback to the host; it belongs to no thread.
    NOTICE = "notice"


TERMINAL_SUBAGENT_JOB_STATUSES = {
    SubagentJobStatus.INTERRUPTED,
    SubagentJobStatus.CANCELLED,
    SubagentJobStatus.DONE,
    SubagentJobStatus.FAIL,
}


class SessionOptions(BaseModel):
    """How a run's session opens, as its experiment stage requires.

    ``read_only`` selects the agent's read-only session mode where it has one.
    ``isolated`` starts a fresh session in the run's own directory, never
    resumed. ``arena_mcp`` adds that Arena MCP endpoint to an isolated session,
    with a credential that is valid only for the run.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    read_only: bool = False
    isolated: bool = False
    arena_mcp: Literal["judge"] | None = None

    @model_validator(mode="after")
    def _arena_mcp_requires_isolation(self) -> Self:
        # A run's credential is added when its session is created, so only fresh sessions can carry it.
        if self.arena_mcp is not None and not self.isolated:
            raise ValueError("arena_mcp requires an isolated session")
        return self


class SubagentJob(BaseModel):
    """Persisted subagent job state."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", validate_assignment=True)

    subagent: str = Field(min_length=1)
    session: SessionOptions = Field(default_factory=SessionOptions)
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
    return_code: int | None = Field(
        default=None, description="Exit code of an evaluation process, saved when it exits for restart recovery."
    )
    metrics: dict[str, float] | None = Field(
        default=None, description="Metrics returned by a completed evaluation run; other runs have none."
    )
    launch_metadata: dict[str, object] = Field(default_factory=dict)


class SubagentActivity(BaseModel):
    """Ephemeral, job-scoped activity shown while a subagent runs.

    Every kind belongs to a thread except a notice, which is recorded for the run
    itself, before or without a thread.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    thread_id: str | None = Field(default=None, min_length=1)
    sequence: int = Field(ge=1)
    kind: SubagentActivityKind
    message: str = Field(min_length=1)
    tool_call_id: str | None = Field(default=None, min_length=1)
    tool_status: str | None = Field(default=None, min_length=1)
    permission_id: str | None = Field(default=None, min_length=1)
    permission_options: list[SubagentPermissionOption] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _thread_unless_notice(self) -> Self:
        # Only notices may be recorded without a thread.
        if self.thread_id is None and self.kind is not SubagentActivityKind.NOTICE:
            raise ValueError("only notices may omit a thread")
        return self
