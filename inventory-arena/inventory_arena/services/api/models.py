# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dashboard request and response models composed from owning services."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from ..experiments import Experiment, ExperimentSubagent
from ..experiments.conversation import ConversationMessage
from ..subagents import SubagentActivity, SubagentJob


class ServiceStatus(BaseModel):
    """Health or readiness state returned by the API service."""

    status: str


class ExperimentSummary(Experiment):
    """Experiment record with its current work, review, and block state.

    ``is_running`` covers developer and evaluator work. ``is_judging`` is true
    while a judge review is the experiment's current run and is running or
    waiting. ``is_review_queued`` is true while that current review is still
    pending, for example queued behind ``subagents.max_concurrent``.
    ``is_blocked`` is true while ``block`` is set.
    """

    is_running: bool = False
    is_judging: bool = False
    is_review_queued: bool = False
    is_blocked: bool = False
    is_awaiting_approval: bool = False


class ExperimentActivity(BaseModel):
    """Experiment conversation, artifacts, and linked worker and judge runs."""

    experiment: ExperimentSummary
    messages: list[ConversationMessage] = Field(default_factory=list)
    developer_jobs: list[SubagentJob] = Field(default_factory=list)
    evaluator_jobs: list[SubagentJob] = Field(default_factory=list)
    judge_jobs: list[SubagentJob] = Field(default_factory=list)
    plan_markdown: str | None = None
    report_markdown: str | None = None


class ExperimentDispatch(BaseModel):
    """Select a worker and optionally add instructions to the conversation."""

    model_config = ConfigDict(extra="forbid")

    subagent: ExperimentSubagent
    message: str | None = None
    message_id: str | None = None
    thread_id: str | None = None


class ExperimentRetry(BaseModel):
    """Optionally limit a retry to the block that the caller reviewed."""

    model_config = ConfigDict(extra="forbid")

    expected_block_created_at: datetime | None = Field(
        default=None,
        description="The reviewed block's created_at; the retry is rejected when the current block differs.",
    )


class ExperimentMessageCreate(BaseModel):
    """Add one user message without starting a worker."""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1)
    message_id: str | None = None


class ExperimentDispatchReceipt(BaseModel):
    """Acknowledge asynchronous work with the persisted experiment and job."""

    experiment: Experiment
    job: SubagentJob
    message: str


class SubagentMessage(BaseModel):
    """A user message for a running agent; its ID makes a repeated request return the first result."""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1)
    message_id: str = Field(min_length=1)


class SubagentStopAndSendReceipt(BaseModel):
    """The new run that received a message after its predecessor was stopped."""

    job: SubagentJob


class SubagentSteeringStatus(BaseModel):
    """Whether a run accepts live steering now, on which agent connection, or why not."""

    supported: bool
    connection_generation: int | None = None
    reason: str | None = None


class SubagentJobDetail(BaseModel):
    """Persisted subagent execution, its activity, and its live steering capability."""

    job: SubagentJob
    activity: list[SubagentActivity] = Field(default_factory=list)
    # Unanswered requests can be older than the latest activity page.
    pending_permissions: list[SubagentActivity] = Field(default_factory=list)
    steering_status: SubagentSteeringStatus


class SubagentPermissionDecision(BaseModel):
    """User-selected option for one pending ACP permission request."""

    option_id: str = Field(min_length=1)


class SubagentPermissionResolution(BaseModel):
    """Acknowledgement that a permission choice reached the subagent backend."""

    permission_id: str = Field(min_length=1)
    option_id: str = Field(min_length=1)
