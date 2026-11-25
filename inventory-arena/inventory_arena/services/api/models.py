# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dashboard request and response models composed from owning services."""

from pydantic import BaseModel, ConfigDict, Field

from ..experiments import Experiment, ExperimentStatus
from ..experiments.conversation import ConversationMessage
from ..subagents import SubagentActivity, SubagentJob


class ServiceStatus(BaseModel):
    """Health or readiness state returned by the API service."""

    status: str


class ExperimentSummary(Experiment):
    """Experiment record with its live work, review, block, and approval state."""

    is_running: bool = False
    is_judging: bool = False
    is_blocked: bool = False
    is_awaiting_approval: bool = False


class ExperimentActivity(BaseModel):
    """Experiment conversation, artifacts, and the runs of each agent stage."""

    experiment: ExperimentSummary
    messages: list[ConversationMessage] = Field(default_factory=list)
    developer_jobs: list[SubagentJob] = Field(default_factory=list)
    evaluator_jobs: list[SubagentJob] = Field(default_factory=list)
    judge_jobs: list[SubagentJob] = Field(default_factory=list)
    plan_markdown: str | None = None
    report_markdown: str | None = None


class ExperimentMove(BaseModel):
    """Move an experiment to a column, optionally adding a message for its next run."""

    model_config = ConfigDict(extra="forbid")

    column: ExperimentStatus
    message: str | None = None
    message_id: str | None = None


class ExperimentMessageCreate(BaseModel):
    """Add one user message without starting a worker."""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1)
    message_id: str | None = None


class ExperimentMoveReceipt(BaseModel):
    """The moved experiment and the run its new column started, if any."""

    experiment: ExperimentSummary
    job: SubagentJob | None = None


class SubagentJobDetail(BaseModel):
    """Persisted subagent execution and its activity."""

    job: SubagentJob
    activity: list[SubagentActivity] = Field(default_factory=list)
    # Unanswered requests can be older than the latest activity page.
    pending_permissions: list[SubagentActivity] = Field(default_factory=list)


class SubagentPermissionDecision(BaseModel):
    """User-selected option for one pending ACP permission request."""

    option_id: str = Field(min_length=1)


class SubagentPermissionResolution(BaseModel):
    """Acknowledgement that a permission choice reached the subagent backend."""

    permission_id: str = Field(min_length=1)
    option_id: str = Field(min_length=1)
