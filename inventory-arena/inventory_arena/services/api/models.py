# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dashboard request and response models composed from owning services."""

from pydantic import BaseModel, ConfigDict, Field

from ..experiments import Experiment, ExperimentSubagent
from ..experiments.conversation import ConversationMessage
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
    is_awaiting_approval: bool = False


class ExperimentActivity(BaseModel):
    """Experiment conversation, artifacts, and linked worker executions."""

    experiment: ExperimentSummary
    messages: list[ConversationMessage] = Field(default_factory=list)
    developer_jobs: list[SubagentJob]
    evaluator_jobs: list[SubagentJob] = Field(default_factory=list)
    blocked_judge_items: list[JudgeInboxItem]
    plan_markdown: str | None = None
    report_markdown: str | None = None


class ExperimentDispatch(BaseModel):
    """Select a worker and optionally add instructions to the conversation."""

    model_config = ConfigDict(extra="forbid")

    subagent: ExperimentSubagent
    message: str | None = None
    message_id: str | None = None
    thread_id: str | None = None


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


class SubagentJobDetail(BaseModel):
    """Persisted subagent execution and its judge lifecycle state."""

    job: SubagentJob
    judge: JudgeInboxItem | None = None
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
