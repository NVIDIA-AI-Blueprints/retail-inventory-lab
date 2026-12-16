# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data types of the subagent service: jobs and their activity, what backends report, and lifecycle records."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, ClassVar, Literal, Self, TypeAlias, cast
from uuid import uuid4

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator


class ConversationMessage(BaseModel):
    """One attributed message, optionally linked to its worker run details."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(default_factory=lambda: f"message-{uuid4()}", min_length=1)
    author: str = Field(min_length=1)
    content: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    run_id: str | None = Field(default=None, min_length=1)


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
    resumed. ``arena_mcp`` adds the manager endpoint or the isolated judge endpoint.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    read_only: bool = False
    isolated: bool = False
    arena_mcp: Literal["judge", "manager"] | None = None

    @model_validator(mode="after")
    def _validate_arena_mcp(self) -> Self:
        # A run's credential is added when its session is created, so only fresh sessions can carry it.
        if self.arena_mcp == "judge" and not self.isolated:
            raise ValueError("The judge endpoint requires an isolated session")
        if self.arena_mcp == "manager" and self.isolated:
            raise ValueError("isolated sessions cannot use the manager endpoint")
        return self


class SessionSetupFailure(BaseModel):
    """Sanitized details of one failed attempt to open an agent session."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    operation: str
    category: str
    summary: str
    acp_code: int | None = None
    http_status: int | None = None
    transport_cause: str | None = None
    correlation_id: str | None = None
    retryable: bool = False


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
    session_setup_failures: list[SessionSetupFailure] = Field(
        default_factory=list, description="Sanitized session setup failures in attempt order."
    )
    return_code: int | None = Field(
        default=None, description="Exit code of an evaluation process, saved when it exits for restart recovery."
    )
    metrics: dict[str, float] | None = Field(
        default=None, description="Metrics returned by a completed evaluation run; other runs have none."
    )
    launch_metadata: dict[str, object] = Field(default_factory=dict)


class SubagentActivity(BaseModel):
    """Ephemeral, job-scoped activity shown while a subagent runs."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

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


# What a backend reports, and what a session is opened with.


SubagentBackendType: TypeAlias = Literal["acp", "process"]


SubagentRunState: TypeAlias = Literal["idle", "running", "closed", "unavailable"]


SubagentTurnState: TypeAlias = Literal["completed", "cancelled", "failed"]


@dataclass(frozen=True, slots=True)
class SubagentActivityUpdate:
    """Backend-neutral live update emitted for one active thread."""

    kind: SubagentActivityKind
    message: str
    tool_call_id: str | None = None
    tool_status: str | None = None
    permission_id: str | None = None
    permission_options: tuple[SubagentPermissionOption, ...] = field(default_factory=tuple)


SubagentActivitySink: TypeAlias = Callable[[str, SubagentActivityUpdate], None]


class SteeringStatus(StrEnum):
    """What became of one live steering message."""

    INJECTED = "injected"  # The adapter accepted it; the agent may read it now, later, or never.
    UNSUPPORTED = "unsupported"  # The agent cannot take steering; nothing was sent.
    NOT_DELIVERED = "not_delivered"  # The agent did not take it, for example because its turn ended.
    UNCONFIRMED = "unconfirmed"  # Sent, but the result is unknown; it must not be sent again automatically.
    PROTOCOL_MISMATCH = "protocol_mismatch"  # The agent started a turn that Arena does not own; steer it no more.


@dataclass(frozen=True, slots=True)
class SteeringResult:
    """Outcome of one steering attempt with a user-facing explanation."""

    status: SteeringStatus
    detail: str = ""


@dataclass(frozen=True, slots=True)
class SubagentStatus:
    """Current runtime status for a subagent backend."""

    name: str
    type: SubagentBackendType
    state: SubagentRunState
    active_thread_id: str | None = None
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class SubagentTurnResult:
    """Result returned when a subagent turn finishes.

    Only the evaluation process backend returns ``metrics``, and only for a
    completed turn.
    """

    thread_id: str
    state: SubagentTurnState
    output: str
    metrics: dict[str, float] | None = None


@dataclass(frozen=True, slots=True)
class SubagentMcpServer:
    """An HTTP MCP server that a backend adds to one new session.

    Header values can carry credentials, so they never appear in the repr.
    """

    name: str
    url: str
    headers: tuple[tuple[str, str], ...] = field(default=(), repr=False)


@dataclass(frozen=True, slots=True)
class SubagentSessionContext:
    """Options for one new backend session.

    ``cwd`` replaces the workspace root as the session's working directory,
    ``mcp_servers`` are added to that session only, and ``title`` names the
    session where the agent supports it. ``read_only`` selects the agent's
    read-only session mode where it has one. ``on_created`` receives the
    session ID as soon as the session exists, before the backend configures
    it, so activity reported during configuration can reach its run.
    ``on_exit`` receives the exit code of the process an evaluation session
    runs, as soon as it exits and before the backend reports the turn's result.
    """

    cwd: Path | None = None
    mcp_servers: tuple[SubagentMcpServer, ...] = ()
    title: str | None = None
    read_only: bool = False
    on_created: Callable[[str], None] | None = field(default=None, repr=False, compare=False)
    on_exit: Callable[[int], None] | None = field(default=None, repr=False, compare=False)


class SubagentReconciliationAction(StrEnum):
    """How a backend ends a job that was alive when Arena stopped."""

    COMPLETE = "COMPLETE"
    INTERRUPT = "INTERRUPT"


@dataclass(frozen=True, slots=True)
class SubagentReconciliation:
    """Typed backend decision for one persisted nonterminal job; ``COMPLETE`` carries the recovered result."""

    action: SubagentReconciliationAction
    reason: str
    result: SubagentTurnResult | None = None


# The evaluation runner's request and result.


def _json_number(value: object) -> float:
    """Reject coercible values and nonfinite numbers in reported metrics."""
    if type(value) not in (int, float):
        raise ValueError("Metric values must be finite JSON numbers")
    try:
        number = float(cast(int | float, value))
    except OverflowError:
        raise ValueError("Metric values must be finite JSON numbers") from None
    if not math.isfinite(number):
        raise ValueError("Metric values must be finite JSON numbers")
    return number


MetricValue = Annotated[float, BeforeValidator(_json_number)]


class EvaluationRequest(BaseModel):
    """Snapshot the command and experiment paths for one process invocation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(min_length=1)
    run_dir_path: Path
    src_dir_path: Path
    runner: list[str] = Field(min_length=1)
    log_path: Path

    @field_validator("runner")
    @classmethod
    def validate_runner_arguments(cls, value: list[str]) -> list[str]:
        """Keep command arguments literal, nonblank, and subprocess-compatible."""
        if any(not argument.strip() or "\x00" in argument for argument in value):
            raise ValueError("Evaluation runner arguments must be nonblank and contain no NUL bytes.")
        return value

    @property
    def response_path(self) -> Path:
        """Locate the captured stdout returned as the worker's final message."""
        return self.log_path.with_suffix(".response.txt")


class EvaluationResult(BaseModel):
    """The fields Arena reads from an evaluation's JSON final response.

    Runner-specific provenance remains in the saved response and is ignored
    here. Metric names and ranges are checked against the catalog by the
    experiment service.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    status: Literal["complete"]
    request_id: str = Field(min_length=1)
    metrics: dict[str, MetricValue]


# How a run's lifecycle changes, as the runner reports it to the service.


@dataclass(frozen=True, slots=True)
class SessionOpened:
    """Record the thread a run works in and, after a resume, the history that thread still lacks."""

    thread_id: str
    messages: list[ConversationMessage] | None = None


@dataclass(frozen=True, slots=True)
class SessionSetupFailed:
    """Persist a failed session-opening attempt, even when the job continues."""

    failure: SessionSetupFailure


@dataclass(frozen=True, slots=True)
class ProcessExited:
    """Record the exit code of the process an evaluation run launched."""

    return_code: int


@dataclass(frozen=True, slots=True)
class SubmissionStarted:
    """Record that backend submission may have created external work."""


@dataclass(frozen=True, slots=True)
class BackendObserved:
    """Record a job ending outside a finished turn: a stop, a backend failure, or a restart."""

    status: SubagentJobStatus
    response: str | None = None


@dataclass(frozen=True, slots=True)
class JobFinished:
    """Record a completed backend turn."""

    result: SubagentTurnResult


@dataclass(frozen=True, slots=True)
class PermissionStateChanged:
    """Record whether a running job is waiting for a user permission choice."""

    waiting: bool


SubagentLifecycleUpdate: TypeAlias = (
    SessionOpened | SessionSetupFailed | ProcessExited | SubmissionStarted
    | BackendObserved | JobFinished | PermissionStateChanged
)
