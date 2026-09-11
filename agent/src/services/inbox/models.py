"""Models for durable judge inbox state."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import ClassVar, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field

JudgeBlockKind: TypeAlias = Literal[
    "judge_requested",
    "judge_error",
]


class JudgeBlock(BaseModel):
    """Describe why judge processing requires manual recovery."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    kind: JudgeBlockKind
    message: str = Field(min_length=1)
    error_type: str | None = Field(default=None, min_length=1)
    blocked_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

class JudgeInboxItem(BaseModel):
    """Persist one subagent completion and its judge action progress."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    sequence: int = Field(ge=1)
    payload: dict[str, object]
    decision: dict[str, object] | None = Field(default=None, exclude=True)
    decision_revision: int = Field(default=0, ge=0)
    applied_action_count: int = Field(default=0, ge=0, exclude=True)
    correction_attempts: int = Field(default=0, ge=0, exclude=True)
    correction: dict[str, object] | None = Field(default=None, exclude=True)
    block: JudgeBlock | None = None
    queued_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    consumed_at: datetime | None = None
