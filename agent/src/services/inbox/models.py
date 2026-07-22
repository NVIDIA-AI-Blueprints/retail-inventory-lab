"""Models for durable judge inbox state."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from ...agent.judge import JudgeDecision
from ...helpers import utc_now


class JudgeInboxItem(BaseModel):
    """Persist one subagent completion and its judge action progress."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    workspace_root: str = Field(min_length=1)
    sequence: int = Field(ge=1)
    payload: dict[str, object]
    decision: JudgeDecision | None = None
    applied_action_count: int = Field(default=0, ge=0)
    queued_at: datetime = Field(default_factory=utc_now)
    consumed_at: datetime | None = None
