"""Models for durable judge inbox state and runtime activity."""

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


class JudgeActivity:
    """Track judge graph invocations active in this core process."""

    def __init__(self) -> None:
        self._active_events: dict[str, str] = {}

    def start(self, item: JudgeInboxItem) -> None:
        """Mark one inbox event as actively being judged."""
        self._active_events[item.event_id] = item.experiment_id

    def finish(self, event_id: str) -> None:
        """Remove one completed or failed judge invocation."""
        self._active_events.pop(event_id, None)

    def is_judging(self, experiment_id: str) -> bool:
        """Return whether a judge graph is evaluating an experiment now."""
        return experiment_id in self._active_events.values()
