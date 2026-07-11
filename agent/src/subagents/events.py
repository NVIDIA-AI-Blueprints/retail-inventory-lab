"""Subagent service events."""

from ..utilities.eventbus import AssistantEvent

_EVENT_DOMAIN = "subagents"


class JobQueue(AssistantEvent):
    """A subagent job was queued."""

    topic = f"{_EVENT_DOMAIN}.job-queue"


class JobEnd(AssistantEvent):
    """A subagent job reached a terminal state."""

    topic = f"{_EVENT_DOMAIN}.job-end"


class JobStart(AssistantEvent):
    """A subagent job started running."""

    topic = f"{_EVENT_DOMAIN}.job-start"


class JobStop(AssistantEvent):
    """A subagent job was asked to stop."""

    topic = f"{_EVENT_DOMAIN}.job-stop"

