"""API service events."""

from ..utilities.eventbus import AssistantEvent


class Stop(AssistantEvent):
    """The API service has stopped."""

    topic = "api.stop"
