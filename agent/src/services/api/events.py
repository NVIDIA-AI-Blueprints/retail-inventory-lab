"""API service events."""

from ..eventbus import AssistantEvent


class Stop(AssistantEvent):
    """The API service has stopped."""

    topic = "api.stop"
