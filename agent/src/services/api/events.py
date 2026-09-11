"""API service events."""

from typing import ClassVar

from ..eventbus import AssistantEvent


class Stop(AssistantEvent):
    """The API service has stopped."""

    topic: ClassVar[str] = "api.stop"
