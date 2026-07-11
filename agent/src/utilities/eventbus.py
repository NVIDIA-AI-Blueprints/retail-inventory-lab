"""In-memory event bus utilities."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from enum import StrEnum
from fnmatch import fnmatchcase
from inspect import isawaitable
from typing import ClassVar, TypeAlias

EventTopics: TypeAlias = str
EventCallback: TypeAlias = Callable[["AssistantEvent"], Awaitable[None] | None]
EventFilter: TypeAlias = Callable[["AssistantEvent"], bool]
RemoveListener: TypeAlias = Callable[[], None]


class EventDomains(StrEnum):
    """Top-level assistant event domains."""

    SUBAGENTS = "subagents"
    EXPERIMENTS = "experiments"
    CORE = "core"


@dataclass(frozen=True, slots=True)
class AssistantEvent:
    """Event published by Inventory Lab Assistant services."""

    topic: ClassVar[EventTopics]
    payload: dict[str, object] = field(default_factory=dict)

    @property
    def domain(self) -> EventDomains:
        """Return the event domain from its topic."""
        return EventDomains(self.topic.split(".", maxsplit=1)[0])

    def publish(self, event_bus: EventBus) -> None:
        """Publish this event to a bus."""
        event_bus.publish(self)


class Shutdown(AssistantEvent):
    """Signal all parts of the application to shutdown."""
    topic = "core.shutdown"


@dataclass(frozen=True, slots=True)
class _Listener:
    """Registered event listener."""

    topic_glob: str
    callback: EventCallback
    event_filter: EventFilter | None = None

    def accepts(self, event: AssistantEvent) -> bool:
        """Return whether this listener accepts an event."""
        if not fnmatchcase(event.topic, self.topic_glob):
            return False
        return self.event_filter is None or self.event_filter(event)


class EventBus:
    """In-memory event bus that schedules matching listener callbacks."""

    def __init__(self) -> None:
        self._listeners: list[_Listener] = []
        self._tasks: set[asyncio.Task[None]] = set()

    def listen(
        self,
        topic_glob: str,
        callback: EventCallback,
        *,
        event_filter: EventFilter | None = None,
    ) -> RemoveListener:
        """Listen for events matching a topic glob and return an unsubscribe callback."""
        listener = _Listener(topic_glob=topic_glob, callback=callback, event_filter=event_filter)
        self._listeners.append(listener)

        def remove_listener() -> None:
            _remove_listener(self._listeners, listener)

        return remove_listener

    def publish(self, event: AssistantEvent) -> None:
        """Publish an event to matching listeners without awaiting callbacks."""
        for listener in tuple(self._listeners):
            if listener.accepts(event):
                task = asyncio.create_task(self._run_listener(listener, event))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)

    async def wait_for_callbacks(self) -> None:
        """Wait for all currently scheduled callbacks to finish."""
        while self._tasks:
            await asyncio.gather(*self._tasks)

    async def _run_listener(self, listener: _Listener, event: AssistantEvent) -> None:
        """Run a listener callback."""
        result = listener.callback(event)
        if isawaitable(result):
            await result


def _remove_listener(listeners: list[_Listener], listener: _Listener) -> None:
    """Remove a listener if it is still registered."""
    with suppress(ValueError):
        listeners.remove(listener)
