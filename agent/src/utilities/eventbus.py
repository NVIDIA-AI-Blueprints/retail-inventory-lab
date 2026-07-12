"""In-memory event bus and service lifecycle utilities."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from enum import StrEnum
from fnmatch import fnmatchcase
from inspect import isawaitable
from typing import Any, ClassVar, Self, TypeAlias

EventTopics: TypeAlias = str
EventType: TypeAlias = type["AssistantEvent"]
EventSelector: TypeAlias = EventTopics | EventType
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

    @property
    def description(self) -> str:
        """Return a human-readable event description."""
        return self.topic

    def publish(self, event_bus: EventBus) -> None:
        """Publish this event to a bus."""
        event_bus.publish(self)


class Shutdown(AssistantEvent):
    """Signal all parts of the application to shutdown."""

    topic = "core.shutdown"


class ServiceStopped(AssistantEvent):
    """Signal that an application service has stopped."""

    topic = "core.service-stopped"


class CheckpointerStopped(AssistantEvent):
    """Signal that the application checkpointer has stopped."""

    topic = "core.checkpointer-stopped"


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

    def wait_for(
        self,
        event_selector: EventSelector,
        *,
        event_filter: EventFilter | None = None,
        service_name: str | None = None,
    ) -> asyncio.Future[AssistantEvent]:
        """Return a future for the next event matching the topic and optional filter."""
        loop = asyncio.get_running_loop()
        future: asyncio.Future[AssistantEvent] = loop.create_future()

        def resolve(event: AssistantEvent) -> None:
            if not future.done():
                future.set_result(event)

        remove_listener = self.listen(
            _event_selector_topic(event_selector),
            resolve,
            event_filter=_combined_event_filter(event_filter, service_name),
        )

        def remove_when_done(_future: asyncio.Future[AssistantEvent]) -> None:
            remove_listener()

        future.add_done_callback(remove_when_done)
        return future

    async def wait_for_callbacks(self) -> None:
        """Wait for all currently scheduled callbacks to finish."""
        while self._tasks:
            await asyncio.gather(*self._tasks)

    async def _run_listener(self, listener: _Listener, event: AssistantEvent) -> None:
        """Run a listener callback."""
        result = listener.callback(event)
        if isawaitable(result):
            await result


class AssistantService(ABC):
    """Base class for assistant services with startup and shutdown hooks."""

    service_name: ClassVar[str | None] = None
    event_sub_topic_glob: ClassVar[str | None] = None

    def __init__(self, *, event_bus: EventBus | None = None) -> None:
        self._event_bus = event_bus
        self._remove_event_listener: RemoveListener | None = None
        self._remove_shutdown_listener: RemoveListener | None = None
        self._started = False
        if self._event_bus is not None and self.event_sub_topic_glob is not None:
            self._remove_event_listener = self._event_bus.listen(
                self.event_sub_topic_glob,
                self.handle_events,
            )
        if self._event_bus is not None:
            self._remove_shutdown_listener = self._event_bus.listen(
                "core.shutdown",
                self._shutdown_handler,
            )

    @classmethod
    @abstractmethod
    def from_config(cls, *args: Any, **kwargs: Any) -> Self:
        """Create the service from configuration values."""
        raise NotImplementedError

    async def start(self) -> None:
        """Start the service and reconcile its persisted state once."""
        if self._started:
            return
        self._started = True
        await self.reconcile()

    @abstractmethod
    async def reconcile(self) -> object:
        """Reconcile the service's own persisted state after startup."""

    async def close(self) -> None:
        """Unsubscribe lifecycle listeners and stop service-owned work."""
        if self._remove_event_listener is not None:
            self._remove_event_listener()
            self._remove_event_listener = None
        if self._remove_shutdown_listener is not None:
            self._remove_shutdown_listener()
            self._remove_shutdown_listener = None
        await self.stop_all()
        if self._event_bus is not None:
            ServiceStopped({"service": self._stopped_service_name()}).publish(self._event_bus)

    async def stop_all(self) -> None:
        """Stop service-owned work before shutdown."""
        return None

    async def handle_events(self, event: AssistantEvent) -> None:
        """Handle subscribed service events."""
        return None

    async def _shutdown_handler(self, event: AssistantEvent) -> None:
        """Handle core shutdown events."""
        await self.close()

    def _stopped_service_name(self) -> str:
        """Return the stable service name used in lifecycle events."""
        return self.service_name or type(self).__name__


def _remove_listener(listeners: list[_Listener], listener: _Listener) -> None:
    """Remove a listener if it is still registered."""
    with suppress(ValueError):
        listeners.remove(listener)


def _event_selector_topic(event_selector: EventSelector) -> EventTopics:
    """Return the topic string for an event selector."""
    if isinstance(event_selector, str):
        return event_selector
    return event_selector.topic


def _combined_event_filter(event_filter: EventFilter | None, service_name: str | None) -> EventFilter | None:
    """Return an event filter combining a custom filter and service name."""
    if event_filter is None and service_name is None:
        return None

    def combined_filter(event: AssistantEvent) -> bool:
        if service_name is not None and event.payload.get("service") != service_name:
            return False
        return event_filter is None or event_filter(event)

    return combined_filter
