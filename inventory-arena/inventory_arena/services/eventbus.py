# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-memory event bus and service lifecycle utilities."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import partial
from inspect import isawaitable
from typing import Any, ClassVar, Self, TypeAlias, final

EventTopics: TypeAlias = str
EventType: TypeAlias = type["AssistantEvent"]
EventSelector: TypeAlias = EventTopics | EventType
EventCallback: TypeAlias = Callable[["AssistantEvent"], Awaitable[None] | None]
EventFilter: TypeAlias = Callable[["AssistantEvent"], bool]
RemoveListener: TypeAlias = Callable[[], None]

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AssistantEvent:
    """Event published by Inventory Agent services."""

    topic: ClassVar[str] = ""
    payload: dict[str, object] = field(default_factory=dict)

    def text_value(self, key: str, default: str | None = None) -> str | None:
        """Return a non-empty string payload value or the supplied default."""
        value = self.payload.get(key)
        return value if isinstance(value, str) and value else default

    def publish(self, event_bus: EventBus) -> None:
        """Publish this event to a bus."""
        event_bus.publish(self)


class Shutdown(AssistantEvent):
    """Signal all parts of the application to shutdown."""

    topic: ClassVar[str] = "core.shutdown"


@dataclass(frozen=True, slots=True)
class _TopicEvent(AssistantEvent):
    """Generic event created from a published topic string."""

    topic: str = ""  # type: ignore[misc]  # pyright: ignore[reportIncompatibleVariableOverride]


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
            with suppress(ValueError):
                self._listeners.remove(listener)

        return remove_listener

    def publish(self, event: AssistantEvent | EventTopics) -> None:
        """Publish an event to matching listeners without awaiting callbacks."""
        if isinstance(event, str):
            event = _TopicEvent(topic=event)
        _LOGGER.info("Published event %s.", event.topic)
        for listener in tuple(self._listeners):
            if listener.accepts(event):
                task = asyncio.create_task(self._run_listener(listener, event))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
                task.add_done_callback(partial(self._log_listener_failure, topic=event.topic))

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

        if not isinstance(event_selector, str):
            event_selector = event_selector.topic

        remove_listener = self.listen(
            event_selector,
            resolve,
            event_filter=_combined_event_filter(event_filter, service_name),
        )

        def remove_when_done(_future: asyncio.Future[AssistantEvent]) -> None:
            remove_listener()

        future.add_done_callback(remove_when_done)
        return future

    async def _run_listener(self, listener: _Listener, event: AssistantEvent) -> None:
        """Run a listener callback."""
        result = listener.callback(event)
        if isawaitable(result):
            await result

    def _log_listener_failure(self, task: asyncio.Task[None], topic: str) -> None:
        """Log an event-listener failure after its task completes."""
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            _LOGGER.error(
                "Event listener failed for topic %s.",
                topic,
                exc_info=(type(error), error, error.__traceback__),
            )


class ApplicationService(ABC):
    """Base class for application services with startup and shutdown hooks."""

    service_name: ClassVar[str]
    event_sub_topic_glob: ClassVar[str | None] = None

    def __init__(self, *, event_bus: EventBus | None = None) -> None:
        self._event_bus: EventBus | None = event_bus
        self._remove_event_listener: RemoveListener | None = None
        self._remove_shutdown_listener: RemoveListener | None = None
        self._started: bool = False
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
    def from_config(
        cls,
        *args: Any,  # pyright: ignore[reportAny, reportExplicitAny]
        **kwargs: Any,  # pyright: ignore[reportAny, reportExplicitAny]
    ) -> Self:
        """Create the service from backend-specific configuration values."""
        raise NotImplementedError

    async def start(self) -> None:
        """Start the service and reconcile its persisted state once."""
        if self._started:
            return
        _LOGGER.info("Starting service %s.", self.service_name)
        await self.reconcile()
        await self.start_all()
        self._started = True
        _LOGGER.info("Service %s started.", self.service_name)

    async def reconcile(self) -> None:
        """Reconcile the service's persisted state, or do nothing by default."""
        return None

    async def start_all(self) -> None:
        """Start service-owned work before reporting the service as started."""
        return None

    @final
    async def close(self) -> None:
        """Unsubscribe listeners, stop service-owned work, and publish completion."""
        _LOGGER.info("Stopping service %s.", self.service_name)
        if self._remove_event_listener is not None:
            self._remove_event_listener()
            self._remove_event_listener = None
        if self._remove_shutdown_listener is not None:
            self._remove_shutdown_listener()
            self._remove_shutdown_listener = None
        await self.stop_all()
        if self._event_bus is not None:
            self._event_bus.publish(f"{self.service_name}.stop")
        _LOGGER.info("Service %s stopped.", self.service_name)

    async def stop_all(self) -> None:
        """Stop service-owned work before shutdown."""
        return None

    async def handle_events(self, _event: AssistantEvent) -> None:
        """Handle subscribed service events."""
        return None

    async def _shutdown_handler(self, _event: AssistantEvent) -> None:
        """Handle core shutdown events."""
        await self.close()


def _combined_event_filter(event_filter: EventFilter | None, service_name: str | None) -> EventFilter | None:
    """Return an event filter combining a custom filter and service name."""
    if event_filter is None and service_name is None:
        return None

    def combined_filter(event: AssistantEvent) -> bool:
        if service_name is not None and event.payload.get("service") != service_name:
            return False
        return event_filter is None or event_filter(event)

    return combined_filter
