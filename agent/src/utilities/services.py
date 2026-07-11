"""Base service lifecycle helpers.

New Inventory Lab Assistant services should subclass `AssistantService`, provide
a `from_config` constructor, implement `reconcile` for startup state recovery,
and override `stop_all` when they own background tasks or external connections.
Services should own their private registry boundary; other components should use
narrow service methods instead of reaching into registry objects directly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Self

from .eventbus import AssistantEvent, EventBus, RemoveListener, ServiceStopped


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
