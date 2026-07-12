"""Experiment service events."""

from __future__ import annotations

from ..utilities.eventbus import AssistantEvent

_EVENT_DOMAIN = "experiments"


class ExperimentCreated(AssistantEvent):
    """An experiment record was created."""

    topic = f"{_EVENT_DOMAIN}.created"

    @property
    def description(self) -> str:
        """Return a display description for this event."""
        name = _event_text_value(self, "name") or "experiment"
        experiment_id = _event_text_value(self, "id")
        return f"Experiment created: {name}{_id_fragment(experiment_id)}."


class ExperimentUpdated(AssistantEvent):
    """An experiment record was updated."""

    topic = f"{_EVENT_DOMAIN}.updated"

    @property
    def description(self) -> str:
        """Return a display description for this event."""
        experiment_id = _event_text_value(self, "id")
        return f"Experiment updated{_id_fragment(experiment_id)}."


class ExperimentStatusChanged(AssistantEvent):
    """An experiment lifecycle status changed."""

    topic = f"{_EVENT_DOMAIN}.status-changed"

    @property
    def description(self) -> str:
        """Return a display description for this event."""
        experiment_id = _event_text_value(self, "id")
        status = _event_text_value(self, "status") or "UNKNOWN"
        return f"Experiment status changed{_id_fragment(experiment_id)} to {status}."


class Stop(AssistantEvent):
    """The experiment service has stopped."""

    topic = f"{_EVENT_DOMAIN}.stop"


def _event_text_value(event: AssistantEvent, key: str) -> str | None:
    """Return a scalar event payload value as text."""
    value = event.payload.get(key)
    if isinstance(value, str) and value:
        return value
    return None


def _id_fragment(experiment_id: str | None) -> str:
    """Return a parenthetical experiment id fragment."""
    return f" ({experiment_id})" if experiment_id else ""
