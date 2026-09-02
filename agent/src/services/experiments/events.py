"""Experiment service events."""

from __future__ import annotations

from ..eventbus import AssistantEvent

_EVENT_DOMAIN = "experiments"


class ExperimentCreated(AssistantEvent):
    """An experiment record was created."""

    topic = f"{_EVENT_DOMAIN}.created"

    @property
    def description(self) -> str:
        """Return a display description for this event."""
        name = self.text_value("name", "experiment")
        experiment_id = self.text_value("id")
        return f"Experiment created: {name}{_id_fragment(experiment_id)}."


class ExperimentUpdated(AssistantEvent):
    """An experiment's editable metadata changed."""

    topic = f"{_EVENT_DOMAIN}.updated"

    @property
    def description(self) -> str:
        """Return a display description for this event."""
        experiment_id = self.text_value("id")
        return f"Experiment updated{_id_fragment(experiment_id)}."


class ExperimentDeleted(AssistantEvent):
    """An experiment record was removed without deleting its artifacts."""

    topic = f"{_EVENT_DOMAIN}.deleted"

    @property
    def description(self) -> str:
        """Return a display description for this event."""
        experiment_id = self.text_value("id")
        return f"Experiment deleted{_id_fragment(experiment_id)}."


class ExperimentStatusChanged(AssistantEvent):
    """An experiment lifecycle status changed."""

    topic = f"{_EVENT_DOMAIN}.status-changed"

    @property
    def description(self) -> str:
        """Return a display description for this event."""
        experiment_id = self.text_value("id")
        status = self.text_value("status", "UNKNOWN")
        return f"Experiment status changed{_id_fragment(experiment_id)} to {status}."


class ExperimentResultsChanged(AssistantEvent):
    """An experiment's evaluation results changed."""

    topic = f"{_EVENT_DOMAIN}.results-changed"


class Stop(AssistantEvent):
    """The experiment service has stopped."""

    topic = f"{_EVENT_DOMAIN}.stop"


def _id_fragment(experiment_id: str | None) -> str:
    """Return a parenthetical experiment id fragment."""
    return f" ({experiment_id})" if experiment_id else ""
