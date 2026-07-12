"""Tests for generic event bus utilities."""

from __future__ import annotations

import asyncio
import re

import pytest

from inventory_lab_assistant.utilities import nested_get
from inventory_lab_assistant.utilities.eventbus import AssistantEvent, EventBus, EventDomains, ServiceStopped


class _ExperimentNew(AssistantEvent):
    topic = "experiments.new"


class _ExperimentComplete(AssistantEvent):
    topic = "experiments.complete"


class _SubagentJobQueue(AssistantEvent):
    topic = "subagents.job-queue"


class _SubagentJobEnd(AssistantEvent):
    topic = "subagents.job-end"


class _CoreShutdown(AssistantEvent):
    topic = "core.shutdown"


def test_event_bus_fires_topic_listeners() -> None:
    """EventBus delivers events to listeners for an exact topic."""

    async def run_bus() -> None:
        bus = EventBus()
        received: list[AssistantEvent] = []
        event = _ExperimentNew(payload={"experiment_id": "exp-1"})

        bus.listen("experiments.new", received.append)
        bus.publish(event)
        await bus.wait_for_callbacks()

        assert received == [event]
        assert event.domain is EventDomains.EXPERIMENTS

    asyncio.run(run_bus())


def test_assistant_event_has_default_description() -> None:
    """AssistantEvent provides a generic human-readable description."""
    event = _ExperimentNew()

    assert event.description == "experiments.new"


def test_nested_get_returns_nested_values() -> None:
    """nested_get returns a value from a nested dictionary path."""
    value = nested_get(
        {"launch_metadata": {"assistant_thread_id": "thread-1"}},
        ("launch_metadata", "assistant_thread_id"),
    )

    assert value == "thread-1"


def test_nested_get_returns_none_for_missing_or_none_path() -> None:
    """nested_get returns None when a path is absent."""
    assert nested_get(None, ("launch_metadata", "assistant_thread_id")) is None
    assert nested_get({}, ("launch_metadata", "assistant_thread_id")) is None
    assert nested_get({"launch_metadata": {}}, ("launch_metadata", "assistant_thread_id")) is None


def test_nested_get_raises_for_non_dict_intermediate_value() -> None:
    """nested_get raises a clear error when a nested value is not a dictionary."""
    with pytest.raises(
        ValueError,
        match=re.escape(
            "nested value at launch_metadata is not a dict as expected while looking for "
            "launch_metadata.assistant_thread_id"
        ),
    ):
        nested_get({"launch_metadata": "bad"}, ("launch_metadata", "assistant_thread_id"))


def test_event_bus_fires_glob_listeners() -> None:
    """EventBus delivers events to listeners for a matching topic glob."""

    async def run_bus() -> None:
        bus = EventBus()
        core_events: list[AssistantEvent] = []
        subagent_events: list[AssistantEvent] = []

        bus.listen("core.*", core_events.append)
        bus.listen("subagents.*", subagent_events.append)
        bus.publish(_SubagentJobQueue())
        bus.publish(_CoreShutdown())
        await bus.wait_for_callbacks()

        assert core_events == [_CoreShutdown()]
        assert subagent_events == [_SubagentJobQueue()]

    asyncio.run(run_bus())


def test_event_bus_filters_before_scheduling_callbacks() -> None:
    """EventBus applies listener filters before scheduling callbacks."""

    async def run_bus() -> None:
        bus = EventBus()
        received: list[AssistantEvent] = []

        bus.listen(
            "subagents.*",
            received.append,
            event_filter=lambda event: event.payload.get("run_id") == "run-1",
        )
        bus.publish(_SubagentJobEnd(payload={"run_id": "run-2"}))
        bus.publish(_SubagentJobEnd(payload={"run_id": "run-1"}))
        await bus.wait_for_callbacks()

        assert received == [_SubagentJobEnd(payload={"run_id": "run-1"})]

    asyncio.run(run_bus())


def test_event_bus_remove_listener_unsubscribes() -> None:
    """Removing a listener prevents future callback scheduling."""

    async def run_bus() -> None:
        bus = EventBus()
        received: list[AssistantEvent] = []
        remove = bus.listen("core.shutdown", received.append)
        remove()

        bus.publish(_CoreShutdown())
        await bus.wait_for_callbacks()

        assert received == []

    asyncio.run(run_bus())


def test_event_bus_awaits_async_callbacks() -> None:
    """EventBus schedules and awaits async callbacks."""

    async def run_bus() -> None:
        bus = EventBus()
        received: list[str] = []

        async def callback(event: AssistantEvent) -> None:
            received.append(event.topic)

        bus.listen("experiments.complete", callback)
        bus.publish(_ExperimentComplete())
        await bus.wait_for_callbacks()

        assert received == ["experiments.complete"]

    asyncio.run(run_bus())


def test_event_bus_waits_for_matching_event() -> None:
    """EventBus.wait_for returns the next event matching a topic and filter."""

    async def run_bus() -> None:
        bus = EventBus()
        waiter = bus.wait_for("subagents.*", event_filter=lambda event: event.payload.get("run_id") == "run-1")

        bus.publish(_SubagentJobEnd(payload={"run_id": "run-2"}))
        bus.publish(_SubagentJobEnd(payload={"run_id": "run-1"}))

        assert await waiter == _SubagentJobEnd(payload={"run_id": "run-1"})

    asyncio.run(run_bus())


def test_event_bus_waits_for_event_class() -> None:
    """EventBus.wait_for accepts event classes as selectors."""

    async def run_bus() -> None:
        bus = EventBus()
        waiter = bus.wait_for(_SubagentJobEnd)

        event = _SubagentJobEnd(payload={"run_id": "run-1"})
        event.publish(bus)

        assert await waiter == event

    asyncio.run(run_bus())


def test_event_bus_waits_for_service_name() -> None:
    """EventBus.wait_for can filter service lifecycle events by service name."""

    async def run_bus() -> None:
        bus = EventBus()
        waiter = bus.wait_for(ServiceStopped, service_name="subagents")

        ServiceStopped({"service": "experiments"}).publish(bus)
        ServiceStopped({"service": "subagents"}).publish(bus)

        assert await waiter == ServiceStopped({"service": "subagents"})

    asyncio.run(run_bus())
