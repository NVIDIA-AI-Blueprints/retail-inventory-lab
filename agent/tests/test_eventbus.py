"""Tests for generic event bus utilities."""

from __future__ import annotations

import asyncio
import logging
import re

import pytest

from eventbus_test_utils import wait_for_callbacks
from inventory_lab_assistant.utilities import nested_get
from inventory_lab_assistant.utilities.eventbus import AssistantEvent, AssistantService, EventBus, EventDomains


class _ExperimentNew(AssistantEvent):
    topic = "experiments.new"


class _ExperimentComplete(AssistantEvent):
    topic = "experiments.complete"


class _SubagentJobScheduled(AssistantEvent):
    topic = "subagents.job-scheduled"


class _SubagentJobEnd(AssistantEvent):
    topic = "subagents.job-end"


class _CoreShutdown(AssistantEvent):
    topic = "core.shutdown"


class _TestService(AssistantService):
    """Minimal service used to validate shared lifecycle behavior."""

    service_name = "test"

    @classmethod
    def from_config(cls) -> _TestService:
        """Build a test service without configuration."""
        return cls()


def test_service_close_publishes_standard_stop_event() -> None:
    """AssistantService publishes its standard stop event after closing."""

    async def run() -> None:
        event_bus = EventBus()
        service = _TestService(event_bus=event_bus)
        stopped = event_bus.wait_for("test.stop")

        await service.close()

        assert (await stopped).topic == "test.stop"

    asyncio.run(run())


def test_event_bus_fires_topic_listeners() -> None:
    """EventBus delivers events to listeners for an exact topic."""

    async def run_bus() -> None:
        bus = EventBus()
        received: list[AssistantEvent] = []
        event = _ExperimentNew(payload={"experiment_id": "exp-1"})

        bus.listen("experiments.new", received.append)
        bus.publish(event)
        await wait_for_callbacks(bus)

        assert received == [event]
        assert event.domain is EventDomains.EXPERIMENTS

    asyncio.run(run_bus())


def test_event_bus_publishes_topic_strings() -> None:
    """EventBus converts a topic string into a generic event."""

    async def run_bus() -> None:
        bus = EventBus()
        event_future = bus.wait_for("test.stop")

        bus.publish("test.stop")

        assert (await event_future).topic == "test.stop"

    asyncio.run(run_bus())


def test_event_bus_logs_every_published_topic(caplog: pytest.LogCaptureFixture) -> None:
    """EventBus logs event topics without serializing their payloads."""
    event = _ExperimentNew(payload={"prompt": "do not log this"})

    with caplog.at_level(logging.INFO, logger="inventory_lab_assistant.utilities.eventbus"):
        EventBus().publish(event)

    assert "Published event experiments.new" in caplog.text
    assert "do not log this" not in caplog.text


def test_assistant_event_has_default_description() -> None:
    """AssistantEvent provides a generic human-readable description."""
    event = _ExperimentNew()

    assert event.description == "experiments.new"


def test_assistant_event_returns_text_payload_values() -> None:
    """AssistantEvent normalizes optional text payload access."""
    event = _ExperimentNew({"name": "baseline", "empty": "", "count": 1})

    assert event.text_value("name") == "baseline"
    assert event.text_value("empty", "fallback") == "fallback"
    assert event.text_value("count") is None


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
        bus.publish(_SubagentJobScheduled())
        bus.publish(_CoreShutdown())
        await wait_for_callbacks(bus)

        assert core_events == [_CoreShutdown()]
        assert subagent_events == [_SubagentJobScheduled()]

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
        await wait_for_callbacks(bus)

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
        await wait_for_callbacks(bus)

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
        await wait_for_callbacks(bus)

        assert received == ["experiments.complete"]

    asyncio.run(run_bus())


def test_event_bus_logs_listener_failures(caplog: pytest.LogCaptureFixture) -> None:
    """EventBus reports failures from fire-and-forget listener tasks."""

    async def run_bus() -> None:
        bus = EventBus()

        async def fail_callback(event: AssistantEvent) -> None:
            raise RuntimeError("listener failed")

        bus.listen("experiments.complete", fail_callback)
        bus.publish(_ExperimentComplete())
        await asyncio.gather(*tuple(bus._tasks), return_exceptions=True)

    with caplog.at_level(logging.ERROR, logger="inventory_lab_assistant.utilities.eventbus"):
        asyncio.run(run_bus())

    assert "Event listener failed for topic experiments.complete" in caplog.text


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
