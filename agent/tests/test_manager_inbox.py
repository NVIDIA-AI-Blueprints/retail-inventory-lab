"""Tests for durable manager completion coordination."""

from __future__ import annotations

import asyncio
from pathlib import Path

from eventbus_test_utils import wait_for_callbacks
from inventory_agent.agent.inbox import ManagerInboxItem, ManagerInboxService, ManagerTurnEnd
from inventory_agent.subagents.events import JobEnd
from inventory_agent.utilities.eventbus import EventBus


def _job_end(run_id: str, *, thread_id: str = "assistant-thread-1") -> JobEnd:
    """Build one routed terminal subagent event."""
    return JobEnd(
        {
            "run_id": run_id,
            "subagent": "developer",
            "status": "DONE",
            "launch_metadata": {
                "assistant_thread_id": thread_id,
                "assistant_workspace_root": "/workspace",
            },
        }
    )


async def _wait_for_inbox(service: ManagerInboxService) -> None:
    """Wait until every scheduled inbox consumer finishes."""
    while service._thread_tasks:
        await asyncio.gather(*tuple(service._thread_tasks.values()), return_exceptions=True)


def test_manager_inbox_serializes_fifo_completions_after_user_turn(tmp_path: Path) -> None:
    """Completion events wait for the active user turn and run in FIFO order."""

    async def scenario() -> None:
        event_bus = EventBus()
        consumed: list[str] = []
        responses: list[ManagerTurnEnd] = []

        async def run_completion(item: ManagerInboxItem) -> str:
            consumed.append(item.event_id)
            return f"handled {item.event_id}"

        service = ManagerInboxService.from_config(
            run_completion=run_completion,
            event_bus=event_bus,
            registry_path=tmp_path / "inbox",
        )
        event_bus.listen(ManagerTurnEnd.topic, lambda event: responses.append(event))
        await service.start()

        async with service.thread_turn("assistant-thread-1"):
            _job_end("run-1").publish(event_bus)
            _job_end("run-2").publish(event_bus)
            await wait_for_callbacks(event_bus)
            await asyncio.sleep(0)
            assert consumed == []

        await _wait_for_inbox(service)
        await wait_for_callbacks(event_bus)

        assert consumed == ["run-1", "run-2"]
        assert [event.content for event in responses] == ["handled run-1", "handled run-2"]
        assert service.list_pending() == []

        # Duplicate terminal notifications remain idempotent after consumption.
        _job_end("run-1").publish(event_bus)
        await wait_for_callbacks(event_bus)
        await _wait_for_inbox(service)
        assert consumed == ["run-1", "run-2"]
        await service.close()

    asyncio.run(scenario())


def test_manager_inbox_retries_unconsumed_completion_after_restart(tmp_path: Path) -> None:
    """A failed completion remains durable and is retried during reconciliation."""

    async def scenario() -> None:
        registry_path = tmp_path / "inbox"
        first_bus = EventBus()

        async def fail_completion(item: ManagerInboxItem) -> str:
            raise RuntimeError(f"failed {item.event_id}")

        first_service = ManagerInboxService.from_config(
            run_completion=fail_completion,
            event_bus=first_bus,
            registry_path=registry_path,
        )
        await first_service.start()
        _job_end("run-1").publish(first_bus)
        await wait_for_callbacks(first_bus)
        await _wait_for_inbox(first_service)
        assert [item.event_id for item in first_service.list_pending()] == ["run-1"]
        await first_service.close()

        consumed: list[str] = []

        async def complete(item: ManagerInboxItem) -> str:
            consumed.append(item.event_id)
            return "done"

        second_service = ManagerInboxService.from_config(
            run_completion=complete,
            event_bus=EventBus(),
            registry_path=registry_path,
        )
        await second_service.start()
        await _wait_for_inbox(second_service)

        assert consumed == ["run-1"]
        assert second_service.list_pending() == []
        await second_service.close()

    asyncio.run(scenario())
