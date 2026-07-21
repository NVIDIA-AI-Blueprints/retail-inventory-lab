"""Durable manager completion inbox and per-thread wake-up coordination."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import TypeAlias

from pydantic import BaseModel, ConfigDict, Field

from ..config import MANAGER_INBOX_STORE
from ..subagents.events import JobEnd
from ..utilities.eventbus import AssistantEvent, AssistantService, EventBus
from ..utilities.registry import Registry
from ..utilities.time import utc_now

ManagerCompletionRunner: TypeAlias = Callable[["ManagerInboxItem"], Awaitable[str]]

_LOGGER = logging.getLogger(__name__)


class ManagerInboxItem(BaseModel):
    """Persist one subagent completion awaiting manager consumption."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1)
    thread_id: str = Field(min_length=1)
    workspace_root: str | None = Field(default=None, min_length=1)
    sequence: int = Field(ge=1)
    payload: dict[str, object]
    queued_at: datetime = Field(default_factory=utc_now)
    consumed_at: datetime | None = None


class ManagerTurnEnd(AssistantEvent):
    """A core-owned manager wake-up produced a response."""

    topic = "core.manager-turn-end"

    @property
    def thread_id(self) -> str | None:
        """Return the conversation thread receiving the response."""
        return self.text_value("thread_id")

    @property
    def content(self) -> str | None:
        """Return the completed manager response text."""
        return self.text_value("content")


class ManagerInboxService(AssistantService):
    """Persist job completions and wake manager threads in FIFO order."""

    service_name = "manager-inbox"
    event_sub_topic_glob = JobEnd.topic

    def __init__(
        self,
        *,
        registry: Registry[ManagerInboxItem],
        run_completion: ManagerCompletionRunner,
        event_bus: EventBus,
    ) -> None:
        super().__init__(event_bus=event_bus)
        self._registry = registry
        self._run_completion = run_completion
        self._thread_locks: dict[str, asyncio.Lock] = {}
        self._thread_tasks: dict[str, asyncio.Task[None]] = {}
        self._stopping = False

    @classmethod
    def from_config(
        cls,
        *,
        run_completion: ManagerCompletionRunner,
        event_bus: EventBus,
        registry_path: Path | str | None = None,
    ) -> ManagerInboxService:
        """Build the manager inbox from its project-scoped registry path."""
        return cls(
            registry=Registry(
                MANAGER_INBOX_STORE if registry_path is None else registry_path,
                record_type=ManagerInboxItem,
                key=lambda item: item.event_id,
            ),
            run_completion=run_completion,
            event_bus=event_bus,
        )

    async def reconcile(self) -> None:
        """Resume every thread with unconsumed completion events."""
        for thread_id in {item.thread_id for item in self.list_pending()}:
            self._schedule_thread(thread_id)

    async def stop_all(self) -> None:
        """Cancel active manager wake-ups while retaining pending records."""
        self._stopping = True
        tasks = tuple(self._thread_tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._thread_tasks.clear()

    async def handle_events(self, event: AssistantEvent) -> None:
        """Enqueue a routed subagent completion and schedule its manager thread."""
        if not isinstance(event, JobEnd):
            return
        thread_id = event.assistant_thread_id
        event_id = event.text_value("run_id")
        if thread_id is None or event_id is None:
            return
        if self._registry.get(event_id) is None:
            sequence = max((item.sequence for item in self._registry.list_all()), default=0) + 1
            self._registry.save(
                ManagerInboxItem(
                    event_id=event_id,
                    thread_id=thread_id,
                    workspace_root=event.assistant_workspace_root,
                    sequence=sequence,
                    payload=event.payload,
                )
            )
        self._schedule_thread(thread_id)

    def list_pending(self, thread_id: str | None = None) -> list[ManagerInboxItem]:
        """Return unconsumed completion events in FIFO order."""
        items = [
            item
            for item in self._registry.list_all()
            if item.consumed_at is None and (thread_id is None or item.thread_id == thread_id)
        ]
        return sorted(items, key=lambda item: item.sequence)

    @asynccontextmanager
    async def thread_turn(self, thread_id: str) -> AsyncIterator[None]:
        """Serialize user and completion turns for one manager thread."""
        lock = self._thread_locks.setdefault(thread_id, asyncio.Lock())
        async with lock:
            yield

    def _schedule_thread(self, thread_id: str) -> None:
        """Start one FIFO consumer for a thread when it has no active owner."""
        if self._stopping or thread_id in self._thread_tasks:
            return
        task = asyncio.create_task(self._drain_thread(thread_id))
        self._thread_tasks[thread_id] = task
        task.add_done_callback(lambda completed: self._handle_thread_done(thread_id, completed))

    async def _drain_thread(self, thread_id: str) -> None:
        """Consume pending completion events for one thread under its turn lock."""
        async with self.thread_turn(thread_id):
            while pending := self.list_pending(thread_id):
                item = pending[0]
                content = await self._run_completion(item)
                item.consumed_at = utc_now()
                self._registry.save(item)
                if content and self._event_bus is not None:
                    ManagerTurnEnd(
                        {
                            "event_id": item.event_id,
                            "thread_id": item.thread_id,
                            "content": content,
                        }
                    ).publish(self._event_bus)

    def _handle_thread_done(self, thread_id: str, task: asyncio.Task[None]) -> None:
        """Release thread ownership, report failures, and close enqueue races."""
        self._thread_tasks.pop(thread_id, None)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            _LOGGER.error(
                "Manager completion processing failed for thread %s.",
                thread_id,
                exc_info=(type(error), error, error.__traceback__),
            )
            return
        if self.list_pending(thread_id):
            self._schedule_thread(thread_id)
