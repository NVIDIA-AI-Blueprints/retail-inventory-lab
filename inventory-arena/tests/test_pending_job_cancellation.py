# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cancellation ordering for queued and submitted subagent work."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from eventbus_test_utils import wait_for_callbacks
from inventory_arena.config import ACPSubagentConfig
from inventory_arena.services.eventbus import AssistantEvent, EventBus
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import (
    ACPSubagentBackend,
    SubagentJob,
    SubagentJobStatus,
    SubagentService,
    SubagentSessionContext,
    SubagentTurnResult,
)


class _YieldingStopBackend(ACPSubagentBackend):
    """Keep work active while a simulated asynchronous stop request completes."""

    def __init__(self, reported_status: SubagentJobStatus = SubagentJobStatus.PENDING) -> None:
        super().__init__(
            name="developer",
            config=ACPSubagentConfig(type="acp", command="unused-test-backend"),
            description="Developer test backend",
        )
        self.reported_status = reported_status
        self.invoked = asyncio.Event()
        self.status_checked = asyncio.Event()
        self.invocation_cancelled = asyncio.Event()
        self.stopped_threads: list[str] = []
        self.cancelled_before_stop_return = False

    async def new(self, context: SubagentSessionContext | None = None) -> str:
        """Return a local thread without launching an ACP process."""
        return "thread-1"

    async def invoke(self, job: SubagentJob) -> SubagentTurnResult:
        """Record invocation and remain active until the service cancels it."""
        self.invoked.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.invocation_cancelled.set()
            raise
        raise AssertionError("The test backend must be cancelled.")

    async def job_status(self, thread_id: str) -> SubagentJobStatus:
        """Expose submitted work that may still appear pending to the backend."""
        self.status_checked.set()
        return self.reported_status

    async def stop(self, thread_id: str) -> None:
        """Yield enough turns for an incorrectly queued invocation to start."""
        self.stopped_threads.append(thread_id)
        for _ in range(3):
            await asyncio.sleep(0)
        self.cancelled_before_stop_return = self.invocation_cancelled.is_set()


def test_stop_cancels_unsubmitted_work_before_awaiting_backend(tmp_path: Path) -> None:
    """Stopping immediately after dispatch must never invoke the queued job."""

    async def run_test() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen("subagents.*", events.append)
        backend = _YieldingStopBackend()
        service = SubagentService(
            backends={"developer": backend},
            registry=Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda job: job.run_id),
            event_bus=event_bus,
            workspace_root=tmp_path,
        )
        try:
            job = await service.dispatch("developer", "Train a policy.")
            await service.stop_thread("developer", "thread-1")
            await wait_for_callbacks(event_bus)

            cancelled = service.get_job(job.run_id)
            assert cancelled.status is SubagentJobStatus.CANCELLED
            assert not cancelled.submission_started
            assert cancelled.started_at is None
            assert not backend.invoked.is_set()
            assert backend.stopped_threads == ["thread-1"]
            assert [event.topic for event in events] == [
                "subagents.job-scheduled",
                "subagents.job-cancelled",
                "subagents.job-stop",
            ]
            assert events[-1].payload["run_ids"] == [job.run_id]
        finally:
            await service.stop_all()

    asyncio.run(run_test())


@pytest.mark.parametrize("reported_status", [SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING])
def test_stop_waits_for_backend_before_cancelling_submitted_work(
    tmp_path: Path,
    reported_status: SubagentJobStatus,
) -> None:
    """Submitted work keeps its local watcher until the backend has stopped."""

    async def run_test() -> None:
        backend = _YieldingStopBackend(reported_status)
        service = SubagentService(
            backends={"developer": backend},
            registry=Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda job: job.run_id),
            workspace_root=tmp_path,
        )
        try:
            job = await service.dispatch("developer", "Train a policy.")
            await asyncio.wait_for(backend.invoked.wait(), timeout=1)
            await asyncio.wait_for(backend.status_checked.wait(), timeout=1)
            assert service.get_job(job.run_id).submission_started

            await service.stop_thread("developer", "thread-1")

            assert not backend.cancelled_before_stop_return
            assert backend.stopped_threads == ["thread-1"]
            assert service.get_job(job.run_id).status is SubagentJobStatus.CANCELLED
        finally:
            await service.stop_all()
        assert backend.invocation_cancelled.is_set()

    asyncio.run(run_test())
