# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for background run task tracking."""

from __future__ import annotations

import asyncio

from inventory_agent.services.subagents.task_manager import RunTaskManager


def test_run_task_manager_tracks_until_completion() -> None:
    """Run ownership ends when its task completes."""

    async def run_test() -> None:
        manager = RunTaskManager()
        release = asyncio.Event()

        manager.schedule("run-1", release.wait())

        assert manager.owns("run-1")
        assert isinstance(manager["run-1"], asyncio.Task)
        release.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not manager.owns("run-1")

    asyncio.run(run_test())


def test_run_task_manager_cancels_all_tasks() -> None:
    """Bulk cancellation waits for tracked tasks to stop."""

    async def run_test() -> None:
        manager = RunTaskManager()
        manager.schedule("run-1", asyncio.Event().wait())
        manager.schedule("run-2", asyncio.Event().wait())

        await manager.cancel_all()
        await asyncio.sleep(0)

        assert not manager.owns("run-1")
        assert not manager.owns("run-2")

    asyncio.run(run_test())
