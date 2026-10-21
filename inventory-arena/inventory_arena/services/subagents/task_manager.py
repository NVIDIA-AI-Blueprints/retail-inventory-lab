# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Application-independent tracking for background asyncio tasks."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from contextlib import suppress


class RunTaskManager:
    """Track background asyncio tasks by durable run ID."""

    def __init__(self) -> None:
        self._run_tasks: dict[str, asyncio.Task[object]] = {}

    def __getitem__(self, run_id: str) -> asyncio.Task[object]:
        """Return the task for a run ID or raise KeyError."""
        return self._run_tasks[run_id]

    def schedule(self, run_id: str, coroutine: Coroutine[object, object, object]) -> None:
        """Schedule a coroutine unless the run already has an active task."""
        if self.owns(run_id):
            coroutine.close()
            return

        task = asyncio.create_task(coroutine)
        self._run_tasks[run_id] = task

        def discard(_completed: asyncio.Task[object]) -> None:
            self._run_tasks.pop(run_id, None)

        task.add_done_callback(discard)

    def owns(self, run_id: str) -> bool:
        """Return whether a task currently owns the run ID."""
        return run_id in self._run_tasks

    def cancel(self, run_id: str) -> None:
        """Cancel the task that owns a run ID, when present."""
        task = self._run_tasks.get(run_id)
        if task is not None:
            task.cancel()

    async def cancel_all(self) -> None:
        """Cancel and await every tracked task."""
        tasks = tuple(self._run_tasks.values())
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError):
                await task
