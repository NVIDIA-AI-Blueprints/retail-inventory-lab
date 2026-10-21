# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test synchronization helpers for asynchronous event delivery."""

from __future__ import annotations

import asyncio

from inventory_arena.services.eventbus import EventBus


async def wait_for_callbacks(bus: EventBus) -> None:
    """Wait until callbacks scheduled by the event bus have finished."""
    while bus._tasks:
        tasks = tuple(bus._tasks)
        await asyncio.gather(*tasks)
        bus._tasks.difference_update(task for task in tasks if task.done())
