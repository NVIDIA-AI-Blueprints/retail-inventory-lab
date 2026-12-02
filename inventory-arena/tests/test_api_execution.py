# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the route that reports where ACP subagents run."""

from __future__ import annotations

import asyncio
from pathlib import Path

from inventory_arena.config import APIConfig
from inventory_arena.services.api.service import APIService
from inventory_arena.services.eventbus import EventBus
from pipeline_test_utils import FakeSubagents, build_service

_SUMMARY = {"agents": [{"name": "judge", "state": "sandbox", "reason": None}]}


class _Sandboxes:
    """Stands in for the sandbox service's summary."""

    def summary(self) -> dict[str, object]:
        return _SUMMARY


def test_the_api_reports_where_agents_run(tmp_path: Path) -> None:
    """The route returns the sandbox service's summary, or no agents without the service."""
    subagents = FakeSubagents(tmp_path)
    for sandboxes, expected in ((None, {"agents": []}), (_Sandboxes(), _SUMMARY)):
        api = APIService(
            config=APIConfig(),
            experiments=build_service(tmp_path, subagents),
            subagents=subagents,  # type: ignore[arg-type]
            event_bus=EventBus(),
            sandboxes=sandboxes,  # type: ignore[arg-type]
        )
        route = next(route for route in api.app.routes if getattr(route, "path", "") == "/api/subagent-execution")
        assert asyncio.run(route.endpoint()) == expected  # type: ignore[attr-defined]
