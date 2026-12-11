# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the route that reports ACP subagent execution status."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from inventory_arena.config import APIConfig
from inventory_arena.services.api.service import APIService
from inventory_arena.services.eventbus import EventBus
from pipeline_test_utils import FakeSubagents, build_service

_READY = {"agents": [{"name": "judge", "state": "sandbox", "reason": None, "ready": True}], "ready": True}
_DEGRADED = {
    "agents": [{"name": "judge", "state": "sandbox", "reason": "OpenShell phase: Error", "ready": False}],
    "ready": False,
}


class _Sandboxes:
    """Stands in for the sandbox service's live status probe."""

    def __init__(self, result: dict[str, object]) -> None:
        self.result = result

    async def status(self) -> dict[str, object]:
        return self.result


@pytest.mark.parametrize("expected", (None, _READY, _DEGRADED))
def test_the_api_reports_current_agent_status(tmp_path: Path, expected: dict[str, object] | None) -> None:
    """The route reports sandbox readiness separately from API health."""
    subagents = FakeSubagents(tmp_path)
    api = APIService(
        config=APIConfig(),
        experiments=build_service(tmp_path, subagents),
        subagents=subagents,  # type: ignore[arg-type]
        event_bus=EventBus(),
        sandboxes=_Sandboxes(expected) if expected is not None else None,  # type: ignore[arg-type]
    )

    async def run() -> None:
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/api/subagent-execution")
            assert response.status_code == 200
            assert response.json() == (expected if expected is not None else {"agents": [], "ready": True})
            assert (await client.get("/health")).json() == {"status": "healthy"}

    asyncio.run(run())
