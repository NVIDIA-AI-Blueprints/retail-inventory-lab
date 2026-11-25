# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Inventory Agent application runtime."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from inventory_arena import core
from inventory_arena.config import APIConfig
from inventory_arena.services.eventbus import AssistantEvent, EventBus


class _FakeService:
    """Fake service that records lifecycle calls in one shared log."""

    def __init__(self, service_name: str, calls: list[str]) -> None:
        self.service_name = service_name
        self.calls = calls

    async def start(self) -> None:
        self.calls.append(f"{self.service_name}.start")

    async def close(self) -> None:
        self.calls.append(f"{self.service_name}.close")

    async def wait_until_stopped(self) -> None:
        self.calls.append(f"{self.service_name}.wait")

    def start_progression(self) -> None:
        self.calls.append("progression.start")

    def stop_progression(self) -> None:
        self.calls.append("progression.stop")

    def scan(self) -> None:
        self.calls.append("progression.scan")


def _application(calls: list[str]) -> core.Application:
    """Build an application with fake services that acknowledge shutdown."""
    application = core.Application(
        event_bus=EventBus(),
        subagent_service=_FakeService("subagents", calls),  # type: ignore[arg-type]
        experiment_service=_FakeService("experiments", calls),  # type: ignore[arg-type]
        api_service=_FakeService("api", calls),  # type: ignore[arg-type]
    )

    async def close_service(_event: AssistantEvent, service: _FakeService) -> None:
        await service.close()
        application.event_bus.publish(f"{service.service_name}.stop")

    for service in (application.subagent_service, application.experiment_service, application.api_service):
        application.event_bus.listen(
            "core.shutdown",
            lambda event, selected=service: close_service(event, selected),  # type: ignore[arg-type,misc]
        )
    return application


@pytest.mark.parametrize(
    ("host", "url"),
    [
        ("127.0.0.1", "http://127.0.0.1:9000/mcp-judge/"),
        ("0.0.0.0", "http://127.0.0.1:9000/mcp-judge/"),
        ("::", "http://[::1]:9000/mcp-judge/"),
        ("[::]", "http://[::1]:9000/mcp-judge/"),
        ("::1", "http://[::1]:9000/mcp-judge/"),
        ("arena.local", "http://arena.local:9000/mcp-judge/"),
    ],
)
def test_arena_mcp_urls_reach_the_bound_api(host: str, url: str) -> None:
    """Local sessions reach a wildcard bind through the loopback address of its family."""
    assert core.arena_mcp_url(APIConfig(host=host, port=9000), "/mcp-judge/") == url


def test_bootstrap_wires_services_and_the_judge_endpoint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Bootstrap composes services without starting them and gives subagents Arena's MCP URLs."""
    (tmp_path / ".arena").mkdir()
    monkeypatch.setattr(core.config, "REPO_ROOT", tmp_path)
    calls: list[str] = []
    captured: dict[str, object] = {}
    services = {name: _FakeService(name, calls) for name in ("subagents", "experiments", "api")}

    def fake_subagents(config: object, *, event_bus: EventBus, arena_mcp_urls: dict[str, str]) -> _FakeService:
        captured["arena_mcp_urls"] = arena_mcp_urls
        return services["subagents"]

    def fake_experiments(*, experiment_config: object, subagents: object, event_bus: EventBus) -> _FakeService:
        captured["experiment_subagents"] = subagents
        return services["experiments"]

    def fake_api(config: object, *, experiments: object, subagents: object, event_bus: EventBus) -> _FakeService:
        captured["api"] = (experiments, subagents)
        return services["api"]

    monkeypatch.setattr(core.SubagentService, "from_config", staticmethod(fake_subagents))
    monkeypatch.setattr(core.ExperimentService, "from_config", staticmethod(fake_experiments))
    monkeypatch.setattr(core.APIService, "from_config", staticmethod(fake_api))

    application = asyncio.run(core.Application.bootstrap())

    api = core.config.get_config().api
    assert captured["arena_mcp_urls"] == {"judge": f"http://{api.host}:{api.port}/mcp-judge/"}
    assert captured["experiment_subagents"] is application.subagent_service
    assert captured["api"] == (application.experiment_service, application.subagent_service)
    assert calls == []


def test_start_enables_progression_after_the_api_serves() -> None:
    """Subagents, experiments, and the API start first; then ended runs are scanned."""
    calls: list[str] = []

    asyncio.run(_application(calls).start())

    assert calls == [
        "subagents.start", "experiments.start", "api.start", "progression.start", "progression.scan",
    ]


def test_serve_runs_until_api_stops_and_closes() -> None:
    """Serving waits for the API and then stops progression before shutting services down."""
    calls: list[str] = []

    asyncio.run(_application(calls).serve())

    assert calls.index("api.wait") < calls.index("progression.stop")
    assert calls[calls.index("progression.stop") + 1:] == ["subagents.close", "experiments.close", "api.close"]


def test_close_timeout_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shutdown timeout surfaces a bounded lifecycle failure."""
    calls: list[str] = []
    application = core.Application(
        event_bus=EventBus(),
        subagent_service=_FakeService("subagents", calls),  # type: ignore[arg-type]
        experiment_service=_FakeService("experiments", calls),  # type: ignore[arg-type]
        api_service=_FakeService("api", calls),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(core, "_SHUTDOWN_TIMEOUT_SECONDS", 0.01)

    with pytest.raises(TimeoutError, match="Shutdown exceeded"):
        asyncio.run(application.close())
    assert calls == ["progression.stop"]
