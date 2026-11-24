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
    """Fake service that records its lifecycle calls in a shared order."""

    def __init__(self, service_name: str, calls: list[str]) -> None:
        self.service_name = service_name
        self.calls = calls
        self.started = False
        self.closed = False
        self.waited = False
        self.start_error: BaseException | None = None

    async def start(self) -> None:
        # Yield like real startup so ordering does not depend on synchronous returns.
        await asyncio.sleep(0)
        if self.start_error is not None:
            raise self.start_error
        self.started = True
        self.calls.append(f"{self.service_name}.start")

    async def close(self) -> None:
        self.closed = True
        self.calls.append(f"{self.service_name}.close")

    async def wait_until_stopped(self) -> None:
        self.waited = True


class _FakeExperiments(_FakeService):
    """Fake experiment service with the progression gate the application controls."""

    def __init__(self, calls: list[str]) -> None:
        super().__init__("experiments", calls)
        self.progression_enabled = False

    def start_progression(self) -> None:
        self.progression_enabled = True
        self.calls.append("experiments.start_progression")

    def stop_progression(self) -> None:
        self.progression_enabled = False
        self.calls.append("experiments.stop_progression")

    def scan(self) -> list[asyncio.Task[None]]:
        assert self.progression_enabled, "the startup scan must run after progression starts"
        self.calls.append("experiments.scan")
        return []


def _application(calls: list[str] | None = None) -> core.Application:
    """Build an application with fake runtime dependencies."""
    calls = [] if calls is None else calls
    return core.Application(
        event_bus=EventBus(),
        subagent_service=_FakeService("subagents", calls),  # type: ignore[arg-type]
        experiment_service=_FakeExperiments(calls),  # type: ignore[arg-type]
        api_service=_FakeService("api", calls),  # type: ignore[arg-type]
        judge_mcp_url="http://127.0.0.1:57341/mcp-judge/",
    )


def _register_shutdown_handlers(application: core.Application) -> None:
    """Let fake services acknowledge application shutdown events."""

    async def close_service(event: AssistantEvent, service: _FakeService) -> None:
        await service.close()
        application.event_bus.publish(f"{service.service_name}.stop")

    for service in (
        application.subagent_service,
        application.experiment_service,
        application.api_service,
    ):
        application.event_bus.listen(
            "core.shutdown",
            lambda event, selected=service: close_service(event, selected),  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", "http://127.0.0.1:57341/mcp-judge/"),
        ("0.0.0.0", "http://127.0.0.1:57341/mcp-judge/"),
        ("::", "http://[::1]:57341/mcp-judge/"),
        ("[::]", "http://[::1]:57341/mcp-judge/"),
        ("::1", "http://[::1]:57341/mcp-judge/"),
        ("arena.internal", "http://arena.internal:57341/mcp-judge/"),
    ],
)
def test_judge_endpoint_url_follows_the_api_bind(host: str, expected: str) -> None:
    """Judge sessions reach the configured API through a connectable host and the mounted path."""
    assert core.judge_endpoint_url(APIConfig(host=host)) == expected
    assert core.judge_endpoint_url(APIConfig(host="127.0.0.1", port=8123)) == "http://127.0.0.1:8123/mcp-judge/"


def test_bootstrap_composes_services_with_the_judge_endpoint(monkeypatch, tmp_path: Path) -> None:
    """Bootstrap wires the judge endpoint into the subagent service without starting anything."""
    calls: list[str] = []
    services = {
        "subagents": _FakeService("subagents", calls),
        "experiments": _FakeExperiments(calls),
        "api": _FakeService("api", calls),
    }
    (tmp_path / ".arena").mkdir()
    monkeypatch.setattr(core.config, "REPO_ROOT", tmp_path)
    captured: dict[str, object] = {}

    def fake_subagents(
        config: object, *, evaluation_config: object, event_bus: EventBus, judge_mcp_url: str,
    ) -> _FakeService:
        """Capture runner and judge endpoint configuration at the backend-owning service boundary."""
        captured["subagent_bus"] = event_bus
        captured["evaluation_config"] = evaluation_config
        captured["judge_mcp_url"] = judge_mcp_url
        return services["subagents"]

    def fake_experiments(
        *, experiment_config: object, subagents: object, event_bus: EventBus
    ) -> _FakeService:
        """Capture the configuration passed to the experiment service."""
        captured["experiment_config"] = experiment_config
        captured["experiment_subagents"] = subagents
        return services["experiments"]

    def fake_api(
        config: object,
        *,
        experiments: object,
        subagents: object,
        event_bus: EventBus,
    ) -> _FakeService:
        captured["api_experiments"] = experiments
        captured["api_subagents"] = subagents
        return services["api"]

    monkeypatch.setattr(core.SubagentService, "from_config", staticmethod(fake_subagents))
    monkeypatch.setattr(core.ExperimentService, "from_config", staticmethod(fake_experiments))
    monkeypatch.setattr(core.APIService, "from_config", staticmethod(fake_api))

    application = asyncio.run(core.Application.bootstrap())

    assert application.judge_mcp_url == "http://127.0.0.1:57341/mcp-judge/"
    assert captured["judge_mcp_url"] == application.judge_mcp_url
    assert captured["api_experiments"] is application.experiment_service
    assert captured["api_subagents"] is application.subagent_service
    assert captured["experiment_subagents"] is application.subagent_service
    assert captured["evaluation_config"] == core.config.get_config().evaluation
    assert calls == []


def test_start_enables_progression_only_after_the_endpoints_serve() -> None:
    """Reconciled subagents, experiments, then the API start before progression and the startup scan."""
    calls: list[str] = []
    application = _application(calls)

    asyncio.run(application.start())
    asyncio.run(application.start())

    assert calls == [
        "subagents.start",
        "experiments.start",
        "api.start",
        "experiments.start_progression",
        "experiments.scan",
    ]


def test_failed_api_start_never_enables_progression() -> None:
    """Without the judge endpoint, completed runs must not start reviews."""
    calls: list[str] = []
    application = _application(calls)
    application.api_service.start_error = OSError("address already in use")  # type: ignore[attr-defined]

    with pytest.raises(OSError, match="address already in use"):
        asyncio.run(application.start())

    assert calls == ["subagents.start", "experiments.start"]
    assert application.experiment_service.progression_enabled is False


def test_serve_runs_until_api_stops() -> None:
    """The application serves until its API stops, then shuts down."""
    calls: list[str] = []
    application = _application(calls)
    _register_shutdown_handlers(application)

    asyncio.run(application.serve())

    assert application.api_service.started is True  # type: ignore[attr-defined]
    assert application.api_service.waited is True  # type: ignore[attr-defined]
    assert application.api_service.closed is True  # type: ignore[attr-defined]


def test_close_stops_progression_before_services() -> None:
    """Shutdown stops progression first, then waits for every service."""
    calls: list[str] = []
    application = _application(calls)
    _register_shutdown_handlers(application)

    asyncio.run(application.close())

    assert calls[0] == "experiments.stop_progression"
    assert sorted(calls[1:]) == ["api.close", "experiments.close", "subagents.close"]
    assert application.subagent_service.closed is True  # type: ignore[attr-defined]
    assert application.experiment_service.closed is True  # type: ignore[attr-defined]
    assert application.api_service.closed is True  # type: ignore[attr-defined]


def test_close_timeout_is_reported(monkeypatch) -> None:
    """A shutdown timeout surfaces a bounded lifecycle failure."""
    application = _application()
    monkeypatch.setattr(core, "_SHUTDOWN_TIMEOUT_SECONDS", 0.01)

    with pytest.raises(TimeoutError, match="Shutdown exceeded"):
        asyncio.run(application.close())
