# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Inventory Agent application runtime."""

from __future__ import annotations

import asyncio

import pytest

from inventory_agent import core
from inventory_agent.agent.judge import ACPJudge
from inventory_agent.services.eventbus import AssistantEvent, EventBus


class _FakeService:
    """Fake service with lifecycle tracking."""

    def __init__(self, service_name: str) -> None:
        self.service_name = service_name
        self.started = False
        self.closed = False
        self.waited = False
        self.graph: object | None = None

    async def start(self) -> None:
        self.started = True

    async def close(self) -> None:
        self.closed = True

    async def wait_until_stopped(self) -> None:
        self.waited = True

    def set_graph(self, graph: object) -> None:
        self.graph = graph


def _application() -> core.Application:
    """Build an application with fake runtime dependencies."""
    return core.Application(
        event_bus=EventBus(),
        subagent_service=_FakeService("subagents"),  # type: ignore[arg-type]
        experiment_service=_FakeService("experiments"),  # type: ignore[arg-type]
        api_service=_FakeService("api"),  # type: ignore[arg-type]
        judge_inbox_service=_FakeService("judge-inbox"),  # type: ignore[arg-type]
        mcp_server_url="http://127.0.0.1:57341/mcp",
    )


def _configure_judge_runtime(monkeypatch: pytest.MonkeyPatch) -> tuple[object, list[str]]:
    """Route judge graph construction through a test double."""
    graph = object()
    urls: list[str] = []

    async def build_graph(mcp_server_url: str, *, cwd: object) -> object:
        del cwd
        urls.append(mcp_server_url)
        return graph

    monkeypatch.setattr(core, "build_judge_graph", build_graph)
    return graph, urls


def _register_shutdown_handlers(application: core.Application) -> None:
    """Let fake services acknowledge application shutdown events."""

    async def close_service(event: AssistantEvent, service: _FakeService) -> None:
        await service.close()
        application.event_bus.publish(f"{service.service_name}.stop")

    for service in (
        application.subagent_service,
        application.experiment_service,
        application.api_service,
        application.judge_inbox_service,
    ):
        application.event_bus.listen(
            "core.shutdown",
            lambda event, selected=service: close_service(event, selected),  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("judge_type", ["acp", "deepagents"])
def test_bootstrap_constructs_services_before_judge_startup(monkeypatch, judge_type: str) -> None:
    """Bootstrap composes services without opening an event-loop-bound MCP client."""
    monkeypatch.setattr(core.config.get_config().judge, "type", judge_type)
    services = {
        "subagents": _FakeService("subagents"),
        "experiments": _FakeService("experiments"),
        "api": _FakeService("api"),
        "judge-inbox": _FakeService("judge-inbox"),
    }
    captured: dict[str, object] = {}

    def fake_subagents(config: object, *, event_bus: EventBus, judge_mcp_url: str | None) -> _FakeService:
        captured["subagent_bus"] = event_bus
        captured["judge_mcp_url"] = judge_mcp_url
        return services["subagents"]

    def fake_experiments(*, experiment_config: object, subagents: object, event_bus: EventBus) -> _FakeService:
        captured["experiment_config"] = experiment_config
        captured["experiment_subagents"] = subagents
        return services["experiments"]

    def fake_api(
        config: object,
        *,
        experiments: object,
        subagents: object,
        judge_inbox: object,
        event_bus: EventBus,
    ) -> _FakeService:
        captured["api_experiments"] = experiments
        captured["api_subagents"] = subagents
        captured["api_judge_inbox"] = judge_inbox
        return services["api"]

    def fake_inbox(**kwargs: object) -> _FakeService:
        captured.update(kwargs)
        return services["judge-inbox"]

    monkeypatch.setattr(core.SubagentService, "from_config", staticmethod(fake_subagents))
    monkeypatch.setattr(core.ExperimentService, "from_config", staticmethod(fake_experiments))
    monkeypatch.setattr(core.APIService, "from_config", staticmethod(fake_api))
    monkeypatch.setattr(core.JudgeInboxService, "from_config", staticmethod(fake_inbox))

    application = asyncio.run(core.Application.bootstrap())

    assert application.judge_inbox_service.graph is None  # type: ignore[attr-defined]
    assert application.mcp_server_url == "http://127.0.0.1:57341/mcp"
    assert captured["judge_mcp_url"] == ("http://127.0.0.1:57341/mcp-judge/" if judge_type == "acp" else None)
    assert captured["api_experiments"] is application.experiment_service
    assert captured["api_subagents"] is application.subagent_service
    assert captured["api_judge_inbox"] is application.judge_inbox_service
    assert all(not service.started for service in services.values())


@pytest.mark.parametrize("judge_type", ["acp", "deepagents"])
def test_start_starts_all_services(monkeypatch: pytest.MonkeyPatch, judge_type: str) -> None:
    """The application starts workflow services and the judge inbox."""
    monkeypatch.setattr(core.config.get_config().judge, "type", judge_type)
    application = _application()
    graph, urls = _configure_judge_runtime(monkeypatch)

    asyncio.run(application.start())

    assert application.subagent_service.started is True  # type: ignore[attr-defined]
    assert application.experiment_service.started is True  # type: ignore[attr-defined]
    assert application.judge_inbox_service.started is True  # type: ignore[attr-defined]
    judge = application.judge_inbox_service.graph  # type: ignore[attr-defined]
    assert isinstance(judge, ACPJudge) if judge_type == "acp" else judge is graph
    assert application.api_service.started is True  # type: ignore[attr-defined]
    assert urls == ([] if judge_type == "acp" else [application.mcp_server_url])


def test_serve_runs_until_api_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    """The application serves until its API stops."""
    application = _application()
    _configure_judge_runtime(monkeypatch)
    _register_shutdown_handlers(application)

    asyncio.run(application.serve())

    assert application.api_service.started is True  # type: ignore[attr-defined]
    assert application.api_service.waited is True  # type: ignore[attr-defined]


def test_close_stops_services() -> None:
    """Application shutdown waits for all services."""
    application = _application()
    _register_shutdown_handlers(application)

    asyncio.run(application.close())

    assert application.subagent_service.closed is True  # type: ignore[attr-defined]
    assert application.experiment_service.closed is True  # type: ignore[attr-defined]
    assert application.api_service.closed is True  # type: ignore[attr-defined]
    assert application.judge_inbox_service.closed is True  # type: ignore[attr-defined]


def test_close_timeout_is_reported(monkeypatch) -> None:
    """A shutdown timeout surfaces a bounded lifecycle failure."""
    application = _application()
    monkeypatch.setattr(core, "_SHUTDOWN_TIMEOUT_SECONDS", 0.01)

    with pytest.raises(TimeoutError, match="Shutdown exceeded"):
        asyncio.run(application.close())
