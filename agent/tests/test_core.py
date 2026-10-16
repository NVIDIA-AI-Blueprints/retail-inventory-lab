# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Inventory Agent application runtime."""

from __future__ import annotations

import asyncio
from unittest.mock import Mock

import pytest

from inventory_agent import core
from inventory_agent.services.eventbus import AssistantEvent, EventBus


class _FakeService:
    """Fake service with lifecycle tracking."""

    def __init__(self, service_name: str) -> None:
        self.service_name = service_name
        self.started = False
        self.closed = False
        self.waited = False
        self.graph: object | None = None
        self.judge: object | None = None

    async def start(self) -> None:
        self.started = True

    async def close(self) -> None:
        self.closed = True

    async def wait_until_stopped(self) -> None:
        self.waited = True

    def set_graph(self, graph: object) -> None:
        self.graph = graph

    def set_judge(self, judge: object) -> None:
        self.judge = judge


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


@pytest.mark.parametrize("judge_type", ["deepagents", "acp"])
def test_bootstrap_constructs_services_before_judge_startup(monkeypatch, judge_type: str) -> None:
    """Bootstrap composes services without opening an event-loop-bound MCP client."""
    services = {
        "subagents": _FakeService("subagents"),
        "experiments": _FakeService("experiments"),
        "api": _FakeService("api"),
        "judge-inbox": _FakeService("judge-inbox"),
    }
    captured: dict[str, object] = {}
    runtime_config = core.config.get_config()
    judge_config = runtime_config.judge.model_copy(update={"type": judge_type})
    monkeypatch.setattr(core.config, "get_config", lambda: runtime_config.model_copy(update={"judge": judge_config}))

    def fake_subagents(
        config: object, *, event_bus: EventBus, judge_type: str, mcp_server_url: str,
    ) -> _FakeService:
        captured["subagent_bus"] = event_bus
        captured["judge_type"] = judge_type
        captured["mcp_server_url"] = mcp_server_url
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
    assert captured["api_experiments"] is application.experiment_service
    assert captured["api_subagents"] is application.subagent_service
    assert captured["api_judge_inbox"] is application.judge_inbox_service
    assert captured["judge_type"] == judge_type
    assert captured["mcp_server_url"] == application.mcp_server_url
    assert all(not service.started for service in services.values())


def test_start_starts_all_services(monkeypatch: pytest.MonkeyPatch) -> None:
    """The application starts workflow services and the judge inbox."""
    application = _application()
    graph, urls = _configure_judge_runtime(monkeypatch)

    asyncio.run(application.start())

    assert application.subagent_service.started is True  # type: ignore[attr-defined]
    assert application.experiment_service.started is True  # type: ignore[attr-defined]
    assert application.judge_inbox_service.started is True  # type: ignore[attr-defined]
    assert application.judge_inbox_service.graph is graph  # type: ignore[attr-defined]
    assert application.api_service.started is True  # type: ignore[attr-defined]
    assert urls == [application.mcp_server_url]


@pytest.mark.parametrize("judge_type", ["deepagents", "acp"])
def test_start_selects_only_configured_judge(monkeypatch: pytest.MonkeyPatch, judge_type: str) -> None:
    """Neither judge backend constructs the other runtime."""
    application = _application()
    graph, urls = _configure_judge_runtime(monkeypatch)
    judge = object()
    acp_builder = Mock(return_value=judge)
    monkeypatch.setattr(core, "ACPJudge", acp_builder)
    runtime_config = core.config.get_config()
    judge_config = runtime_config.judge.model_copy(update={"type": judge_type})
    monkeypatch.setattr(core.config, "get_config", lambda: runtime_config.model_copy(update={"judge": judge_config}))

    asyncio.run(application.start())

    if judge_type == "acp":
        acp_builder.assert_called_once_with(application.subagent_service, project_root=core.config.REPO_ROOT)
        assert application.judge_inbox_service.judge is judge  # type: ignore[attr-defined]
        assert application.judge_inbox_service.graph is None  # type: ignore[attr-defined]
        assert urls == []
    else:
        acp_builder.assert_not_called()
        assert application.judge_inbox_service.graph is graph  # type: ignore[attr-defined]
        assert application.judge_inbox_service.judge is None  # type: ignore[attr-defined]
        assert urls == [application.mcp_server_url]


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
