"""Tests for the Inventory Agent application runtime."""

from __future__ import annotations

import asyncio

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

    async def start(self) -> None:
        self.started = True

    async def close(self) -> None:
        self.closed = True

    async def wait_until_stopped(self) -> None:
        self.waited = True


def _application() -> core.Application:
    """Build an application with fake runtime dependencies."""
    return core.Application(
        event_bus=EventBus(),
        subagent_service=_FakeService("subagents"),  # type: ignore[arg-type]
        experiment_service=_FakeService("experiments"),  # type: ignore[arg-type]
        api_service=_FakeService("api"),  # type: ignore[arg-type]
        judge_inbox_service=_FakeService("judge-inbox"),  # type: ignore[arg-type]
    )


def test_bootstrap_constructs_services_and_judge(monkeypatch) -> None:
    """The application composes workflow services and the isolated judge."""
    services = {
        "subagents": _FakeService("subagents"),
        "experiments": _FakeService("experiments"),
        "api": _FakeService("api"),
        "judge-inbox": _FakeService("judge-inbox"),
    }
    judge_graph = object()
    captured: dict[str, object] = {}

    def fake_subagents(config: object, *, event_bus: EventBus) -> _FakeService:
        captured["subagent_bus"] = event_bus
        return services["subagents"]

    def fake_experiments(*, subagents: object, event_bus: EventBus) -> _FakeService:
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

    def fake_build_judge_graph(
        *,
        cwd: object,
        experiment_service: object,
        subagent_service: object,
    ) -> object:
        captured["judge_graph_cwd"] = cwd
        captured["judge_graph_experiments"] = experiment_service
        captured["judge_graph_subagents"] = subagent_service
        return judge_graph

    monkeypatch.setattr(core.SubagentService, "from_config", staticmethod(fake_subagents))
    monkeypatch.setattr(core.ExperimentService, "from_config", staticmethod(fake_experiments))
    monkeypatch.setattr(core.APIService, "from_config", staticmethod(fake_api))
    monkeypatch.setattr(core.JudgeInboxService, "from_config", staticmethod(fake_inbox))
    monkeypatch.setattr(core, "build_judge_graph", fake_build_judge_graph)

    application = asyncio.run(core.Application.bootstrap())

    assert captured["graph"] is judge_graph
    assert captured["judge_graph_cwd"] == core.config.REPO_ROOT
    assert captured["judge_graph_experiments"] is application.experiment_service
    assert captured["judge_graph_subagents"] is application.subagent_service
    assert captured["api_experiments"] is application.experiment_service
    assert captured["api_subagents"] is application.subagent_service
    assert captured["api_judge_inbox"] is application.judge_inbox_service
    assert all(not service.started for service in services.values())


def test_start_starts_all_services() -> None:
    """The application starts workflow services and the judge inbox."""
    application = _application()

    asyncio.run(application.start())

    assert application.subagent_service.started is True  # type: ignore[attr-defined]
    assert application.experiment_service.started is True  # type: ignore[attr-defined]
    assert application.judge_inbox_service.started is True  # type: ignore[attr-defined]
    assert application.api_service.started is True  # type: ignore[attr-defined]


def test_serve_runs_until_api_stops() -> None:
    """The application serves until its API stops."""
    application = _application()

    asyncio.run(application.serve())

    assert application.api_service.started is True  # type: ignore[attr-defined]
    assert application.api_service.waited is True  # type: ignore[attr-defined]


def test_close_stops_services() -> None:
    """Application shutdown waits for all services."""
    application = _application()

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
