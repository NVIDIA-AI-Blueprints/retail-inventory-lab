"""Tests for core application runtime helpers."""

from __future__ import annotations

import asyncio
from pathlib import Path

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


class _FakeConnection:
    def __init__(self) -> None:
        self.closed = False

    async def close(self) -> None:
        self.closed = True


class _FakeCheckpointer:
    def __init__(self) -> None:
        self.conn = _FakeConnection()


def _application() -> core.Application:
    """Build an application with fake runtime dependencies."""
    return core.Application(
        event_bus=EventBus(),
        checkpointer=_FakeCheckpointer(),  # type: ignore[arg-type]
        judge_checkpointer=_FakeCheckpointer(),  # type: ignore[arg-type]
        subagent_service=_FakeService("subagents"),  # type: ignore[arg-type]
        experiment_service=_FakeService("experiments"),  # type: ignore[arg-type]
        api_service=_FakeService("api"),  # type: ignore[arg-type]
        judge_inbox_service=_FakeService("judge-inbox"),  # type: ignore[arg-type]
    )


def test_application_bootstrap_constructs_separate_manager_and_judge_state(monkeypatch) -> None:
    """Bootstrap gives the judge its own checkpointer and durable inbox."""
    services = {
        "subagents": _FakeService("subagents"),
        "experiments": _FakeService("experiments"),
        "api": _FakeService("api"),
        "judge-inbox": _FakeService("judge-inbox"),
    }
    checkpointers = [_FakeCheckpointer(), _FakeCheckpointer()]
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

    async def fake_build_checkpointer(path: Path | None = None) -> _FakeCheckpointer:
        captured.setdefault("checkpoint_paths", []).append(path)  # type: ignore[union-attr]
        return checkpointers.pop(0)

    def fake_build_judge_graph(
        checkpointer: object,
        *,
        cwd: Path,
        experiment_service: object,
        subagent_service: object,
    ) -> object:
        captured["judge_graph_checkpointer"] = checkpointer
        captured["judge_graph_cwd"] = cwd
        captured["judge_graph_experiments"] = experiment_service
        captured["judge_graph_subagents"] = subagent_service
        return judge_graph

    monkeypatch.setattr(core.SubagentService, "from_config", staticmethod(fake_subagents))
    monkeypatch.setattr(core.ExperimentService, "from_config", staticmethod(fake_experiments))
    monkeypatch.setattr(core.APIService, "from_config", staticmethod(fake_api))
    monkeypatch.setattr(core.JudgeInboxService, "from_config", staticmethod(fake_inbox))
    monkeypatch.setattr(core, "build_checkpointer", fake_build_checkpointer)
    monkeypatch.setattr(core, "build_judge_graph", fake_build_judge_graph)

    application = asyncio.run(core.Application.bootstrap())

    assert application.judge_inbox_service is services["judge-inbox"]
    assert captured["checkpoint_paths"] == [core.config.CHECKPOINTS_DB, core.config.JUDGE_CHECKPOINTS_DB]
    assert captured["experiments"] is services["experiments"]
    assert captured["event_bus"] is application.event_bus
    assert captured["max_concurrent"] == core.config.get_config().agent.judge_max_concurrent
    assert captured["graph"] is judge_graph
    assert captured["judge_graph_checkpointer"] is application.judge_checkpointer
    assert captured["judge_graph_cwd"] == core.config.REPO_ROOT
    assert captured["judge_graph_experiments"] is application.experiment_service
    assert captured["judge_graph_subagents"] is application.subagent_service
    assert captured["api_experiments"] is application.experiment_service
    assert captured["api_subagents"] is application.subagent_service
    assert captured["api_judge_inbox"] is application.judge_inbox_service
    assert all(not service.started for service in services.values())


def test_application_start_starts_all_services() -> None:
    """Application.start starts core services and the judge inbox."""
    application = _application()

    asyncio.run(application.start())

    assert application.subagent_service.started is True  # type: ignore[attr-defined]
    assert application.experiment_service.started is True  # type: ignore[attr-defined]
    assert application.judge_inbox_service.started is True  # type: ignore[attr-defined]
    assert application.api_service.started is True  # type: ignore[attr-defined]


def test_application_arena_starts_services_without_manager(monkeypatch) -> None:
    """Arena serves the API without constructing a manager graph."""
    application = _application()
    monkeypatch.setattr(
        core.Application,
        "agent_factory",
        lambda *_args, **_kwargs: pytest.fail("manager agent constructed"),
    )

    asyncio.run(application.serve_arena())

    assert application.api_service.started is True  # type: ignore[attr-defined]
    assert application.api_service.waited is True  # type: ignore[attr-defined]


def test_application_close_stops_services_and_both_checkpointers() -> None:
    """Application.close waits for services and closes isolated state stores."""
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

    assert application.checkpointer.conn.closed is True  # type: ignore[attr-defined]
    assert application.judge_checkpointer.conn.closed is True  # type: ignore[attr-defined]


def test_application_close_timeout_still_closes_both_checkpointers(monkeypatch) -> None:
    """A shutdown timeout cannot leak either SQLite connection."""
    application = _application()
    monkeypatch.setattr(core, "_SHUTDOWN_TIMEOUT_SECONDS", 0.01)

    with pytest.raises(TimeoutError, match="Application shutdown exceeded"):
        asyncio.run(application.close())

    assert application.checkpointer.conn.closed is True  # type: ignore[attr-defined]
    assert application.judge_checkpointer.conn.closed is True  # type: ignore[attr-defined]


def test_application_exec_runs_manager_without_judge_lock(monkeypatch, tmp_path: Path) -> None:
    """Interactive manager turns remain independent of judge execution."""
    application = _application()
    captured: dict[str, object] = {}

    def fake_agent_factory(self: core.Application, *, cwd: Path) -> object:
        del self
        captured["cwd"] = cwd
        return object()

    async def fake_execute(graph: object, prompt: str, thread_id: str | None = None) -> str:
        captured.update(graph=graph, prompt=prompt, thread_id=thread_id)
        return "done"

    monkeypatch.setattr(core.Application, "agent_factory", fake_agent_factory)
    monkeypatch.setattr(core, "execute_prompt", fake_execute)

    response = asyncio.run(application.exec("hello", thread_id="thread-1", cwd=tmp_path))

    assert response == "done"
    assert captured["cwd"] == tmp_path
    assert captured["thread_id"] == "thread-1"
