"""Tests for Arena and assistant application runtimes."""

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


def _arena_application() -> core.ArenaApplication:
    """Build an Arena application with fake runtime dependencies."""
    return core.ArenaApplication(
        event_bus=EventBus(),
        checkpointer=_FakeCheckpointer(),  # type: ignore[arg-type]
        subagent_service=_FakeService("subagents"),  # type: ignore[arg-type]
        experiment_service=_FakeService("experiments"),  # type: ignore[arg-type]
        api_service=_FakeService("api"),  # type: ignore[arg-type]
        judge_inbox_service=_FakeService("judge-inbox"),  # type: ignore[arg-type]
    )


def _assistant_application() -> core.AssistantApplication:
    """Build an assistant application with a fake manager checkpointer."""
    return core.AssistantApplication(
        checkpointer=_FakeCheckpointer(),  # type: ignore[arg-type]
    )


def test_arena_bootstrap_constructs_services_and_judge_state(monkeypatch) -> None:
    """Arena owns workflow services and the isolated judge checkpointer."""
    services = {
        "subagents": _FakeService("subagents"),
        "experiments": _FakeService("experiments"),
        "api": _FakeService("api"),
        "judge-inbox": _FakeService("judge-inbox"),
    }
    judge_checkpointer = _FakeCheckpointer()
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

    async def fake_build_checkpointer(path: Path) -> _FakeCheckpointer:
        captured["checkpoint_path"] = path
        return judge_checkpointer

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

    application = asyncio.run(core.ArenaApplication.bootstrap())

    assert captured["checkpoint_path"] == core.config.JUDGE_CHECKPOINTS_DB
    assert application.checkpointer is judge_checkpointer
    assert captured["graph"] is judge_graph
    assert captured["judge_graph_checkpointer"] is judge_checkpointer
    assert captured["judge_graph_cwd"] == core.config.REPO_ROOT
    assert captured["judge_graph_experiments"] is application.experiment_service
    assert captured["judge_graph_subagents"] is application.subagent_service
    assert captured["api_experiments"] is application.experiment_service
    assert captured["api_subagents"] is application.subagent_service
    assert captured["api_judge_inbox"] is application.judge_inbox_service
    assert all(not service.started for service in services.values())


def test_assistant_bootstrap_constructs_only_manager_state(monkeypatch) -> None:
    """Assistant owns only its manager checkpointer."""
    checkpointer = _FakeCheckpointer()
    paths: list[Path] = []

    async def fake_build_checkpointer(path: Path) -> _FakeCheckpointer:
        paths.append(path)
        return checkpointer

    monkeypatch.setattr(core, "build_checkpointer", fake_build_checkpointer)

    application = asyncio.run(core.AssistantApplication.bootstrap())

    assert application.checkpointer is checkpointer
    assert paths == [core.config.CHECKPOINTS_DB]


def test_arena_start_starts_all_services() -> None:
    """Arena starts workflow services and the judge inbox."""
    application = _arena_application()

    asyncio.run(application.start())

    assert application.subagent_service.started is True  # type: ignore[attr-defined]
    assert application.experiment_service.started is True  # type: ignore[attr-defined]
    assert application.judge_inbox_service.started is True  # type: ignore[attr-defined]
    assert application.api_service.started is True  # type: ignore[attr-defined]


def test_arena_serve_does_not_construct_manager(monkeypatch) -> None:
    """Arena serves the API without constructing a manager graph."""
    application = _arena_application()
    monkeypatch.setattr(
        core,
        "build_manager_factory",
        lambda *_args, **_kwargs: pytest.fail("manager agent constructed"),
    )

    asyncio.run(application.serve())

    assert application.api_service.started is True  # type: ignore[attr-defined]
    assert application.api_service.waited is True  # type: ignore[attr-defined]


def test_arena_close_stops_services_and_judge_checkpointer() -> None:
    """Arena shutdown waits for services and closes judge state."""
    application = _arena_application()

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


def test_arena_close_timeout_still_closes_judge_checkpointer(monkeypatch) -> None:
    """A shutdown timeout cannot leak the judge SQLite connection."""
    application = _arena_application()
    monkeypatch.setattr(core, "_SHUTDOWN_TIMEOUT_SECONDS", 0.01)

    with pytest.raises(TimeoutError, match="Arena shutdown exceeded"):
        asyncio.run(application.close())

    assert application.checkpointer.conn.closed is True  # type: ignore[attr-defined]


def test_assistant_close_closes_manager_checkpointer() -> None:
    """Assistant shutdown closes only manager state."""
    application = _assistant_application()

    asyncio.run(application.close())

    assert application.checkpointer.conn.closed is True  # type: ignore[attr-defined]


def test_assistant_exec_runs_manager_without_arena_services(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """One-shot manager execution connects through its manager factory."""
    application = _assistant_application()
    captured: dict[str, object] = {}

    async def fake_manager_factory(self: core.AssistantApplication):
        del self

        def build(cwd: str | Path) -> object:
            captured["cwd"] = cwd
            return object()

        return build

    async def fake_execute(graph: object, prompt: str, thread_id: str | None = None) -> str:
        captured.update(graph=graph, prompt=prompt, thread_id=thread_id)
        return "done"

    monkeypatch.setattr(core.AssistantApplication, "manager_factory", fake_manager_factory)
    monkeypatch.setattr(core, "execute_prompt", fake_execute)

    response = asyncio.run(application.exec("hello", thread_id="thread-1", cwd=tmp_path))

    assert response == "done"
    assert captured["cwd"] == tmp_path
    assert captured["thread_id"] == "thread-1"
