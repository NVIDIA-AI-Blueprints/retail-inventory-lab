"""Tests for core application runtime helpers."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from inventory_agent import core
from inventory_agent.agent import JudgeDecision, JudgeInboxItem
from inventory_agent.agent.judge import WaitAction
from inventory_agent.utilities.eventbus import AssistantEvent, EventBus


class _FakeService:
    """Fake service with lifecycle tracking."""

    def __init__(self, service_name: str) -> None:
        self.service_name = service_name
        self.started = False
        self.closed = False

    async def start(self) -> None:
        self.started = True

    async def close(self) -> None:
        self.closed = True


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
    captured: dict[str, object] = {}

    def fake_subagents(config: object, *, event_bus: EventBus) -> _FakeService:
        captured["subagent_bus"] = event_bus
        return services["subagents"]

    def fake_experiments(*, subagents: object, event_bus: EventBus) -> _FakeService:
        captured["experiment_subagents"] = subagents
        return services["experiments"]

    def fake_api(config: object, *, experiments: object, event_bus: EventBus) -> _FakeService:
        captured["api_experiments"] = experiments
        return services["api"]

    def fake_inbox(**kwargs: object) -> _FakeService:
        captured.update(kwargs)
        return services["judge-inbox"]

    async def fake_build_checkpointer(path: Path | None = None) -> _FakeCheckpointer:
        captured.setdefault("checkpoint_paths", []).append(path)  # type: ignore[union-attr]
        return checkpointers.pop(0)

    monkeypatch.setattr(core.SubagentService, "from_config", staticmethod(fake_subagents))
    monkeypatch.setattr(core.ExperimentService, "from_config", staticmethod(fake_experiments))
    monkeypatch.setattr(core.APIService, "from_config", staticmethod(fake_api))
    monkeypatch.setattr(core.JudgeInboxService, "from_config", staticmethod(fake_inbox))
    monkeypatch.setattr(core, "build_checkpointer", fake_build_checkpointer)

    application = asyncio.run(core.Application.bootstrap())

    assert application.judge_inbox_service is services["judge-inbox"]
    assert captured["checkpoint_paths"] == [core.config.CHECKPOINTS_DB, core.config.JUDGE_CHECKPOINTS_DB]
    assert captured["experiments"] is services["experiments"]
    assert captured["event_bus"] is application.event_bus
    assert captured["max_concurrent"] == core.config.get_config().agent.judge_max_concurrent
    assert callable(captured["run_judge"])
    assert all(not service.started for service in services.values())


def test_application_start_starts_all_services() -> None:
    """Application.start starts core services and the judge inbox."""
    application = _application()

    asyncio.run(application.start())

    assert application.subagent_service.started is True  # type: ignore[attr-defined]
    assert application.experiment_service.started is True  # type: ignore[attr-defined]
    assert application.judge_inbox_service.started is True  # type: ignore[attr-defined]
    assert application.api_service.started is True  # type: ignore[attr-defined]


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


def test_application_runs_judge_in_event_specific_thread(monkeypatch) -> None:
    """Judge decisions use isolated deterministic threads and structured output."""
    application = _application()
    decision = JudgeDecision(
        completion_run_id="run-1",
        experiment_id="experiment-1",
        rationale="No more work is required.",
        actions=[WaitAction(action="wait", reason="Done.")],
    )
    captured: dict[str, Any] = {}

    class FakeGraph:
        async def ainvoke(self, inputs: object, config: object) -> dict[str, object]:
            captured.update(inputs=inputs, config=config)
            return {"structured_response": decision.model_dump()}

    def fake_judge_factory(self: core.Application, **kwargs: object) -> FakeGraph:
        del self, kwargs
        return FakeGraph()

    monkeypatch.setattr(core.Application, "judge_factory", fake_judge_factory)
    item = JudgeInboxItem(
        event_id="run-1",
        experiment_id="experiment-1",
        workspace_root="/workspace",
        sequence=1,
        payload={"run_id": "run-1"},
    )

    result = asyncio.run(application._run_judge(item))

    assert result == decision
    assert captured["config"]["configurable"]["thread_id"] == "judge:experiment-1:run-1"
