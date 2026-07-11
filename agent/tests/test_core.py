"""Tests for core application runtime helpers."""

from __future__ import annotations

import asyncio
from pathlib import Path

from inventory_lab_assistant import core
from inventory_lab_assistant.utilities import EventBus


class _FakeSubagentService:
    """Fake subagent service with startup tracking."""

    def __init__(self) -> None:
        self.started = False

    async def start(self) -> None:
        """Record service startup."""
        self.started = True

    async def close(self) -> None:
        """Accept application cleanup."""


def test_application_bootstrap_constructs_runtime_without_starting_services(monkeypatch) -> None:
    """Application.bootstrap constructs runtime resources without starting services."""
    checkpointer = object()
    subagent_service = _FakeSubagentService()
    captured: dict[str, object] = {}

    def fake_from_config(config: object, *, event_bus: EventBus) -> _FakeSubagentService:
        captured["config"] = config
        captured["event_bus"] = event_bus
        return subagent_service

    async def fake_build_checkpointer() -> object:
        return checkpointer

    monkeypatch.setattr(core.SubagentService, "from_config", staticmethod(fake_from_config))
    monkeypatch.setattr(core, "build_checkpointer", fake_build_checkpointer)

    application = asyncio.run(core.Application.bootstrap())

    assert application.subagent_service is subagent_service
    assert application.checkpointer is checkpointer
    assert captured["config"] is core.config.CONFIG.subagents
    assert captured["event_bus"] is application.event_bus
    assert subagent_service.started is False


def test_application_start_starts_subagent_service() -> None:
    """Application.start starts services in the current event loop."""
    subagent_service = _FakeSubagentService()
    application = core.Application(
        event_bus=EventBus(),
        checkpointer=object(),  # type: ignore[arg-type]
        subagent_service=subagent_service,  # type: ignore[arg-type]
    )

    asyncio.run(application.start())

    assert subagent_service.started is True


def test_application_exec_starts_services_builds_graph_and_runs_prompt(monkeypatch, tmp_path: Path) -> None:
    """Application.exec builds a graph for the cwd and runs one prompt."""
    checkpointer = object()
    graph = object()
    subagent_service = _FakeSubagentService()
    captured: dict[str, object] = {}

    def fake_build_agent_graph(checkpointer_arg: object, *, cwd: str, subagent_service: object) -> object:
        captured["checkpointer"] = checkpointer_arg
        captured["cwd"] = cwd
        captured["subagent_service"] = subagent_service
        return graph

    async def fake_execute_prompt(graph_arg: object, prompt: str, thread_id: str | None = None) -> str:
        captured["graph"] = graph_arg
        captured["prompt"] = prompt
        captured["thread_id"] = thread_id
        return "final response"

    monkeypatch.setattr(core, "build_agent_graph", fake_build_agent_graph)
    monkeypatch.setattr(core, "execute_prompt", fake_execute_prompt)

    application = core.Application(
        event_bus=EventBus(),
        checkpointer=checkpointer,  # type: ignore[arg-type]
        subagent_service=subagent_service,  # type: ignore[arg-type]
    )

    response = asyncio.run(application.exec("hello", thread_id="thread-1", cwd=tmp_path))

    assert response == "final response"
    assert subagent_service.started is True
    assert captured == {
        "checkpointer": checkpointer,
        "cwd": str(tmp_path),
        "subagent_service": subagent_service,
        "graph": graph,
        "prompt": "hello",
        "thread_id": "thread-1",
    }
