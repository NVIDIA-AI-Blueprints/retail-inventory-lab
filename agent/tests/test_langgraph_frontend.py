"""Tests for LangGraph Agent Server frontend lifecycle."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Any

from inventory_agent.frontends import langgraph
from inventory_agent.subagents.events import JobEnd


def test_build_graph_configures_file_logging(monkeypatch) -> None:
    """LangGraph startup configures logging when it bypasses the CLI."""
    calls: list[str] = []
    graph = object()

    class FakeEventBus:
        """Minimal event bus for frontend construction."""

        def listen(self, topic: str, callback: object) -> object:
            calls.append(topic)
            return lambda: None

    class FakeApplication:
        """Minimal application for frontend construction."""

        event_bus = FakeEventBus()

        async def start(self) -> None:
            calls.append("start")

        def agent_factory(self, cwd: object) -> object:
            calls.append(str(cwd))
            return graph

    async def bootstrap() -> FakeApplication:
        calls.append("bootstrap")
        return FakeApplication()

    monkeypatch.setattr(langgraph, "_application", None)
    monkeypatch.setattr(langgraph, "_remove_subagent_completion_listener", None)
    monkeypatch.setattr(langgraph, "configure_logging", lambda _config: calls.append("logging"))
    monkeypatch.setattr(langgraph.Application, "bootstrap", staticmethod(bootstrap))

    result = asyncio.run(langgraph.build_graph("/repo"))

    assert result is graph
    assert calls[:3] == ["logging", "bootstrap", "start"]


def test_subagent_follow_up_inherits_optional_tracing_configuration(monkeypatch) -> None:
    """Background follow-ups create a root trace without forcing tracing on."""
    tracing_calls: list[dict[str, Any]] = []

    @contextmanager
    def fake_tracing_context(**kwargs: Any):
        tracing_calls.append(kwargs)
        yield

    class FakeGraph:
        async def ainvoke(self, input: object, config: object) -> object:
            return object()

    event = JobEnd(
        {
            "run_id": "run-1",
            "subagent": "developer",
            "status": "DONE",
            "thread_id": "developer-thread-1",
            "launch_metadata": {"assistant_thread_id": "assistant-thread-1"},
        }
    )
    monkeypatch.setattr(langgraph, "tracing_context", fake_tracing_context)

    asyncio.run(langgraph._resume_thread_for_subagent_completion(FakeGraph(), event))  # type: ignore[arg-type]

    assert tracing_calls == [
        {
            "parent": False,
            "tags": ["subagent-completion"],
            "metadata": {"assistant_thread_id": "assistant-thread-1"},
        }
    ]
