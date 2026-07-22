"""Tests for LangGraph Agent Server frontend lifecycle."""

from __future__ import annotations

import asyncio

from inventory_agent.frontends import langgraph


def test_build_graph_configures_file_logging(monkeypatch) -> None:
    """LangGraph startup configures logging when it bypasses the CLI."""
    calls: list[str] = []
    graph = object()

    class FakeApplication:
        """Minimal application for frontend construction."""

        async def start(self) -> None:
            calls.append("start")

        def agent_factory(self, cwd: object) -> object:
            calls.append(str(cwd))
            return graph

    async def bootstrap() -> FakeApplication:
        calls.append("bootstrap")
        return FakeApplication()

    monkeypatch.setattr(langgraph, "_application", None)
    monkeypatch.setattr(langgraph, "configure_logging", lambda _config: calls.append("logging"))
    monkeypatch.setattr(langgraph.Application, "bootstrap", staticmethod(bootstrap))

    result = asyncio.run(langgraph.build_graph("/repo"))

    assert result is graph
    assert calls == ["logging", "bootstrap", "start", "/repo"]
