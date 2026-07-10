"""Tests for ACP server bootstrapping."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from acp.schema import AgentCapabilities, InitializeResponse

from inventory_lab_agent import acp


@dataclass(frozen=True)
class _FakeContext:
    cwd: str


@dataclass(frozen=True)
class _FakeServer:
    agent: acp.AgentFactory
    thread_id: str | None


def test_serve_acp_builds_agent_from_session_cwd(monkeypatch) -> None:
    """serve_acp uses the ACP session cwd as the agent workspace."""
    checkpointer = object()
    graph = object()
    captured: dict[str, object] = {}

    async def fake_build_checkpointer() -> object:
        return checkpointer

    def fake_build_agent_graph(checkpointer_arg: object, cwd: str | None = None) -> object:
        captured["checkpointer"] = checkpointer_arg
        captured["cwd"] = cwd
        return graph

    async def fake_run_agent(server: _FakeServer) -> None:
        captured["thread_id"] = server.thread_id
        captured["graph"] = server.agent(_FakeContext(cwd="/workspace"))

    monkeypatch.setattr(acp, "build_checkpointer", fake_build_checkpointer)
    monkeypatch.setattr(acp, "build_agent_graph", fake_build_agent_graph)
    monkeypatch.setattr(acp, "run_agent", fake_run_agent)
    monkeypatch.setattr(acp, "ThreadAgentServerACP", _FakeServer)

    asyncio.run(acp.serve_acp(thread_id="thread-1"))

    assert captured == {
        "thread_id": "thread-1",
        "checkpointer": checkpointer,
        "cwd": "/workspace",
        "graph": graph,
    }


def test_thread_agent_server_initializes_with_agent_info(monkeypatch) -> None:
    """ThreadAgentServerACP includes agent metadata for ACP clients."""

    async def fake_initialize(self: object, protocol_version: int, **kwargs: object) -> InitializeResponse:
        return InitializeResponse(protocol_version=protocol_version, agent_capabilities=AgentCapabilities())

    monkeypatch.setattr(acp.AgentServerACP, "initialize", fake_initialize)

    server = acp.ThreadAgentServerACP(lambda _: object(), thread_id=None)
    response = asyncio.run(server.initialize(protocol_version=1))

    assert response.agent_info is not None
    assert response.agent_info.name == "inventory-lab-agent"
