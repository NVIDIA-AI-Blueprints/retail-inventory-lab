"""Tests for ACP server bootstrapping."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from acp.schema import AgentCapabilities, InitializeResponse

from inventory_lab_assistant.frontends import acp
from inventory_lab_assistant.subagents.events import JobEnd, JobQueue
from inventory_lab_assistant.utilities import EventBus


@dataclass(frozen=True)
class _FakeContext:
    cwd: str


@dataclass(frozen=True)
class _FakeServer:
    agent: acp.AgentFactory
    event_bus: EventBus


class _FakeConnection:
    """Collect ACP session updates sent by the server."""

    def __init__(self) -> None:
        self.updates: list[tuple[str, object]] = []

    async def session_update(self, session_id: str, update: object, **kwargs: object) -> None:
        """Record a session update."""
        self.updates.append((session_id, update))


def test_serve_acp_builds_agent_from_session_cwd(monkeypatch) -> None:
    """serve_acp runs the provided agent factory."""
    graph = object()
    captured: dict[str, object] = {}

    def fake_agent_factory(context: _FakeContext) -> object:
        captured["cwd"] = context.cwd
        return graph

    async def fake_run_agent(server: _FakeServer) -> None:
        captured["event_bus"] = server.event_bus
        captured["graph"] = server.agent(_FakeContext(cwd="/workspace"))

    monkeypatch.setattr(acp, "run_agent", fake_run_agent)
    monkeypatch.setattr(acp, "ThreadAgentServerACP", _FakeServer)

    event_bus = EventBus()
    asyncio.run(
        acp.serve_acp(
            agent=fake_agent_factory,
            event_bus=event_bus,
        )
    )

    assert captured == {
        "event_bus": event_bus,
        "cwd": "/workspace",
        "graph": graph,
    }


def test_thread_agent_server_initializes_with_agent_info(monkeypatch) -> None:
    """ThreadAgentServerACP includes agent metadata for ACP clients."""

    async def fake_initialize(self: object, protocol_version: int, **kwargs: object) -> InitializeResponse:
        return InitializeResponse(protocol_version=protocol_version, agent_capabilities=AgentCapabilities())

    monkeypatch.setattr(acp.AgentServerACP, "initialize", fake_initialize)

    server = acp.ThreadAgentServerACP(lambda _: object(), event_bus=EventBus())
    response = asyncio.run(server.initialize(protocol_version=1))

    assert response.agent_info is not None
    assert response.agent_info.name == "inventory-lab-assistant"
    assert response.agent_info.title == "Inventory Lab Assistant"


def test_thread_agent_server_loads_existing_session_id() -> None:
    """load_session registers the requested ACP session id."""
    server = acp.ThreadAgentServerACP(lambda _: object(), event_bus=EventBus())

    response = asyncio.run(server.load_session(cwd="/workspace", session_id="thread-1"))

    assert response is not None
    assert server._session_cwds == {"thread-1": "/workspace"}


def test_thread_agent_server_routes_subagent_events_to_session() -> None:
    """Subagent lifecycle events are displayed as model-thinking ACP updates."""

    async def run_event() -> None:
        event_bus = EventBus()
        server = acp.ThreadAgentServerACP(lambda _: object(), event_bus=event_bus)
        conn = _FakeConnection()
        server._conn = conn
        server._session_cwds["assistant-thread-1"] = "/workspace"

        event_bus.publish(
            JobEnd(
                {
                    "run_id": "run-1",
                    "subagent": "developer",
                    "status": "DONE",
                    "thread_id": "subagent-thread-1",
                    "launch_metadata": {"assistant_thread_id": "assistant-thread-1"},
                },
            )
        )
        await event_bus.wait_for_callbacks()

        assert len(conn.updates) == 1
        session_id, update = conn.updates[0]
        assert session_id == "assistant-thread-1"
        assert update.session_update == "agent_message_chunk"
        assert update.content.text == "developer subagent job finished (run-1) with status DONE."

    asyncio.run(run_event())


def test_thread_agent_server_ignores_unroutable_subagent_events() -> None:
    """Subagent events without assistant thread metadata are not displayed."""

    async def run_event() -> None:
        event_bus = EventBus()
        server = acp.ThreadAgentServerACP(lambda _: object(), event_bus=event_bus)
        conn = _FakeConnection()
        server._conn = conn
        server._session_cwds["assistant-thread-1"] = "/workspace"

        event_bus.publish(
            JobQueue(
                {
                    "run_id": "run-1",
                    "subagent": "developer",
                    "status": "PENDING",
                    "thread_id": "subagent-thread-1",
                    "launch_metadata": {},
                },
            )
        )
        await event_bus.wait_for_callbacks()

        assert conn.updates == []

    asyncio.run(run_event())
