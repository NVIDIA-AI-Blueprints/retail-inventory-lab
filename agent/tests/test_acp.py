"""Tests for ACP server bootstrapping."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from acp.schema import AgentCapabilities, InitializeResponse

from inventory_lab_assistant.frontends import acp
from inventory_lab_assistant.subagents.events import JobEnd, JobQueue, JobStart, JobStop
from inventory_lab_assistant.utilities.eventbus import EventBus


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


def test_serve_acp_runs_startup_after_server_creation(monkeypatch) -> None:
    """serve_acp runs startup after the ACP server has registered listeners."""
    calls: list[str] = []

    @dataclass(frozen=True)
    class FakeServer:
        agent: acp.AgentFactory
        event_bus: EventBus

        def __post_init__(self) -> None:
            calls.append("server")

    async def startup() -> None:
        calls.append("startup")

    async def fake_run_agent(server: FakeServer) -> None:
        calls.append("run")

    monkeypatch.setattr(acp, "run_agent", fake_run_agent)
    monkeypatch.setattr(acp, "ThreadAgentServerACP", FakeServer)

    asyncio.run(acp.serve_acp(agent=lambda _: object(), event_bus=EventBus(), startup=startup))

    assert calls == ["server", "startup", "run"]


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


def test_thread_agent_server_routes_subagent_job_end_events_to_session() -> None:
    """Subagent job-end events are displayed as ACP message updates."""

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


def test_subagent_events_describe_lifecycle_updates() -> None:
    """Subagent event descriptions provide frontend notification text."""
    base_payload = {
        "run_id": "run-1",
        "subagent": "researcher",
        "status": "DONE",
        "thread_id": "subagent-thread-1",
    }

    assert JobQueue(base_payload).description == "researcher subagent job queued (run-1)."
    assert JobStart(base_payload).description == "researcher subagent job started (run-1)."
    assert JobEnd(base_payload).description == "researcher subagent job finished (run-1) with status DONE."
    assert JobStop(base_payload).description == "researcher subagent job stopped for thread subagent-thread-1."


def test_subagent_job_end_exposes_assistant_thread_id() -> None:
    """JobEnd exposes the manager assistant thread id from launch metadata."""
    event = JobEnd(
        {
            "run_id": "run-1",
            "subagent": "researcher",
            "status": "DONE",
            "thread_id": "subagent-thread-1",
            "launch_metadata": {"assistant_thread_id": "assistant-thread-1"},
        }
    )

    assert event.assistant_thread_id == "assistant-thread-1"
    assert JobEnd({"launch_metadata": {}}).assistant_thread_id is None


def test_thread_agent_server_queues_subagent_events_until_session_loads() -> None:
    """Subagent events are queued until the launching ACP session is available."""

    async def run_event() -> None:
        event_bus = EventBus()
        server = acp.ThreadAgentServerACP(lambda _: object(), event_bus=event_bus)
        conn = _FakeConnection()
        server._conn = conn

        event_bus.publish(
            JobEnd(
                {
                    "run_id": "run-1",
                    "subagent": "researcher",
                    "status": "DONE",
                    "thread_id": "subagent-thread-1",
                    "launch_metadata": {"assistant_thread_id": "assistant-thread-1"},
                },
            )
        )
        await event_bus.wait_for_callbacks()

        assert conn.updates == []
        assert "assistant-thread-1" in server._pending_subagent_updates

        await server.load_session(cwd="/workspace", session_id="assistant-thread-1")

        assert len(conn.updates) == 1
        session_id, update = conn.updates[0]
        assert session_id == "assistant-thread-1"
        assert update.session_update == "agent_message_chunk"
        assert update.content.text == "researcher subagent job finished (run-1) with status DONE."
        assert server._pending_subagent_updates == {}

    asyncio.run(run_event())


def test_thread_agent_server_ignores_non_terminal_subagent_events() -> None:
    """Subagent progress events are not displayed by ACP."""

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
                    "launch_metadata": {"assistant_thread_id": "assistant-thread-1"},
                },
            )
        )
        await event_bus.wait_for_callbacks()

        assert conn.updates == []

    asyncio.run(run_event())
