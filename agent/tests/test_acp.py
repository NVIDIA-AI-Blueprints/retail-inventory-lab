"""Tests for ACP server bootstrapping."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

import pytest
from acp.schema import AgentCapabilities, InitializeResponse

from inventory_agent.frontends import acp
from inventory_agent.services.subagents.events import JobEnd, JobScheduled, JobStart, JobStop


@dataclass(frozen=True)
class _FakeContext:
    cwd: str


@dataclass(frozen=True)
class _FakeServer:
    agent: acp.AgentFactory
    session_history: acp.SessionHistory | None = None
    session_lister: acp.SessionLister | None = None
    session_cwd: str | None = None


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
        captured["graph"] = server.agent(_FakeContext(cwd="/workspace"))

    monkeypatch.setattr(acp, "run_agent", fake_run_agent)
    monkeypatch.setattr(acp, "ThreadAgentServerACP", _FakeServer)

    asyncio.run(acp.serve_acp(agent=fake_agent_factory))

    assert captured == {
        "cwd": "/workspace",
        "graph": graph,
    }


def test_serve_acp_runs_startup_after_server_creation(monkeypatch) -> None:
    """serve_acp runs startup after the ACP server has registered listeners."""
    calls: list[str] = []

    @dataclass(frozen=True)
    class FakeServer:
        agent: acp.AgentFactory
        session_history: acp.SessionHistory | None = None
        session_lister: acp.SessionLister | None = None
        session_cwd: str | None = None

        def __post_init__(self) -> None:
            calls.append("server")

    async def startup() -> None:
        calls.append("startup")

    async def fake_run_agent(server: FakeServer) -> None:
        calls.append("run")

    monkeypatch.setattr(acp, "run_agent", fake_run_agent)
    monkeypatch.setattr(acp, "ThreadAgentServerACP", FakeServer)

    asyncio.run(acp.serve_acp(agent=lambda _: object(), startup=startup))

    assert calls == ["server", "startup", "run"]


def test_thread_agent_server_initializes_with_agent_info(monkeypatch) -> None:
    """ThreadAgentServerACP includes agent metadata for ACP clients."""

    async def fake_initialize(self: object, protocol_version: int, **kwargs: object) -> InitializeResponse:
        return InitializeResponse(protocol_version=protocol_version, agent_capabilities=AgentCapabilities())

    monkeypatch.setattr(acp.AgentServerACP, "initialize", fake_initialize)
    monkeypatch.setattr(acp, "package_version", lambda: "1.2.3")

    async def session_lister() -> list[acp.CheckpointSession]:
        return []

    server = acp.ThreadAgentServerACP(
        lambda _: object(),
        session_lister=session_lister,
        session_cwd="/workspace",
    )
    response = asyncio.run(server.initialize(protocol_version=1))

    assert response.agent_info is not None
    assert response.agent_info.name == "inventory-agent"
    assert response.agent_info.title == "Inventory Agent"
    assert response.agent_info.version == "1.2.3"
    assert response.agent_capabilities.load_session is True
    assert response.agent_capabilities.session_capabilities is not None
    assert response.agent_capabilities.session_capabilities.list is not None


def test_thread_agent_server_logs_prompt_exception(
    monkeypatch,
    caplog,
) -> None:
    """ACP prompt failures retain their originating server traceback in logs."""

    async def fake_prompt(*args: object, **kwargs: object) -> object:
        raise ValueError("original prompt failure")

    monkeypatch.setattr(acp.AgentServerACP, "prompt", fake_prompt)
    server = acp.ThreadAgentServerACP(lambda _: object())
    server._session_cwds["thread-1"] = "/workspace"

    with (
        caplog.at_level(logging.ERROR, logger=acp.__name__),
        pytest.raises(ValueError, match="original prompt failure"),
    ):
        asyncio.run(server.prompt(prompt=[], session_id="thread-1"))

    assert "ACP prompt failed for session thread-1" in caplog.text
    assert "original prompt failure" in caplog.text


def test_thread_agent_server_loads_existing_session_id() -> None:
    """load_session registers the requested ACP session id."""
    server = acp.ThreadAgentServerACP(lambda _: object())

    response = asyncio.run(server.load_session(cwd="/workspace", session_id="thread-1"))

    assert response is not None
    assert server._session_cwds == {"thread-1": "/workspace"}


def test_thread_agent_server_replays_existing_session_history() -> None:
    """load_session replays persisted user and assistant messages to the client."""

    async def session_history(thread_id: str) -> list[acp.CheckpointMessage]:
        assert thread_id == "thread-1"
        return [
            acp.CheckpointMessage(role="user", content="hello", message_id="user-1"),
            acp.CheckpointMessage(role="assistant", content="hi", message_id="assistant-1"),
        ]

    server = acp.ThreadAgentServerACP(
        lambda _: object(),
        session_history=session_history,
    )
    conn = _FakeConnection()
    server._conn = conn

    asyncio.run(server.load_session(cwd="/workspace", session_id="thread-1"))

    assert [session_id for session_id, _ in conn.updates] == ["thread-1", "thread-1"]
    first_update = conn.updates[0][1]
    second_update = conn.updates[1][1]
    assert first_update.session_update == "user_message_chunk"
    assert first_update.content.text == "hello"
    assert first_update.message_id == "user-1"
    assert second_update.session_update == "agent_message_chunk"
    assert second_update.content.text == "hi"
    assert second_update.message_id == "assistant-1"


def test_thread_agent_server_lists_project_sessions() -> None:
    """list_sessions exposes persisted project threads as ACP sessions."""

    async def session_lister() -> list[acp.CheckpointSession]:
        return [
            acp.CheckpointSession("thread-1", 3, "checkpoint-3", "first request"),
            acp.CheckpointSession("thread-2", 1, "checkpoint-1", ""),
        ]

    server = acp.ThreadAgentServerACP(
        lambda _: object(),
        session_lister=session_lister,
        session_cwd="/workspace/project",
    )

    response = asyncio.run(server.list_sessions(cwd="/workspace/project"))

    assert [session.session_id for session in response.sessions] == ["thread-1", "thread-2"]
    assert response.sessions[0].cwd == "/workspace/project"
    assert response.sessions[0].title == "first request"
    assert response.sessions[0].field_meta == {"checkpointCount": 3}
    assert response.sessions[1].title is None
    assert response.next_cursor is None


def test_thread_agent_server_filters_sessions_by_project_cwd() -> None:
    """list_sessions does not expose sessions from another project database."""

    async def session_lister() -> list[acp.CheckpointSession]:
        raise AssertionError("mismatched project should not query sessions")

    server = acp.ThreadAgentServerACP(
        lambda _: object(),
        session_lister=session_lister,
        session_cwd="/workspace/project",
    )

    response = asyncio.run(server.list_sessions(cwd="/workspace/other"))

    assert response.sessions == []


def test_subagent_events_describe_lifecycle_updates() -> None:
    """Subagent event descriptions provide frontend notification text."""
    base_payload = {
        "run_id": "run-1",
        "subagent": "researcher",
        "status": "DONE",
        "thread_id": "subagent-thread-1",
    }

    assert JobScheduled(base_payload).description == "researcher subagent job scheduled (run-1)."
    assert JobStart(base_payload).description == "researcher subagent job started (run-1)."
    assert JobEnd(base_payload).description == "researcher subagent job finished (run-1) with status DONE."
    assert JobStop(base_payload).description == "researcher subagent job stopped for thread subagent-thread-1."
