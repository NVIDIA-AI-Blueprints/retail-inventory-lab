"""Tests for ACP server bootstrapping."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import Any

import pytest
from acp.schema import AgentCapabilities, InitializeResponse

from eventbus_test_utils import wait_for_callbacks
from inventory_agent.agent import ManagerTurnEnd
from inventory_agent.frontends import acp
from inventory_agent.subagents.events import JobEnd, JobScheduled, JobStart, JobStop
from inventory_agent.subagents.models import SubagentJob, SubagentJobStatus
from inventory_agent.utilities.eventbus import EventBus


@dataclass(frozen=True)
class _FakeContext:
    cwd: str


@dataclass(frozen=True)
class _FakeServer:
    agent: acp.AgentFactory
    event_bus: EventBus
    interrupted_jobs: acp.InterruptedJobs | None = None
    session_history: acp.SessionHistory | None = None
    session_lister: acp.SessionLister | None = None
    session_cwd: str | None = None
    thread_turn: acp.ThreadTurn | None = None


class _FakeConnection:
    """Collect ACP session updates sent by the server."""

    def __init__(self) -> None:
        self.updates: list[tuple[str, object]] = []

    async def session_update(self, session_id: str, update: object, **kwargs: object) -> None:
        """Record a session update."""
        self.updates.append((session_id, update))


class _FailingConnection:
    async def session_update(self, session_id: str, update: object, **kwargs: object) -> None:
        raise RuntimeError("client disconnected")


def _capture_follow_ups(server: acp.ThreadAgentServerACP) -> list[tuple[str, str]]:
    """Replace manager follow-up execution with a test recorder."""
    follow_ups: list[tuple[str, str]] = []

    async def fake_run_subagent_follow_up(
        session_id: str,
        prompt: str,
        workspace_root: str | None = None,
    ) -> None:
        follow_ups.append((session_id, prompt))

    server._run_subagent_follow_up = fake_run_subagent_follow_up  # type: ignore[method-assign]
    return follow_ups


async def _wait_for_follow_up_tasks(server: acp.ThreadAgentServerACP) -> None:
    """Wait for all scheduled follow-up tasks to finish."""
    while server._follow_up_tasks:
        await asyncio.gather(*tuple(server._follow_up_tasks))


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
        interrupted_jobs: acp.InterruptedJobs | None = None
        session_history: acp.SessionHistory | None = None
        session_lister: acp.SessionLister | None = None
        session_cwd: str | None = None
        thread_turn: acp.ThreadTurn | None = None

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
    monkeypatch.setattr(acp, "package_version", lambda: "1.2.3")

    async def session_lister() -> list[acp.CheckpointSession]:
        return []

    server = acp.ThreadAgentServerACP(
        lambda _: object(),
        event_bus=EventBus(),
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
    server = acp.ThreadAgentServerACP(lambda _: object(), event_bus=EventBus())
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
    server = acp.ThreadAgentServerACP(lambda _: object(), event_bus=EventBus())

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
        event_bus=EventBus(),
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
        event_bus=EventBus(),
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
        event_bus=EventBus(),
        session_lister=session_lister,
        session_cwd="/workspace/project",
    )

    response = asyncio.run(server.list_sessions(cwd="/workspace/other"))

    assert response.sessions == []


def test_thread_agent_server_asks_manager_to_report_interrupted_jobs() -> None:
    """Loading a thread asks the manager to notify the user without taking action."""
    job = SubagentJob(
        subagent="developer",
        thread_id="developer-thread-1",
        status=SubagentJobStatus.INTERRUPTED,
        prompt="implement the plan",
        launch_metadata={"assistant_thread_id": "thread-1"},
    )
    server = acp.ThreadAgentServerACP(
        lambda _: object(),
        event_bus=EventBus(),
        interrupted_jobs=lambda thread_id: [job] if thread_id == "thread-1" else [],
    )
    conn = _FakeConnection()
    server._conn = conn
    follow_ups = _capture_follow_ups(server)

    async def load_session() -> None:
        await server.load_session(cwd="/workspace", session_id="thread-1")
        await _wait_for_follow_up_tasks(server)

    asyncio.run(load_session())

    assert conn.updates == []
    assert len(follow_ups) == 1
    session_id, prompt = follow_ups[0]
    assert session_id == "thread-1"
    assert "Tell the user about them" in prompt
    assert "Do not call tools" in prompt
    assert '"run_id":' in prompt
    assert '"thread_id": "developer-thread-1"' in prompt
    assert '"task": "implement the plan"' in prompt


def test_thread_agent_server_displays_core_manager_response() -> None:
    """Core manager responses are displayed for active ACP sessions."""

    async def run_event() -> None:
        event_bus = EventBus()
        server = acp.ThreadAgentServerACP(lambda _: object(), event_bus=event_bus)
        conn = _FakeConnection()
        server._conn = conn
        server._session_cwds["assistant-thread-1"] = "/workspace"

        event_bus.publish(
            ManagerTurnEnd(
                {
                    "thread_id": "assistant-thread-1",
                    "content": "The developer finished. I reviewed the result.",
                },
            )
        )
        await wait_for_callbacks(event_bus)

        assert len(conn.updates) == 1
        session_id, update = conn.updates[0]
        assert session_id == "assistant-thread-1"
        assert update.session_update == "agent_message_chunk"
        assert update.content.text == "The developer finished. I reviewed the result."

    asyncio.run(run_event())


def test_thread_agent_server_ignores_manager_response_for_inactive_session() -> None:
    """Inactive sessions receive the response through later checkpoint replay."""

    async def run_event() -> None:
        event_bus = EventBus()
        server = acp.ThreadAgentServerACP(lambda _: object(), event_bus=event_bus)
        conn = _FakeConnection()
        server._conn = conn
        event_bus.publish(
            ManagerTurnEnd(
                {
                    "thread_id": "assistant-thread-1",
                    "content": "finished",
                },
            )
        )
        await wait_for_callbacks(event_bus)
        assert conn.updates == []

    asyncio.run(run_event())


def test_thread_agent_server_uses_core_thread_turn(monkeypatch) -> None:
    """ACP prompts hold the core coordinator's per-thread turn lock."""

    async def run_event() -> None:
        calls: list[str] = []

        @asynccontextmanager
        async def thread_turn(thread_id: str) -> AsyncIterator[None]:
            calls.append(f"enter:{thread_id}")
            yield
            calls.append(f"exit:{thread_id}")

        async def fake_prompt(*args: object, **kwargs: object) -> object:
            calls.append("prompt")
            return object()

        monkeypatch.setattr(acp.AgentServerACP, "prompt", fake_prompt)
        server = acp.ThreadAgentServerACP(
            lambda _: object(),
            event_bus=EventBus(),
            thread_turn=thread_turn,
        )
        server._session_cwds["assistant-thread-1"] = "/workspace"
        await server.prompt(
            prompt=[acp.TextContentBlock(type="text", text="hello")],
            session_id="assistant-thread-1",
        )
        assert calls == ["enter:assistant-thread-1", "prompt", "exit:assistant-thread-1"]

    asyncio.run(run_event())


def test_thread_agent_server_serializes_follow_ups_per_session(monkeypatch) -> None:
    """Subagent follow-up prompts do not overlap for one ACP session."""

    async def run_follow_ups() -> None:
        server = acp.ThreadAgentServerACP(lambda _: object(), event_bus=EventBus())
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        active_prompts = 0
        max_active_prompts = 0

        async def fake_prompt(
            self: acp.ThreadAgentServerACP,
            prompt: list[acp.PromptContentBlock],
            session_id: str,
            message_id: str | None = None,
            **kwargs: object,
        ) -> object:
            nonlocal active_prompts
            nonlocal max_active_prompts
            active_prompts += 1
            max_active_prompts = max(max_active_prompts, active_prompts)
            if not first_started.is_set():
                first_started.set()
                await release_first.wait()
            active_prompts -= 1
            return object()

        monkeypatch.setattr(acp.ThreadAgentServerACP, "prompt", fake_prompt)

        first = asyncio.create_task(server._run_subagent_follow_up("assistant-thread-1", "first"))
        await first_started.wait()
        second = asyncio.create_task(server._run_subagent_follow_up("assistant-thread-1", "second"))
        await asyncio.sleep(0)

        assert max_active_prompts == 1
        assert not second.done()

        release_first.set()
        await asyncio.gather(first, second)
        assert max_active_prompts == 1

    asyncio.run(run_follow_ups())


def test_thread_agent_server_starts_follow_up_as_root_trace(monkeypatch) -> None:
    """A delayed manager follow-up does not inherit the completed dispatch trace."""
    tracing_calls: list[dict[str, Any]] = []

    @contextmanager
    def fake_tracing_context(**kwargs: Any):
        tracing_calls.append(kwargs)
        yield

    async def run_follow_up() -> None:
        server = acp.ThreadAgentServerACP(lambda _: object(), event_bus=EventBus())

        async def fake_prompt(**kwargs: object) -> object:
            return object()

        server.prompt = fake_prompt  # type: ignore[method-assign]
        await server._run_subagent_follow_up("assistant-thread-1", "finished")

    monkeypatch.setattr(acp, "tracing_context", fake_tracing_context)
    asyncio.run(run_follow_up())

    assert tracing_calls == [
        {
            "parent": False,
            "tags": ["interrupted-jobs"],
            "metadata": {"assistant_thread_id": "assistant-thread-1"},
        }
    ]


def test_thread_agent_server_terminates_follow_up_output() -> None:
    """A completed background follow-up flushes the TUI's partial line."""

    async def run_follow_up() -> tuple[str, object]:
        server = acp.ThreadAgentServerACP(lambda _: object(), event_bus=EventBus())
        conn = _FakeConnection()
        server._conn = conn

        async def fake_prompt(**kwargs: object) -> object:
            return object()

        server.prompt = fake_prompt  # type: ignore[method-assign]
        await server._run_subagent_follow_up("assistant-thread-1", "finished")
        return conn.updates[-1]

    session_id, update = asyncio.run(run_follow_up())

    assert session_id == "assistant-thread-1"
    assert update.session_update == "agent_message_chunk"
    assert update.content.text == "\n"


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


def test_thread_agent_server_ignores_non_terminal_subagent_events() -> None:
    """Subagent progress events are not displayed by ACP."""

    async def run_event() -> None:
        event_bus = EventBus()
        server = acp.ThreadAgentServerACP(lambda _: object(), event_bus=event_bus)
        conn = _FakeConnection()
        server._conn = conn
        server._session_cwds["assistant-thread-1"] = "/workspace"

        event_bus.publish(
            JobScheduled(
                {
                    "run_id": "run-1",
                    "subagent": "developer",
                    "status": "PENDING",
                    "thread_id": "subagent-thread-1",
                    "launch_metadata": {"assistant_thread_id": "assistant-thread-1"},
                },
            )
        )
        await wait_for_callbacks(event_bus)

        assert conn.updates == []

    asyncio.run(run_event())
