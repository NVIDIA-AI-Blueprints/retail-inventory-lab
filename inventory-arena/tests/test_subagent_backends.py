# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for configured subagent backend construction."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, Never

import pytest
from acp.exceptions import RequestError
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    InitializeResponse,
    McpCapabilities,
    PermissionOption,
    SessionCapabilities,
    SessionCloseCapabilities,
    SessionDeleteCapabilities,
    TextContentBlock,
    ToolCallLocation,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
)

import inventory_arena.services.subagents.backends.acp.backend as acp_backend_module
import inventory_arena.services.subagents.backends.acp.client as acp_client_module
import inventory_arena.services.subagents.backends.acp.process as acp_process_module
from inventory_arena.config import (
    ACPSubagentConfig,
    ClaudeCodeSubagentConfig,
    CodexSubagentConfig,
    EvaluationConfig,
    SubagentConfig,
)
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import (
    ACPSubagentBackend,
    EvaluationProcessBackend,
    SubagentActivityKind,
    SubagentActivityUpdate,
    SubagentJob,
    SubagentJobStatus,
    SubagentMcpServer,
    SubagentReconciliationAction,
    SubagentService,
    SubagentSessionContext,
    SubagentTurnResult,
    build_subagent_backend,
    build_subagent_backends,
)
from inventory_arena.services.subagents.backends.acp.backend import _Adapter
from inventory_arena.services.subagents.errors import SubagentSetupError


class _NoProcess:
    """The process of a fake connection: there is nothing to stop."""

    async def __aexit__(self, *args: object) -> None:
        return None


@dataclass(slots=True)
class _AttachedBackend(ACPSubagentBackend):
    """An ACP backend whose every adapter talks to one fake connection instead of an agent process."""

    connection: Any = None
    init_response: InitializeResponse | None = None

    async def _start(self) -> _Adapter:
        return _Adapter(process_context=_NoProcess(), conn=self.connection, init_response=self.init_response)


async def _open_and_prompt(backend: ACPSubagentBackend, message: str) -> SubagentTurnResult:
    """Open a session, as the runner does before a turn, and prompt it."""
    return await backend.prompt(await backend.new(), message)


def _adapter(connection: object = None) -> _Adapter:
    """Return an adapter around a fake connection."""
    return _Adapter(process_context=_NoProcess(), conn=connection)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "config",
    [
        ACPSubagentConfig(type="acp", command="agent", resumable=False),
        ACPSubagentConfig(type="acp", command="agent", read_only_mode="plan"),
        CodexSubagentConfig(model="gpt-5.4"),
        ClaudeCodeSubagentConfig(model="claude-opus-4-6"),
        EvaluationConfig(runner=["bash", "site.sh"]),
    ],
)
def test_build_subagent_backend_selects_the_backend_from_the_config_type(config: SubagentConfig) -> None:
    """The configuration type, not the subagent name, selects the backend that keeps that configuration."""
    backend = build_subagent_backend("stage-worker", config, "Do stage work")

    assert (backend.name, backend.description) == ("stage-worker", "Do stage work")
    assert backend.config is config  # type: ignore[attr-defined]
    if isinstance(config, EvaluationConfig):
        assert isinstance(backend, EvaluationProcessBackend)
        assert (backend.type, backend.resumable) == ("process", False)
    else:
        assert isinstance(backend, ACPSubagentBackend)
        assert backend.type == "acp" and backend.executor is None
        assert backend.resumable is config.resumable
    assert set(build_subagent_backends({"stage-worker": config}, {"stage-worker": "Do stage work"})) == {
        "stage-worker"
    }


def test_acp_environment_names_are_optional_pass_throughs(monkeypatch: pytest.MonkeyPatch) -> None:
    """ACP environment configuration forwards a value only when it exists."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert "OPENAI_API_KEY" not in acp_backend_module._subprocess_env(("OPENAI_API_KEY",))

    monkeypatch.setenv("OPENAI_API_KEY", "secret")

    assert acp_backend_module._subprocess_env(("OPENAI_API_KEY",))["OPENAI_API_KEY"] == "secret"


def test_acp_backend_allows_permission_once_and_records_activity() -> None:
    """Headless ACP jobs select only a one-time permission option."""
    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(type="acp", command="agent"),
        description="Developer agent",
    )
    options = [
        PermissionOption(option_id="always", name="Allow always", kind="allow_always"),
        PermissionOption(option_id="once", name="Allow once", kind="allow_once"),
    ]
    activity: list[tuple[str, SubagentActivityUpdate]] = []
    backend.set_activity_sink(lambda thread_id, update: activity.append((thread_id, update)))

    response = asyncio.run(
        backend._client.request_permission(
            "session-1",
            ToolCallUpdate(tool_call_id="tool-1", title="Run tests"),
            options,
        )
    )

    assert response.outcome.outcome == "selected"
    assert response.outcome.option_id == "once"  # type: ignore[union-attr]
    assert activity == [
        (
            "session-1",
            SubagentActivityUpdate(
                kind=SubagentActivityKind.PERMISSION,
                message="Run tests",
                tool_call_id="tool-1",
                tool_status="allowed_once",
            ),
        )
    ]


def test_acp_backend_deny_policy_rejects_permission() -> None:
    """Headless ACP jobs can reject every permission request."""
    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(type="acp", command="agent", permission_policy="deny"),
        description="Developer agent",
    )
    activity: list[tuple[str, SubagentActivityUpdate]] = []
    backend.set_activity_sink(lambda thread_id, update: activity.append((thread_id, update)))

    response = asyncio.run(
        backend._client.request_permission(
            "session-1",
            ToolCallUpdate(tool_call_id="tool-1"),
            [PermissionOption(option_id="once", name="Allow once", kind="allow_once")],
        )
    )

    assert response.outcome.outcome == "cancelled"
    assert activity == [
        (
            "session-1",
            SubagentActivityUpdate(
                kind=SubagentActivityKind.PERMISSION,
                message="Use tool",
                tool_call_id="tool-1",
                tool_status="denied",
            ),
        )
    ]


def test_acp_backend_saves_final_message_and_streams_all_activity() -> None:
    """Only the final message is saved; every streamed chunk remains visible."""
    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(type="acp", command="agent"),
        description="Developer agent",
    )
    activity = []
    backend._client.set_activity_sink(lambda session_id, update: activity.append((session_id, update)))

    async def capture_output() -> None:
        for message_id, text in (
            ("message-1", "First"),
            ("message-1", "\n\n"),
            ("message-1", " message"),
            ("message-2", "Second message"),
        ):
            await backend._client.session_update(
                "session-1",
                AgentMessageChunk(
                    session_update="agent_message_chunk",
                    message_id=message_id,
                    content=TextContentBlock(text=text),
                ),
            )

    asyncio.run(capture_output())

    assert backend._client.output_text("session-1") == "Second message"
    # Whitespace-only chunks are streamed too, so saved activity keeps the exact text.
    assert [update.message for _, update in activity] == ["First", "\n\n", " message", "Second message"]


def test_acp_backend_preserves_chunk_joining_without_message_ids() -> None:
    """ACP agents that omit message IDs retain seamless chunk assembly."""
    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(type="acp", command="agent"),
        description="Developer agent",
    )

    async def capture_output() -> None:
        for text in ("First", " message"):
            await backend._client.session_update(
                "session-1",
                AgentMessageChunk(
                    session_update="agent_message_chunk",
                    content=TextContentBlock(text=text),
                ),
            )

    asyncio.run(capture_output())

    assert backend._client.output_text("session-1") == "First message"


def test_acp_backend_waits_for_user_permission_choice() -> None:
    """Interactive ACP requests emit their choices and wait for a resolution."""

    async def scenario() -> None:
        backend = ACPSubagentBackend(
            name="developer",
            config=CodexSubagentConfig(),
            description="Developer agent",
        )
        activity: list[tuple[str, SubagentActivityUpdate]] = []
        backend.set_activity_sink(lambda thread_id, update: activity.append((thread_id, update)))
        options = [
            PermissionOption(option_id="once", name="Allow once", kind="allow_once"),
            PermissionOption(option_id="reject", name="Reject", kind="reject_once"),
        ]

        request = asyncio.create_task(
            backend._client.request_permission(
                "session-1",
                ToolCallUpdate(tool_call_id="tool-1", title="Install dependency"),
                options,
            )
        )
        await asyncio.sleep(0)
        pending = activity[-1][1]

        assert request.done() is False
        assert pending.tool_status == "pending"
        assert pending.permission_id is not None
        assert [option.option_id for option in pending.permission_options] == ["once", "reject"]

        await backend.resolve_permission("session-1", pending.permission_id, "once")
        response = await request

        assert response.outcome.outcome == "selected"
        assert response.outcome.option_id == "once"  # type: ignore[union-attr]
        assert activity[-1][1].tool_status == "allow_once"
        with pytest.raises(RuntimeError, match="no longer pending"):
            await backend.resolve_permission("session-1", pending.permission_id, "once")

    asyncio.run(scenario())


def test_acp_tool_activity_uses_kind_and_location_without_a_title() -> None:
    """Untitled ACP updates use safe descriptive labels instead of call IDs."""
    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(type="acp", command="agent"),
        description="Developer agent",
    )
    activity: list[tuple[str, SubagentActivityUpdate]] = []
    backend.set_activity_sink(lambda thread_id, update: activity.append((thread_id, update)))

    asyncio.run(
        backend._client.session_update(
            "session-1",
            ToolCallUpdate(
                tool_call_id="opaque-call-id",
                kind="edit",
                status="in_progress",
                locations=[ToolCallLocation(path="src/policy.py")],
            ),
        )
    )

    assert activity == [
        (
            "session-1",
            SubagentActivityUpdate(
                kind=SubagentActivityKind.TOOL,
                message="Edit file: src/policy.py",
                tool_call_id="opaque-call-id",
                tool_status="in_progress",
            ),
        )
    ]


def test_acp_tool_activity_captures_start_before_partial_updates() -> None:
    """ACP start metadata reaches the frontend before status-only updates."""
    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(type="acp", command="agent"),
        description="Developer agent",
    )
    activity: list[SubagentActivityUpdate] = []
    backend.set_activity_sink(lambda _thread_id, update: activity.append(update))

    asyncio.run(
        backend._client.session_update(
            "session-1",
            ToolCallStart(
                session_update="tool_call",
                tool_call_id="call-1",
                title="Run focused tests",
                kind="execute",
                status="in_progress",
            ),
        )
    )
    asyncio.run(
        backend._client.session_update(
            "session-1",
            ToolCallProgress(
                session_update="tool_call_update",
                tool_call_id="call-1",
                status="completed",
            ),
        )
    )

    assert activity == [
        SubagentActivityUpdate(
            kind=SubagentActivityKind.TOOL,
            message="Run focused tests",
            tool_call_id="call-1",
            tool_status="in_progress",
        ),
        SubagentActivityUpdate(
            kind=SubagentActivityKind.TOOL,
            message="Use tool",
            tool_call_id="call-1",
            tool_status="completed",
        ),
    ]


def test_acp_process_starts_in_isolated_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """ACP subprocesses do not share Arena's terminal process group, which is stopped after the connection."""
    subprocess_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    stopped: list[tuple[object, bool]] = []
    process = SimpleNamespace(pid=4242, stdin=object(), stdout=object(), stderr=None)

    class FakeConnection:
        """Record ACP connection cleanup."""

        closed = False

        async def close(self) -> None:
            """Record connection closure."""
            self.closed = True

    connection = FakeConnection()

    async def fake_create_subprocess_exec(*args: object, **kwargs: object) -> SimpleNamespace:
        subprocess_calls.append((args, kwargs))
        return process

    async def record_stop(stopped_process: object) -> None:
        stopped.append((stopped_process, connection.closed))

    monkeypatch.setattr(acp_process_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(acp_process_module, "connect_to_agent", lambda *_args, **_kwargs: connection)
    monkeypatch.setattr(acp_process_module, "_stop_process", record_stop)

    async def run_process() -> None:
        async with acp_process_module.spawn_isolated_agent_process(
            object(),  # type: ignore[arg-type]
            "npx",
            "codex-acp",
            env={"OPENAI_API_KEY": "secret"},
            cwd="/workspace",
        ) as (actual_connection, actual_process):
            assert actual_connection is connection
            assert actual_process is process

    asyncio.run(run_process())

    assert stopped == [(process, True)]
    assert subprocess_calls == [
        (
            ("npx", "codex-acp"),
            {
                "stdin": acp_process_module.aio_subprocess.PIPE,
                "stdout": acp_process_module.aio_subprocess.PIPE,
                "stderr": acp_process_module.aio_subprocess.PIPE,
                "env": acp_process_module.default_environment() | {"OPENAI_API_KEY": "secret"},
                "cwd": "/workspace",
                "start_new_session": True,
            },
        )
    ]


@pytest.mark.parametrize("resumable", [False, True])
def test_acp_reconciliation_interrupts_every_run_a_restart_ended(resumable: bool) -> None:
    """An ACP turn never outlives its agent process, so a restart interrupts the run, which its stage reruns."""
    config = ACPSubagentConfig(type="acp", command="agent", resumable=resumable)
    backend = ACPSubagentBackend(name="worker", config=config, description="Worker")
    for job in (
        SubagentJob(subagent="worker", thread_id="session-1", status=SubagentJobStatus.RUNNING),
        SubagentJob(subagent="worker", thread_id="session-1", status=SubagentJobStatus.WAITING),
    ):
        outcome = asyncio.run(backend.reconcile(job))

        assert outcome.action is SubagentReconciliationAction.INTERRUPT
        assert outcome.reason == "Arena restarted during this run."
        assert outcome.result is None


def test_acp_backend_launches_through_mocked_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """ACP backends initialize and close their command-launched process."""

    class FakeConnection:
        """Minimal initialized ACP connection."""

        initialized = False

        def __init__(self) -> None:
            self.prompts: list[tuple[str, list[TextContentBlock]]] = []

        async def prompt(self, *, session_id: str, prompt: list[TextContentBlock]) -> object:
            """Capture the generated ACP 1.0 prompt models."""
            self.prompts.append((session_id, prompt))
            return SimpleNamespace(stop_reason="end_turn")

        async def initialize(self, **kwargs: object) -> None:
            """Record ACP initialization."""
            self.initialized = True

        async def new_session(self, *, cwd: str, mcp_servers: list[object]) -> object:
            """Return a synthetic ACP session."""
            assert mcp_servers == []
            return SimpleNamespace(session_id="session-1")

    class FakeProcessContext:
        """Record process context entry and exit."""

        def __init__(self) -> None:
            self.connection = FakeConnection()
            self.exited = False

        async def __aenter__(self) -> tuple[FakeConnection, object]:
            return self.connection, SimpleNamespace(stderr=None, returncode=None)

        async def __aexit__(self, *args: object) -> None:
            self.exited = True

    process_context = FakeProcessContext()
    monkeypatch.setattr(acp_backend_module, "spawn_isolated_agent_process", lambda *args, **kwargs: process_context)
    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(type="acp", command="npx"),
        description="Developer agent",
    )

    async def run_backend() -> None:
        assert await backend.new() == "session-1"
        assert process_context.connection.initialized
        result = await backend.prompt("session-1", "Implement the plan.")
        assert result.state == "completed"
        assert process_context.connection.prompts == [("session-1", [TextContentBlock(text="Implement the plan.")])]
        assert process_context.connection.prompts[0][1][0].model_dump(exclude_none=True) == {
            "type": "text",
            "text": "Implement the plan.",
        }
        await backend.close()

    asyncio.run(run_backend())

    assert process_context.exited
    assert backend._adapters == {}


def test_acp_backend_closes_process_when_initialization_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """ACP backends clean up subprocesses that fail protocol initialization."""

    class FailingConnection:
        """ACP connection that fails initialization."""

        async def initialize(self, **kwargs: object) -> None:
            """Fail ACP initialization."""
            raise ConnectionError("Connection closed")

    class FakeProcessContext:
        """Record process cleanup after failed initialization."""

        exited = False

        class Stderr:
            """Return one adapter diagnostic before reaching EOF."""

            chunks = iter((b"npm error package not found\nAuthorization: Bearer private-token\n", b""))

            async def read(self, size: int) -> bytes:
                del size
                return next(self.chunks)

        async def __aenter__(self) -> tuple[FailingConnection, object]:
            return FailingConnection(), SimpleNamespace(stderr=self.Stderr())

        async def __aexit__(self, *args: object) -> None:
            self.exited = True

    process_context = FakeProcessContext()
    monkeypatch.setattr(acp_backend_module, "spawn_isolated_agent_process", lambda *args, **kwargs: process_context)
    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(type="acp", command="npx"),
        description="Developer agent",
    )

    with pytest.raises(SubagentSetupError) as exc_info:
        asyncio.run(backend.new())

    assert exc_info.value.failure.category == "adapter_package_unavailable"
    assert "npm could not find the agent package" in str(exc_info.value)
    assert "private-token" not in str(exc_info.value)
    assert not exc_info.value.failure.retryable
    assert process_context.exited
    assert backend._adapters == {}


def test_agent_launch_error_has_no_host_path() -> None:
    """A missing executable is actionable without exposing private launch details."""

    async def fail_launch(*_args: object, **_kwargs: object) -> Never:
        raise FileNotFoundError("/private/path/to/agent")

    backend = ACPSubagentBackend(
        name="developer", config=ACPSubagentConfig(type="acp", command="agent"), description="Developer agent",
        executor=fail_launch,
    )

    with pytest.raises(SubagentSetupError) as caught:
        asyncio.run(backend.new())

    assert caught.value.failure.operation == "process launch"
    assert "agent executable or working directory could not be found" in str(caught.value)
    assert "/private/path" not in str(caught.value)


def test_acp_backend_request_error_includes_protocol_data_and_stderr() -> None:
    """ACP request failures expose adapter diagnostics to the caller."""
    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(type="acp", command="codex-acp"),
        description="Developer agent",
    )
    adapter = _adapter()
    adapter.stderr_chunks.append("codex adapter failed to start a turn\n")

    message = backend._error_message(adapter, "prompt", RequestError.internal_error({"cause": "model unavailable"}))

    assert "ACP prompt failed for subagent developer: Internal error (code -32603)" in message
    assert "ACP error data: {'cause': 'model unavailable'}" in message
    assert "ACP subprocess stderr:\ncodex adapter failed to start a turn" in message


def test_acp_backend_applies_configured_model() -> None:
    """ACP backends apply the configured model option to a session."""

    class FakeConnection:
        """Record ACP configuration requests."""

        def __init__(self) -> None:
            self.requests: list[dict[str, str]] = []

        async def set_config_option(self, **kwargs: str) -> object:
            """Record one session configuration request."""
            self.requests.append(kwargs)
            return object()

    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(
            type="acp",
            command="codex-acp",
            model="gpt-5.4",
            model_config_id="codex_model",
        ),
        description="Developer agent",
    )
    connection = FakeConnection()

    asyncio.run(backend._configure_session(_adapter(connection), "session-1", read_only=False))

    assert connection.requests == [{"config_id": "codex_model", "session_id": "session-1", "value": "gpt-5.4"}]


@pytest.mark.parametrize(("read_only_mode", "expected"), [("plan", "plan"), (None, "auto")])
def test_read_only_sessions_use_the_agents_read_only_mode_when_it_has_one(
    read_only_mode: str | None, expected: str,
) -> None:
    """A read-only stage's new or loaded session runs in the read-only mode, or the configured mode without one."""
    backend = _session_backend(session_mode="auto")
    backend.config.read_only_mode = read_only_mode
    connection = _SessionConnection()
    backend.connection = connection

    async def open_sessions() -> None:
        await backend.new(SubagentSessionContext(read_only=True))
        await backend.resume("saved-session", SubagentSessionContext(read_only=True))

    asyncio.run(open_sessions())

    modes = [params["mode_id"] for method, params in connection.requests if method == "session/set_mode"]
    assert modes == [expected, expected]


@pytest.mark.parametrize("endpoint", ["manager", "judge"])
def test_resumed_session_receives_the_current_runs_endpoint_and_credential(endpoint: str) -> None:
    """Loading an existing thread injects the current run's MCP configuration, including headers."""
    backend = _session_backend()
    connection = _SessionConnection()
    backend.connection = connection
    path = "/mcp-judge/" if endpoint == "judge" else "/mcp/"
    headers = (("X-Arena-Token", "current-run-token"),) if endpoint == "judge" else ()
    server = SubagentMcpServer(name=f"arena_{endpoint}_12345678", url=f"http://localhost:57341{path}", headers=headers)
    asyncio.run(backend.resume("saved-session", SubagentSessionContext(read_only=True, mcp_servers=(server,))))
    method, params = connection.requests[0]
    assert method == "session/load"
    injected = params["mcp_servers"][0]
    assert (injected.name, injected.url) == (server.name, server.url)
    assert [(header.name, header.value) for header in injected.headers] == list(headers)


def test_a_sandboxed_agent_runs_every_session_in_its_sandbox_mode() -> None:
    """Through an executor, read-only and other sessions use the sandbox mode; on the host they keep their modes."""

    async def executor(*_args: object, **_kwargs: object) -> Any:
        raise AssertionError("the attached backend starts no process")

    def modes(*, sandboxed: bool) -> tuple[list[str], dict[str, str]]:
        backend = _session_backend(session_mode="agent")
        backend.config.read_only_mode = "read-only"
        backend.config.sandbox_mode = "agent-full-access"
        backend.executor = executor if sandboxed else None
        connection = _SessionConnection()
        backend.connection = connection

        async def open_sessions() -> None:
            await backend.new(SubagentSessionContext(read_only=True))
            await backend.resume("saved-session")

        asyncio.run(open_sessions())
        chosen = [params["mode_id"] for method, params in connection.requests if method == "session/set_mode"]
        return chosen, backend._process_env()

    sandboxed, sandboxed_env = modes(sandboxed=True)
    assert sandboxed == ["agent-full-access", "agent-full-access"]
    assert sandboxed_env["INITIAL_AGENT_MODE"] == "agent-full-access"
    host, host_env = modes(sandboxed=False)
    assert host == ["read-only", "agent"] and host_env["INITIAL_AGENT_MODE"] == "agent"
    # The presets fix their unrestricted modes for a sandbox.
    assert CodexSubagentConfig().sandbox_mode == "agent-full-access"
    assert ClaudeCodeSubagentConfig().sandbox_mode == "bypassPermissions"
    with pytest.raises(ValueError):
        CodexSubagentConfig(sandbox_mode="read-only")


def test_acp_backend_applies_session_mode_to_new_and_loaded_sessions() -> None:
    """ACP backends apply the configured mode to new and loaded sessions."""

    class FakeConnection:
        """Record ACP session lifecycle requests."""

        def __init__(self) -> None:
            self.requests: list[tuple[str, str]] = []

        async def new_session(self, *, cwd: str, mcp_servers: list[object]) -> object:
            """Create a synthetic session."""
            self.requests.append(("new", cwd))
            return SimpleNamespace(session_id="session-1")

        async def load_session(self, *, cwd: str, session_id: str, mcp_servers: list[object]) -> object:
            """Load a synthetic session."""
            self.requests.append(("load", session_id))
            return object()

        async def set_session_mode(self, **kwargs: str) -> object:
            """Record one session mode request."""
            self.requests.append((kwargs["session_id"], kwargs["mode_id"]))
            return object()

    connection = FakeConnection()
    backend = _AttachedBackend(
        name="developer",
        config=ACPSubagentConfig(
            type="acp",
            command="codex-acp",
            session_mode="auto",
        ),
        description="Developer agent",
        connection=connection,
        init_response=InitializeResponse(protocol_version=1, agent_capabilities=AgentCapabilities(load_session=True)),
    )

    async def configure_sessions() -> None:
        assert await backend.new() == "session-1"
        assert await backend.resume("session-2") == "session-2"

    asyncio.run(configure_sessions())

    assert connection.requests == [
        ("new", str(backend._workspace_root)),
        ("session-1", "auto"),
        ("load", "session-2"),
        ("session-2", "auto"),
    ]


def test_acp_client_rejects_unsupported_mcp_proxy_calls() -> None:
    """The SDK-required MCP proxy callback cannot silently accept unsupported operations."""
    client = acp_client_module._ACPBackendClient("deny")
    with pytest.raises(RequestError) as caught:
        asyncio.run(client.mcp_message(server_id="server-1", request_id="request-1", method="tools/list"))
    assert caught.value.code == -32601
    assert caught.value.data == {"method": "mcp/message"}


def _session_backend(
    *,
    session_mode: str | None = "read-only",
    permission_policy: Literal["ask", "allow_once", "deny"] = "deny",
    session_capabilities: SessionCapabilities | None = None,
    http_mcp: bool = True,
    load_session: bool = True,
) -> ACPSubagentBackend:
    """Create a backend whose agents advertise the given capabilities; tests set its fake connection."""
    return _AttachedBackend(
        name="judge",
        config=ACPSubagentConfig(
            type="acp",
            command="agent",
            session_mode=session_mode,
            permission_policy=permission_policy,
        ),
        description="Judge",
        init_response=InitializeResponse(
            protocol_version=1,
            agent_capabilities=AgentCapabilities(
                load_session=load_session,
                mcp_capabilities=McpCapabilities(http=http_mcp),
                session_capabilities=session_capabilities or SessionCapabilities(delete=SessionDeleteCapabilities()),
            ),
        ),
    )


class _SessionConnection:
    """Record the session lifecycle requests a backend sends to its agent."""

    def __init__(
        self, *, fail_mode: bool = False, hang: str | None = None, load_error: RequestError | None = None,
        new_error: Exception | None = None,
    ) -> None:
        self.requests: list[tuple[str, dict[str, object]]] = []
        self.fail_mode = fail_mode
        self.hang = hang
        self.load_error = load_error
        self.new_error = new_error
        self.prompts: list[str] = []
        self.stop_reasons: list[str] = []
        self.on_prompt: Callable[[str], Awaitable[None]] | None = None
        self._conn = SimpleNamespace(send_request=self._send_request)

    async def _send_request(self, method: str, params: dict[str, object]) -> dict[str, object]:
        self.requests.append((method, params))
        return {}

    async def _answer(self, method: str, params: dict[str, object]) -> None:
        """Record a request, then never answer it when the test says so."""
        self.requests.append((method, params))
        if method == self.hang:
            await asyncio.Event().wait()

    async def new_session(self, *, cwd: str, mcp_servers: list[object]) -> object:
        await self._answer("session/new", {"cwd": cwd, "mcp_servers": mcp_servers})
        if self.new_error is not None:
            raise self.new_error
        return SimpleNamespace(session_id="session-1")

    async def load_session(self, *, cwd: str, session_id: str, mcp_servers: list[object]) -> object:
        await self._answer("session/load", {"session_id": session_id, "mcp_servers": mcp_servers})
        if self.load_error is not None:
            raise self.load_error
        return object()

    async def set_session_mode(self, *, session_id: str, mode_id: str) -> object:
        await self._answer("session/set_mode", {"session_id": session_id, "mode_id": mode_id})
        if self.fail_mode:
            raise RequestError.invalid_params({"mode": mode_id})
        return object()

    async def delete_session(self, *, session_id: str) -> object:
        self.requests.append(("session/delete", {"session_id": session_id}))
        return object()

    async def close_session(self, *, session_id: str) -> object:
        self.requests.append(("session/close", {"session_id": session_id}))
        return object()

    async def cancel(self, *, session_id: str) -> None:
        self.requests.append(("session/cancel", {"session_id": session_id}))

    async def prompt(self, *, session_id: str, prompt: list[TextContentBlock]) -> object:
        self.prompts.append(prompt[0].text)
        if self.on_prompt is not None:
            await self.on_prompt(session_id)
        return SimpleNamespace(stop_reason=self.stop_reasons.pop(0) if self.stop_reasons else "end_turn")


def test_new_session_uses_its_context_for_directory_mcp_servers_and_title(tmp_path: Path) -> None:
    """A session context sets the session's directory, adds Arena's server, and names it."""
    backend = _session_backend()
    connection = _SessionConnection()
    backend.connection = connection
    created: list[tuple[str, int]] = []
    context = SubagentSessionContext(
        cwd=tmp_path,
        mcp_servers=(
            SubagentMcpServer(
                name="arena_judge_1a2b3c4d", url="http://127.0.0.1:9/mcp-judge/", headers=(("X-Arena-Token", "t"),),
            ),
        ),
        title="Arena judge run-1",
        on_created=lambda session_id: created.append((session_id, len(connection.requests))),
    )

    assert asyncio.run(backend.new(context)) == "session-1"

    method, params = connection.requests[0]
    assert (method, params["cwd"]) == ("session/new", str(tmp_path))
    (server,) = params["mcp_servers"]  # type: ignore[misc]
    assert server.model_dump(by_alias=True, exclude_none=True) == {
        "type": "http",
        "name": "arena_judge_1a2b3c4d",
        "url": "http://127.0.0.1:9/mcp-judge/",
        "headers": [{"name": "X-Arena-Token", "value": "t"}],
    }
    # The run learns its session before Arena configures it.
    assert created == [("session-1", 1)]
    assert connection.requests[1:] == [
        ("session/set_mode", {"session_id": "session-1", "mode_id": "read-only"}),
        ("session/set_title", {"sessionId": "session-1", "title": "Arena judge run-1"}),
    ]
    assert backend._client._injected_mcp_servers["session-1"] == frozenset({"arena_judge_1a2b3c4d"})


def test_new_session_without_http_mcp_support_fails_before_creating_a_session(tmp_path: Path) -> None:
    """An agent that cannot reach HTTP MCP servers never starts a session without Arena's tools."""
    backend = _session_backend(http_mcp=False)
    connection = _SessionConnection()
    backend.connection = connection
    context = SubagentSessionContext(cwd=tmp_path, mcp_servers=(SubagentMcpServer(name="arena_judge_1a2b3c4d", url="http://x"),))

    with pytest.raises(RuntimeError, match="does not advertise HTTP MCP servers"):
        asyncio.run(backend.new(context))

    assert connection.requests == []


def test_new_session_is_released_when_its_configuration_fails(tmp_path: Path) -> None:
    """A session that cannot be configured does not linger in the agent."""
    backend = _session_backend()
    connection = _SessionConnection(fail_mode=True)
    backend.connection = connection

    with pytest.raises(RuntimeError, match="session mode configuration failed"):
        asyncio.run(backend.new(SubagentSessionContext(cwd=tmp_path)))

    assert connection.requests[-1] == ("session/delete", {"session_id": "session-1"})
    assert "session-1" not in backend._adapters


@pytest.mark.parametrize(
    ("capabilities", "expected"),
    [
        (SessionCapabilities(delete=SessionDeleteCapabilities(), close=SessionCloseCapabilities()), "session/delete"),
        (SessionCapabilities(close=SessionCloseCapabilities()), "session/close"),
        (SessionCapabilities(), None),
    ],
)
def test_release_deletes_or_closes_known_sessions(
    tmp_path: Path, capabilities: SessionCapabilities, expected: str | None,
) -> None:
    """Released sessions are deleted where advertised, otherwise closed, and forgotten."""
    backend = _session_backend(session_capabilities=capabilities)
    connection = _SessionConnection()
    backend.connection = connection

    async def scenario() -> None:
        session_id = await backend.new(SubagentSessionContext(cwd=tmp_path))
        connection.requests.clear()
        await backend.release(session_id)
        # Releasing again, or releasing an unknown session, sends nothing.
        await backend.release(session_id)
        await backend.release("unknown-session")

    asyncio.run(scenario())

    assert connection.requests == ([] if expected is None else [(expected, {"session_id": "session-1"})])
    assert "session-1" not in backend._adapters


def test_release_and_stop_never_start_an_agent_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cleanup of a disconnected backend has nothing to cancel or delete."""
    backend = _session_backend()

    def fail_spawn(*args: object, **kwargs: object) -> object:
        raise AssertionError("cleanup must not launch the agent")

    monkeypatch.setattr(acp_backend_module, "spawn_isolated_agent_process", fail_spawn)

    asyncio.run(backend.stop("session-1"))
    asyncio.run(backend.release("session-1"))


def test_session_mode_is_also_the_agents_initial_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sessions start in the configured mode before Arena selects it explicitly."""
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    env = _session_backend(session_mode="read-only")._process_env()

    assert env["INITIAL_AGENT_MODE"] == "read-only"
    assert "INITIAL_AGENT_MODE" not in _session_backend(session_mode=None)._process_env()


_TELL_CODEX = "No, and tell Codex what to do differently"
_MCP_APPROVAL_OPTIONS = [
    PermissionOption(option_id="allow_once", name="Allow", kind="allow_once"),
    PermissionOption(option_id="allow_session", name="Allow for this session", kind="allow_always"),
    PermissionOption(option_id="allow_always", name="Always allow", kind="allow_always"),
    PermissionOption(option_id="cancel", name="Cancel", kind="reject_once"),
]


def _report_mcp_call(backend: ACPSubagentBackend, server: str, *, call_id: str = "exec-1") -> None:
    """Report an MCP tool call the way Codex does before asking to approve it."""
    asyncio.run(
        backend._client.session_update(
            "session-1",
            ToolCallStart(
                session_update="tool_call",
                tool_call_id=call_id,
                title=f"mcp.{server}.move_experiment",
                kind="execute",
                status="in_progress",
                raw_input={"server": server, "tool": "move_experiment", "arguments": {}},
            ),
        )
    )


@pytest.mark.parametrize("policy", ["deny", "ask", "allow_once"])
def test_calls_to_injected_mcp_servers_are_approved_once(policy: Literal["ask", "allow_once", "deny"]) -> None:
    """Arena approves its own tools once under every policy and never approves them persistently."""
    backend = _session_backend(permission_policy=policy)
    backend._client.set_injected_mcp_servers("session-1", ["arena_judge_1a2b3c4d"])
    activity: list[SubagentActivityUpdate] = []
    backend.set_activity_sink(lambda _session_id, update: activity.append(update))
    _report_mcp_call(backend, "arena_judge_1a2b3c4d")

    response = asyncio.run(
        backend._client.request_permission(
            "session-1",
            ToolCallUpdate(tool_call_id="exec-1", kind="execute", status="pending"),
            _MCP_APPROVAL_OPTIONS,
            is_mcp_tool_approval=True,
        )
    )

    assert response.outcome.outcome == "selected"
    assert response.outcome.option_id == "allow_once"  # type: ignore[union-attr]
    assert activity[-1].message == "mcp.arena_judge_1a2b3c4d.move_experiment"
    assert activity[-1].tool_status == "allowed_once"
    assert not backend._client.declined_during_turn("session-1")


def test_injected_server_named_by_an_uncorrelated_approval_is_approved() -> None:
    """An approval that names its server directly needs no earlier tool call report."""
    backend = _session_backend()
    backend._client.set_injected_mcp_servers("session-1", ["arena_judge_1a2b3c4d"])

    response = asyncio.run(
        backend._client.request_permission(
            "session-1",
            ToolCallUpdate(tool_call_id="exec-9", raw_input={"serverName": "arena_judge_1a2b3c4d"}),
            _MCP_APPROVAL_OPTIONS,
            is_mcp_tool_approval=True,
        )
    )

    assert response.outcome.option_id == "allow_once"  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("injected", "server", "approval_flag"),
    [
        (["arena_judge_1a2b3c4d"], "codex_apps", True),
        ([], "arena_judge_1a2b3c4d", True),
        (["arena_judge_1a2b3c4d"], "arena_judge_1a2b3c4d", False),
    ],
)
def test_deny_policy_declines_other_tool_approvals(
    injected: list[str], server: str, approval_flag: bool,
) -> None:
    """Other servers, servers Arena did not add here, and unflagged requests are declined once."""
    backend = _session_backend()
    backend._client.set_injected_mcp_servers("session-1", injected)
    _report_mcp_call(backend, server)
    meta = {"is_mcp_tool_approval": True} if approval_flag else {}

    response = asyncio.run(
        backend._client.request_permission(
            "session-1",
            ToolCallUpdate(tool_call_id="exec-1", kind="execute", status="pending"),
            _MCP_APPROVAL_OPTIONS,
            **meta,
        )
    )

    assert response.outcome.outcome == "selected"
    assert response.outcome.option_id == "cancel"  # type: ignore[union-attr]
    assert backend._client.declined_during_turn("session-1")


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (
            [
                PermissionOption(option_id="allow_once", name="Yes, proceed", kind="allow_once"),
                PermissionOption(option_id="cancel", name=_TELL_CODEX, kind="reject_once"),
                PermissionOption(option_id="decline", name="No, continue without running it", kind="reject_once"),
            ],
            "decline",
        ),
        (
            [
                PermissionOption(option_id="allow_once", name="Yes, proceed", kind="allow_once"),
                PermissionOption(option_id="cancel", name=_TELL_CODEX, kind="reject_once"),
            ],
            "cancel",
        ),
        ([PermissionOption(option_id="always", name="Always", kind="allow_always")], None),
    ],
)
def test_deny_policy_prefers_declines_that_let_the_turn_continue(
    options: list[PermissionOption], expected: str | None,
) -> None:
    """Commands and edits are declined with the least disruptive reject option."""
    backend = _session_backend()

    response = asyncio.run(
        backend._client.request_permission(
            "session-1", ToolCallUpdate(tool_call_id="exec-2", title="touch probe.txt", kind="execute"), options,
        )
    )

    if expected is None:
        assert response.outcome.outcome == "cancelled"
    else:
        assert response.outcome.option_id == expected  # type: ignore[union-attr]
    assert backend._client.declined_during_turn("session-1")


def _decline_during_prompt(backend: ACPSubagentBackend) -> Callable[[str], Awaitable[None]]:
    """Make the agent request a command, which the deny policy declines, during a turn."""

    async def request_command(session_id: str) -> None:
        await backend._client.request_permission(
            session_id,
            ToolCallUpdate(tool_call_id="exec-1", title="touch probe.txt", kind="execute"),
            [PermissionOption(option_id="cancel", name="No", kind="reject_once")],
        )

    return request_command


@pytest.mark.parametrize(("declined_turns", "state"), [(1, "completed"), (2, "completed"), (3, "failed")])
def test_turns_ended_by_a_decline_are_resumed_at_most_twice(declined_turns: int, state: str) -> None:
    """A deny decline that ends the turn leads to two requests to continue, then a failed turn."""
    backend = _session_backend()
    connection = _SessionConnection()
    connection.stop_reasons = ["cancelled"] * declined_turns
    connection.on_prompt = _decline_during_prompt(backend)
    backend.connection = connection
    progress: list[str] = []
    backend.set_activity_sink(
        lambda _session_id, update: progress.append(update.message)
        if update.kind is SubagentActivityKind.PROGRESS else None
    )

    result = asyncio.run(_open_and_prompt(backend, "Review the experiment."))

    assert result.state == state
    assert connection.prompts[0] == "Review the experiment."
    assert len(connection.prompts) == min(declined_turns + 1, 3)
    assert all("continue using read-only access" in prompt for prompt in connection.prompts[1:])
    assert len(progress) == len(connection.prompts) - 1
    if state == "failed":
        assert "including after 2 requests to continue" in result.output


def test_a_stopped_turn_stays_cancelled_after_a_decline() -> None:
    """Arena's own stop is not mistaken for an agent ending its turn after a decline."""
    backend = _session_backend()
    connection = _SessionConnection()
    connection.stop_reasons = ["cancelled"]
    decline = _decline_during_prompt(backend)

    async def decline_then_stop(session_id: str) -> None:
        await decline(session_id)
        await backend.stop(session_id)

    connection.on_prompt = decline_then_stop
    backend.connection = connection

    result = asyncio.run(_open_and_prompt(backend, "Review the experiment."))

    assert result.state == "cancelled"
    assert len(connection.prompts) == 1
    assert ("session/cancel", {"session_id": "session-1"}) in connection.requests


@pytest.mark.parametrize(
    ("stop_reason", "state"),
    [
        ("end_turn", "completed"),
        ("cancelled", "cancelled"),
        ("refusal", "failed"),
        ("max_tokens", "failed"),
        ("max_turn_requests", "failed"),
    ],
)
def test_only_an_ended_turn_completes(stop_reason: str, state: str) -> None:
    """A refused or truncated turn fails with its stop reason and the agent's last text."""
    backend = _session_backend()
    connection = _SessionConnection()
    connection.stop_reasons = [stop_reason]

    async def reply(session_id: str) -> None:
        chunk = AgentMessageChunk(session_update="agent_message_chunk", content=TextContentBlock(text="Half done."))
        await backend._client.session_update(session_id, chunk)

    connection.on_prompt = reply
    backend.connection = connection

    result = asyncio.run(_open_and_prompt(backend, "Implement the plan."))

    assert result.state == state
    if state == "failed":
        assert result.output == f"The agent ended its turn with stop reason {stop_reason}.\n\nHalf done."
    else:
        assert result.output == "Half done."


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_agent_start_times_out(monkeypatch: pytest.MonkeyPatch, cleanup_fails: bool) -> None:
    """An initialize timeout can be retried only after the process closes cleanly."""

    class SilentConnection:
        async def initialize(self, **kwargs: object) -> None:
            await asyncio.Event().wait()

    class Stderr:
        chunks = iter((b"downloading adapter\n", b""))

        async def read(self, size: int) -> bytes:
            return next(self.chunks)

    class ProcessContext:
        exited = False

        async def __aenter__(self) -> tuple[SilentConnection, object]:
            return SilentConnection(), SimpleNamespace(stderr=Stderr(), returncode=None)

        async def __aexit__(self, *args: object) -> None:
            self.exited = True
            if cleanup_fails:
                raise RuntimeError("cleanup failed with private-token")

    process_context = ProcessContext()
    monkeypatch.setattr(acp_backend_module, "spawn_isolated_agent_process", lambda *args, **kwargs: process_context)
    monkeypatch.setattr(acp_backend_module, "_START_TIMEOUT_SECONDS", 0.05)
    backend = ACPSubagentBackend(name="judge", config=ACPSubagentConfig(type="acp", command="npx"), description="J")

    with pytest.raises(SubagentSetupError) as caught:
        asyncio.run(asyncio.wait_for(backend.new(), 5))

    assert "ACP initialization failed for subagent judge: no response within 0.05 seconds" in str(caught.value)
    assert "downloading adapter" not in str(caught.value)
    assert "private-token" not in str(caught.value)
    assert caught.value.failure.transport_cause == "timeout"
    assert caught.value.failure.retryable is not cleanup_fails
    assert process_context.exited and backend._adapters == {}


@pytest.mark.parametrize(
    ("hang", "operation"),
    [
        ("session/new", "session creation"),
        ("session/set_mode", "session mode configuration"),
        ("session/load", "session load"),
    ],
)
def test_session_setup_times_out(monkeypatch: pytest.MonkeyPatch, hang: str, operation: str) -> None:
    """A session the agent never finishes setting up fails the dispatch instead of holding it."""
    monkeypatch.setattr(acp_backend_module, "_SESSION_SETUP_TIMEOUT_SECONDS", 0.05)
    backend = _session_backend()
    backend.connection = _SessionConnection(hang=hang)
    start = backend.resume("saved-session") if hang == "session/load" else backend.new()

    message = f"ACP {operation} failed for subagent judge: no response within 0.05"
    with pytest.raises(SubagentSetupError, match=message) as caught:
        asyncio.run(asyncio.wait_for(start, 5))
    assert not caught.value.failure.retryable


@pytest.mark.parametrize(
    ("error", "category", "http_status", "retryable"),
    [
        (RequestError.internal_error({"httpStatus": 503}), "upstream_http", 503, True),
        (RequestError.internal_error({"httpStatus": "503"}), "unknown", None, False),
        (RequestError.auth_required({"httpStatus": 503}), "authentication_required", 503, False),
        (RequestError("private-token", "Internal error"), "unknown", None, False),  # type: ignore[arg-type]
        (ConnectionError("Connection closed; private-token"), "connection_closed", None, False),
        (ValueError("Invalid ACP response containing private-token"), "unknown", None, False),
    ],
)
def test_session_creation_classifies_safe_setup_errors(
    error: Exception, category: str, http_status: int | None, retryable: bool,
) -> None:
    """Only an explicit transient HTTP status on an internal ACP error makes session creation retryable."""
    backend = _session_backend()
    backend.connection = _SessionConnection(new_error=error)

    with pytest.raises(SubagentSetupError) as caught:
        asyncio.run(backend.new())

    failure = caught.value.failure
    assert (failure.operation, failure.category, failure.http_status) == ("session creation", category, http_status)
    assert failure.retryable is retryable
    assert "private-token" not in failure.summary
    assert backend._adapters == {}


def test_setup_metadata_keeps_only_a_safe_correlation_id() -> None:
    """A known correlation ID can be recorded without exposing the rest of the request error."""
    backend = _session_backend()
    request_id = "req_7b00cfba2399c220f9a688402fa140ea"
    backend.connection = _SessionConnection(new_error=RequestError.internal_error({
        "correlation_id": request_id,
        "headers": {"Authorization": "Bearer private-token"},
        "url": "https://private.example/",
    }))

    with pytest.raises(SubagentSetupError) as caught:
        asyncio.run(backend.new())

    failure = caught.value.failure
    assert failure.correlation_id == request_id
    assert "private-token" not in failure.model_dump_json()
    assert "private.example" not in failure.model_dump_json()


@pytest.mark.parametrize(
    ("loadable", "error"),
    [
        (False, None),
        (True, RequestError.resource_not_found("saved-session")),
        (True, RequestError.method_not_found("session/load")),
    ],
)
def test_resume_starts_a_new_session_when_the_saved_one_cannot_load(loadable: bool, error: RequestError | None) -> None:
    """A missing session or unsupported session load can be replaced by a new session."""
    backend = _session_backend(load_session=loadable, session_mode=None)
    connection = _SessionConnection(load_error=error)
    backend.connection = connection

    assert asyncio.run(backend.resume("saved-session")) == "session-1"

    methods = [method for method, _ in connection.requests]
    assert methods == (["session/load", "session/new"] if loadable else ["session/new"])
    assert set(backend._adapters) == {"session-1"}


def test_resume_reports_unknown_errors_without_replacing_the_session() -> None:
    """An unknown session load failure says nothing about whether the old session still exists."""
    backend = _session_backend()
    connection = _SessionConnection(load_error=RequestError.internal_error({"details": "private-token"}))
    backend.connection = connection

    with pytest.raises(SubagentSetupError) as caught:
        asyncio.run(backend.resume("saved-session"))

    assert caught.value.failure.acp_code == -32603
    assert caught.value.failure.category == "unknown"
    assert not caught.value.failure.retryable
    assert "private-token" not in str(caught.value)
    assert [method for method, _ in connection.requests] == ["session/load"]
    assert backend._adapters == {}


_AGENT_SCRIPT = r"""
import json, os, subprocess, sys

mode, path = sys.argv[1], sys.argv[2]
if mode in ("grandchild", "escaped-grandchild"):
    # Like the adapter behind npx: a child keeps stderr open and ignores stdin and SIGTERM.
    child = subprocess.Popen(
        [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        start_new_session=mode == "escaped-grandchild",
    )
    with open(path, "w") as stream:
        stream.write(str(child.pid))
sessions = set()
for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message or "method" not in message:
        continue
    params = message.get("params") or {}
    result = {}
    if message["method"] == "initialize":
        result = {"protocolVersion": 1, "agentCapabilities": {"loadSession": True}}
    elif message["method"] == "session/new":
        sessions.add("session-1")
        result = {"sessionId": "session-1"}
    elif message["method"] == "session/load":
        sessions.add(params["sessionId"])
    elif message["method"] == "session/prompt":
        if params["sessionId"] not in sessions:
            # Like real adapters, a process knows only the sessions it created or loaded.
            error = {"code": -32002, "message": "Session not found"}
            print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "error": error}), flush=True)
            continue
        if mode == "crash-once" and not os.path.exists(path):
            open(path, "w").close()
            print("agent crashed: out of memory", file=sys.stderr, flush=True)
            sys.exit(3)
        result = {"stopReason": "end_turn"}
    print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}), flush=True)
"""


def _agent_backend(tmp_path: Path, mode: str) -> ACPSubagentBackend:
    """Create a developer backend whose agent is a real NDJSON ACP process in the given mode."""
    script = tmp_path / "agent.py"
    script.write_text(_AGENT_SCRIPT, encoding="utf-8")
    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(type="acp", command=sys.executable, args=[str(script), mode, str(tmp_path / "state")]),
        description="Developer agent",
    )
    backend.set_workspace_root(tmp_path)
    return backend


_DISPATCH_INPUTS: dict[str, Any] = {
    "messages": [], "experiment_id": "experiment-1", "run_dir": Path("runs/a"), "src_dir": Path("src/a"),
}


def _developer_service(tmp_path: Path, backend: ACPSubagentBackend) -> SubagentService:
    """Run the developer backend under a subagent service with its own job registry."""
    return SubagentService(
        backends={"developer": backend},
        registry=Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda job: job.run_id),
        workspace_root=tmp_path,
    )


async def _run_to_end(service: SubagentService) -> SubagentJob:
    """Dispatch the experiment's next developer run and return it once it has ended."""
    run_id = service.dispatch("developer", **_DISPATCH_INPUTS).run_id
    async with asyncio.timeout(10):
        while (job := service.get_job(run_id)).finished_at is None:
            await asyncio.sleep(0.01)
    return job


def _process_running(pid: int) -> bool:
    """Return whether a process exists and has not exited, counting zombies as exited."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", maxsplit=1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


@pytest.mark.skipif(sys.platform != "linux", reason="Process checks read Linux /proc.")
def test_closing_stops_the_agents_whole_process_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A child the agent started cannot keep shutdown waiting on stderr or outlive Arena."""
    monkeypatch.setattr(acp_process_module, "_SHUTDOWN_TIMEOUT_SECONDS", 0.3)
    backend = _agent_backend(tmp_path, "grandchild")

    async def scenario() -> int:
        await backend.new()
        grandchild = int((tmp_path / "state").read_text())
        try:
            await asyncio.wait_for(backend.close(), 5)
        finally:
            if _process_running(grandchild):
                os.kill(grandchild, signal.SIGKILL)
        return grandchild

    assert not _process_running(asyncio.run(scenario()))


@pytest.mark.skipif(sys.platform != "linux", reason="Process checks read Linux /proc.")
def test_closing_stops_reading_stderr_that_another_process_keeps_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A process that left the agent's group and holds stderr does not keep shutdown waiting."""
    monkeypatch.setattr(acp_backend_module, "_STDERR_DRAIN_TIMEOUT_SECONDS", 0.2)
    backend = _agent_backend(tmp_path, "escaped-grandchild")

    async def scenario() -> None:
        session = await backend.new()
        escaped = int((tmp_path / "state").read_text())
        process = backend._adapters[session].process
        assert process is not None and process.stderr is not None
        try:
            await asyncio.wait_for(backend.close(), 5)
            assert _process_running(escaped)
        finally:
            os.kill(escaped, signal.SIGKILL)
            # Let the pipe the escaped process held close while the event loop still runs.
            async with asyncio.timeout(5):
                while not process.stderr.at_eof():
                    await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)

    asyncio.run(scenario())


def test_an_agent_that_exits_during_a_turn_is_started_again(tmp_path: Path) -> None:
    """The failed turn reports the agent's stderr, and the next session runs in a new agent process."""
    backend = _agent_backend(tmp_path, "crash-once")

    async def scenario() -> None:
        try:
            session = await backend.new()
            with pytest.raises(RuntimeError) as caught:
                await backend.prompt(session, "Implement the plan.")
            assert "ACP prompt failed for subagent developer: Connection closed" in str(caught.value)
            assert "ACP subprocess stderr:\nagent crashed: out of memory" in str(caught.value)
            assert backend._adapters == {}, "the lost process is dropped"

            session = await backend.new()
            assert (await backend.prompt(session, "Implement the plan.")).state == "completed"
        finally:
            await backend.close()

    asyncio.run(scenario())


def test_each_session_runs_in_its_own_agent_process(tmp_path: Path) -> None:
    """A new session starts a new process; one whose agent repeats an open session's ID is refused and stopped."""
    backend = _agent_backend(tmp_path, "healthy")

    async def scenario() -> None:
        try:
            first = await backend.new()
            process = backend._adapters[first].process
            assert process is not None
            # This agent names every session session-1, so a second process's session collides with the first.
            with pytest.raises(SubagentSetupError, match="reused an active session ID"):
                await backend.new()
            assert backend._adapters == {first: backend._adapters[first]}
            assert backend._adapters[first].process is process
            assert (await backend.prompt(first, "Implement the plan.")).state == "completed"
        finally:
            await backend.close()
        assert backend._adapters == {} and process.returncode is not None

    asyncio.run(scenario())


def test_the_run_after_an_agent_crash_resumes_its_thread_in_a_new_process(tmp_path: Path) -> None:
    """A crash fails only the running job; the experiment's next run reloads its thread and completes."""

    async def scenario() -> None:
        service = _developer_service(tmp_path, _agent_backend(tmp_path, "crash-once"))
        try:
            failed = await _run_to_end(service)
            assert failed.status is SubagentJobStatus.FAIL
            assert "agent crashed: out of memory" in (failed.response or "")

            finished = await _run_to_end(service)
            assert finished.status is SubagentJobStatus.DONE
            assert finished.thread_id == failed.thread_id == "session-1"
        finally:
            await service.stop_all()

    asyncio.run(scenario())


def test_each_run_of_a_thread_starts_and_stops_its_own_agent_process(tmp_path: Path) -> None:
    """A resumable run's process stops after its turn; the next run reloads the thread in a new process."""
    backend = _agent_backend(tmp_path, "healthy")

    async def scenario() -> None:
        service = _developer_service(tmp_path, backend)
        try:
            first = await _run_to_end(service)
            assert first.status is SubagentJobStatus.DONE and backend._adapters == {}
            second = await _run_to_end(service)
            assert second.status is SubagentJobStatus.DONE, second.response
            assert second.thread_id == first.thread_id == "session-1"
            assert backend._adapters == {}
        finally:
            await service.stop_all()

    asyncio.run(scenario())
