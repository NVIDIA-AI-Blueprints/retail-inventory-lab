# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for configured subagent backend construction."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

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
)
from inventory_arena.services.subagents import (
    ACPSubagentBackend,
    EvaluationProcessBackend,
    SubagentActivityKind,
    SubagentActivityUpdate,
    SubagentJob,
    SubagentJobStatus,
    SubagentMcpServer,
    SubagentNotConnectedError,
    SubagentReconciliationAction,
    SubagentSessionContext,
    build_subagent_backend,
    build_subagent_backends,
)


def test_build_subagent_backend_creates_acp_backend() -> None:
    """ACP configs build ACP backend objects."""
    config = ACPSubagentConfig(
        type="acp",
        command="npx",
        args=["@zed-industries/codex-acp"],
        env=["OPENAI_API_KEY"],
        model="gpt-5.4",
        model_config_id="codex_model",
        session_mode="auto",
    )

    backend = build_subagent_backend("developer", config, "Developer agent")

    assert isinstance(backend, ACPSubagentBackend)
    assert backend.name == "developer"
    assert backend.description == "Developer agent"
    assert backend.type == "acp"
    assert backend.resumable is True
    assert backend.command == "npx"
    assert backend.args == ("@zed-industries/codex-acp",)
    assert backend.env == ("OPENAI_API_KEY",)
    assert backend.model == "gpt-5.4"
    assert backend.model_config_id == "codex_model"
    assert backend.session_mode == "auto"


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
    """ACP subprocesses do not share Arena's terminal process group."""
    subprocess_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    class FakeProcess:
        """Minimal subprocess with immediately completed shutdown."""

        stdin = object()
        stdout = object()
        stderr = None

        async def wait(self) -> int:
            """Return a successful process exit."""
            return 0

        def terminate(self) -> None:
            """Reject unexpected termination escalation."""
            raise AssertionError("completed process should not be terminated")

        def kill(self) -> None:
            """Reject unexpected kill escalation."""
            raise AssertionError("completed process should not be killed")

    class FakeConnection:
        """Record ACP connection cleanup."""

        closed = False

        async def close(self) -> None:
            """Record connection closure."""
            self.closed = True

    process = FakeProcess()
    connection = FakeConnection()

    async def fake_create_subprocess_exec(*args: object, **kwargs: object) -> FakeProcess:
        subprocess_calls.append((args, kwargs))
        return process

    monkeypatch.setattr(acp_process_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(acp_process_module, "connect_to_agent", lambda *_args: connection)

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

    assert connection.closed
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


def test_acp_backend_reconciliation_interrupts_resumable_running_turn() -> None:
    """ACP reconciliation exposes continuation for a resumable thread."""
    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(type="acp", command="agent", resumable=True),
        description="Developer agent",
    )
    job = SubagentJob(
        subagent="developer",
        thread_id="thread-1",
        status=SubagentJobStatus.RUNNING,
        prompt="implement this",
    )

    outcome = asyncio.run(backend.reconcile(job))

    assert outcome.action is SubagentReconciliationAction.INTERRUPT
    assert "next run on its saved thread resumes it" in outcome.reason


def test_acp_backend_reconciliation_only_redispatches_unsubmitted_prompt() -> None:
    """ACP reconciliation redispatches only before submission begins."""
    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(type="acp", command="agent"),
        description="Developer agent",
    )
    job = SubagentJob(
        subagent="developer",
        thread_id="thread-1",
        submission_started=False,
        prompt="implement this",
    )

    outcome = asyncio.run(backend.reconcile(job))

    assert outcome.action is SubagentReconciliationAction.REDISPATCH


def test_build_subagent_backend_creates_codex_acp_backend() -> None:
    """Codex presets build the shared ACP backend."""
    backend = build_subagent_backend(
        "developer",
        CodexSubagentConfig(model="gpt-5.4"),
        "Developer agent",
    )

    assert isinstance(backend, ACPSubagentBackend)
    assert backend.type == "acp"
    assert backend.resumable is True
    assert backend.command == "npx"
    assert backend.args == ("-y", "@agentclientprotocol/codex-acp@latest")
    assert backend.model == "gpt-5.4"


def test_build_subagent_backend_creates_claude_code_acp_backend() -> None:
    """Claude Code presets build the shared ACP backend."""
    backend = build_subagent_backend(
        "developer",
        ClaudeCodeSubagentConfig(model="claude-opus-4-6"),
        "Developer agent",
    )

    assert isinstance(backend, ACPSubagentBackend)
    assert backend.type == "acp"
    assert backend.command == "npx"
    assert backend.args == ("-y", "@agentclientprotocol/claude-agent-acp@latest")
    assert backend.model == "claude-opus-4-6"


def test_build_subagent_backends_preserves_names() -> None:
    """Subagent backend collections are keyed by config name."""
    backends = build_subagent_backends(
        {
            "developer": ACPSubagentConfig(type="acp", command="npx"),
        },
        {
            "developer": "Developer agent",
        },
    )

    assert set(backends) == {"developer"}
    assert isinstance(backends["developer"], ACPSubagentBackend)
    assert backends["developer"].description == "Developer agent"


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
            return self.connection, SimpleNamespace(stderr=None)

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
    assert backend._process_context is None
    assert backend._conn is None


def test_acp_backend_closes_process_when_initialization_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """ACP backends clean up subprocesses that fail protocol initialization."""

    class FailingConnection:
        """ACP connection that fails initialization."""

        async def initialize(self, **kwargs: object) -> None:
            """Fail ACP initialization."""
            raise RuntimeError("initialization failed")

    class FakeProcessContext:
        """Record process cleanup after failed initialization."""

        exited = False

        class Stderr:
            """Return one adapter diagnostic before reaching EOF."""

            chunks = iter((b"npm error package not found\n", b""))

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

    with pytest.raises(SubagentNotConnectedError) as exc_info:
        asyncio.run(backend._ensure_connected())

    assert "ACP initialization failed for subagent developer: initialization failed" in str(exc_info.value)
    assert "ACP subprocess stderr:\nnpm error package not found" in str(exc_info.value)
    assert process_context.exited
    assert backend._process_context is None
    assert backend._conn is None


def test_acp_backend_request_error_includes_protocol_data_and_stderr() -> None:
    """ACP request failures expose adapter diagnostics to the caller."""
    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(type="acp", command="codex-acp"),
        description="Developer agent",
    )
    backend._stderr_chunks.append("codex adapter failed to start a turn\n")

    message = backend._request_error_message(
        "prompt",
        RequestError.internal_error({"cause": "model unavailable"}),
    )

    assert "ACP prompt failed: Internal error (code -32603)" in message
    assert "'cause': 'model unavailable'" in message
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

    asyncio.run(backend._configure_model(connection, "session-1"))  # type: ignore[arg-type]

    assert connection.requests == [{"config_id": "codex_model", "session_id": "session-1", "value": "gpt-5.4"}]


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

        async def load_session(self, *, cwd: str, session_id: str) -> object:
            """Load a synthetic session."""
            self.requests.append(("load", session_id))
            return object()

        async def set_session_mode(self, **kwargs: str) -> object:
            """Record one session mode request."""
            self.requests.append((kwargs["session_id"], kwargs["mode_id"]))
            return object()

    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(
            type="acp",
            command="codex-acp",
            session_mode="auto",
        ),
        description="Developer agent",
    )
    connection = FakeConnection()
    backend._conn = connection  # type: ignore[assignment]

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


@pytest.mark.parametrize(
    ("method", "arguments", "wire_method"),
    [
        ("connect_mcp", {"server_id": "server-1"}, "mcp/connect"),
        ("disconnect_mcp", {"connection_id": "connection-1"}, "mcp/disconnect"),
        ("mcp_message", {"connection_id": "connection-1", "method": "tools/list"}, "mcp/message"),
        ("notify_mcp", {"connection_id": "connection-1", "method": "notifications/initialized"}, "mcp/message"),
    ],
)
def test_acp_client_rejects_unsupported_mcp_proxy_calls(
    method: str, arguments: dict[str, str], wire_method: str
) -> None:
    """SDK-required MCP proxy callbacks cannot silently accept unsupported operations."""
    client = acp_client_module._ACPBackendClient("deny")
    with pytest.raises(RequestError) as caught:
        asyncio.run(getattr(client, method)(**arguments))
    assert caught.value.code == -32601
    assert caught.value.data == {"method": wire_method}


def test_build_subagent_backend_selects_the_process_backend_from_its_type() -> None:
    """The process configuration type, not the subagent name, selects the evaluation backend."""
    backend = build_subagent_backend(
        "stage-evaluator", EvaluationConfig(runner=["bash", "site.sh"]), "Evaluate candidates",
    )

    assert isinstance(backend, EvaluationProcessBackend)
    assert (backend.name, backend.description, backend.type) == ("stage-evaluator", "Evaluate candidates", "process")
    assert (backend.resumable, backend.isolated, backend.arena_mcp) == (False, False, None)


def test_isolated_acp_backend_is_never_resumable() -> None:
    """Isolated sessions are created per run even when the ACP config allows resuming."""
    config = ACPSubagentConfig(type="acp", command="agent", isolated=True, arena_mcp="judge")
    backend = ACPSubagentBackend(name="judge", config=config, description="Judge")

    assert config.resumable is True
    assert (backend.resumable, backend.isolated, backend.arena_mcp) == (False, True, "judge")


def _session_backend(
    *,
    session_mode: str | None = "read-only",
    permission_policy: Literal["ask", "allow_once", "deny"] = "deny",
    session_capabilities: SessionCapabilities | None = None,
    http_mcp: bool = True,
) -> ACPSubagentBackend:
    """Create a connected backend whose agent advertises the given capabilities."""
    backend = ACPSubagentBackend(
        name="judge",
        config=ACPSubagentConfig(
            type="acp",
            command="agent",
            session_mode=session_mode,
            permission_policy=permission_policy,
            isolated=True,
            arena_mcp="judge",
        ),
        description="Judge",
    )
    backend._init_response = InitializeResponse(
        protocol_version=1,
        agent_capabilities=AgentCapabilities(
            mcp_capabilities=McpCapabilities(http=http_mcp),
            session_capabilities=session_capabilities or SessionCapabilities(delete=SessionDeleteCapabilities()),
        ),
    )
    return backend


class _SessionConnection:
    """Record the session lifecycle requests a backend sends to its agent."""

    def __init__(self, *, fail_mode: bool = False) -> None:
        self.requests: list[tuple[str, dict[str, object]]] = []
        self.fail_mode = fail_mode
        self.prompts: list[str] = []
        self.stop_reasons: list[str] = []
        self.on_prompt: Callable[[str], Awaitable[None]] | None = None
        self._conn = SimpleNamespace(send_request=self._send_request)

    async def _send_request(self, method: str, params: dict[str, object]) -> dict[str, object]:
        self.requests.append((method, params))
        return {}

    async def new_session(self, *, cwd: str, mcp_servers: list[object]) -> object:
        self.requests.append(("session/new", {"cwd": cwd, "mcp_servers": mcp_servers}))
        return SimpleNamespace(session_id="session-1")

    async def set_session_mode(self, *, session_id: str, mode_id: str) -> object:
        self.requests.append(("session/set_mode", {"session_id": session_id, "mode_id": mode_id}))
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
    backend._conn = connection  # type: ignore[assignment]
    created: list[tuple[str, int]] = []
    context = SubagentSessionContext(
        cwd=tmp_path,
        mcp_servers=(
            SubagentMcpServer(
                name="arena_judge", url="http://127.0.0.1:9/mcp-judge/", headers=(("X-Arena-Token", "t"),),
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
        "name": "arena_judge",
        "url": "http://127.0.0.1:9/mcp-judge/",
        "headers": [{"name": "X-Arena-Token", "value": "t"}],
    }
    # The run learns its session before Arena configures it.
    assert created == [("session-1", 1)]
    assert connection.requests[1:] == [
        ("session/set_mode", {"session_id": "session-1", "mode_id": "read-only"}),
        ("session/set_title", {"sessionId": "session-1", "title": "Arena judge run-1"}),
    ]
    assert backend._client._injected_mcp_servers["session-1"] == frozenset({"arena_judge"})


def test_new_session_without_http_mcp_support_fails_before_creating_a_session(tmp_path: Path) -> None:
    """An agent that cannot reach HTTP MCP servers never starts a session without Arena's tools."""
    backend = _session_backend(http_mcp=False)
    connection = _SessionConnection()
    backend._conn = connection  # type: ignore[assignment]
    context = SubagentSessionContext(cwd=tmp_path, mcp_servers=(SubagentMcpServer(name="arena_judge", url="http://x"),))

    with pytest.raises(RuntimeError, match="does not advertise HTTP MCP servers"):
        asyncio.run(backend.new(context))

    assert connection.requests == []


def test_new_session_is_released_when_its_configuration_fails(tmp_path: Path) -> None:
    """A session that cannot be configured does not linger in the agent."""
    backend = _session_backend()
    connection = _SessionConnection(fail_mode=True)
    backend._conn = connection  # type: ignore[assignment]

    with pytest.raises(RuntimeError, match="session mode configuration failed"):
        asyncio.run(backend.new(SubagentSessionContext(cwd=tmp_path)))

    assert connection.requests[-1] == ("session/delete", {"session_id": "session-1"})
    assert "session-1" not in backend._known_threads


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
    backend._conn = connection  # type: ignore[assignment]

    async def scenario() -> None:
        session_id = await backend.new(SubagentSessionContext(cwd=tmp_path))
        connection.requests.clear()
        await backend.release(session_id)
        # Releasing again, or releasing an unknown session, sends nothing.
        await backend.release(session_id)
        await backend.release("unknown-session")

    asyncio.run(scenario())

    assert connection.requests == ([] if expected is None else [(expected, {"session_id": "session-1"})])
    assert "session-1" not in backend._known_threads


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


def test_isolated_backend_interrupts_every_restarted_run() -> None:
    """An isolated session cannot outlive Arena's process, even before submission."""
    backend = _session_backend()
    for job in (
        SubagentJob(subagent="judge", thread_id="session-1", status=SubagentJobStatus.RUNNING),
        SubagentJob(subagent="judge", submission_started=False),
    ):
        outcome = asyncio.run(backend.reconcile(job))

        assert outcome.action is SubagentReconciliationAction.INTERRUPT
        assert "isolated session cannot be resumed" in outcome.reason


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
    backend._client.set_injected_mcp_servers("session-1", ["arena_judge"])
    activity: list[SubagentActivityUpdate] = []
    backend.set_activity_sink(lambda _session_id, update: activity.append(update))
    _report_mcp_call(backend, "arena_judge")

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
    assert activity[-1].message == "mcp.arena_judge.move_experiment"
    assert activity[-1].tool_status == "allowed_once"
    assert not backend._client.declined_during_turn("session-1")


def test_injected_server_named_by_an_uncorrelated_approval_is_approved() -> None:
    """An approval that names its server directly needs no earlier tool call report."""
    backend = _session_backend()
    backend._client.set_injected_mcp_servers("session-1", ["arena_judge"])

    response = asyncio.run(
        backend._client.request_permission(
            "session-1",
            ToolCallUpdate(tool_call_id="exec-9", raw_input={"serverName": "arena_judge"}),
            _MCP_APPROVAL_OPTIONS,
            is_mcp_tool_approval=True,
        )
    )

    assert response.outcome.option_id == "allow_once"  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("injected", "server", "approval_flag"),
    [
        (["arena_judge"], "codex_apps", True),
        ([], "arena_judge", True),
        (["arena_judge"], "arena_judge", False),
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
    backend._conn = connection  # type: ignore[assignment]
    progress: list[str] = []
    backend.set_activity_sink(
        lambda _session_id, update: progress.append(update.message)
        if update.kind is SubagentActivityKind.PROGRESS else None
    )

    result = asyncio.run(backend.prompt("session-1", "Review the experiment."))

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
    backend._conn = connection  # type: ignore[assignment]

    result = asyncio.run(backend.prompt("session-1", "Review the experiment."))

    assert result.state == "cancelled"
    assert len(connection.prompts) == 1
    assert ("session/cancel", {"session_id": "session-1"}) in connection.requests
