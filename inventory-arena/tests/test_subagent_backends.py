# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for configured subagent backend construction."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from acp.exceptions import RequestError
from acp.schema import (
    AgentMessageChunk,
    PermissionOption,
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
)
from inventory_arena.services.subagents import (
    ACPSubagentBackend,
    SubagentActivityKind,
    SubagentActivityUpdate,
    SubagentJob,
    SubagentJobStatus,
    SubagentNotConnectedError,
    SubagentReconciliationAction,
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
    assert "continued explicitly" in outcome.reason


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

        async def new_session(self, *, cwd: str) -> object:
            """Return a synthetic ACP session."""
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

        async def new_session(self, *, cwd: str) -> object:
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
