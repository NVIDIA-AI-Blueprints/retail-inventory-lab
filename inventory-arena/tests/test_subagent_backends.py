# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for configured subagent backend construction."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from acp.exceptions import RequestError
from acp.schema import (
    AgentMessageChunk,
    HttpHeader,
    HttpMcpServer,
    InitializeResponse,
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
from inventory_arena import config as arena_config
from inventory_arena.config import (
    ACPSubagentConfig,
    ClaudeCodeSubagentConfig,
    CodexSubagentConfig,
)
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import (
    ACPSubagentBackend,
    SubagentActivityKind,
    SubagentActivityUpdate,
    SubagentJob,
    SubagentJobStatus,
    SubagentMcpServer,
    SubagentNotConnectedError,
    SubagentReconciliationAction,
    SubagentService,
    SubagentSessionContext,
    SubagentSteeringCapability,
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


# Initialization fields observed from codex-acp 2.9.0.
_CODEX_INITIALIZE = {
    "protocolVersion": 1,
    "agentCapabilities": {
        "loadSession": True,
        "mcpCapabilities": {"http": True, "sse": False, "acp": True},
        "sessionCapabilities": {"close": {}, "delete": {}, "list": {}, "resume": {}},
    },
    "agentInfo": {"name": "@agentclientprotocol/codex-acp", "title": "Codex", "version": "2.9.0"},
    "_meta": {"steering": {"supported": True}},
}
_JUDGE_URL = "http://127.0.0.1:57341/mcp-judge/"
_STEERING_PARAMS_META = {"steering": {"idleBehavior": "promptRequired"}}
# Permission options observed from codex-acp 2.9.0.
_MCP_APPROVAL_OPTIONS = [
    PermissionOption(option_id="allow_once", name="Allow", kind="allow_once"),
    PermissionOption(option_id="allow_session", name="Allow for this session", kind="allow_always"),
    PermissionOption(option_id="allow_always", name="Always allow", kind="allow_always"),
    PermissionOption(option_id="cancel", name="Cancel", kind="reject_once"),
]
_EDIT_APPROVAL_OPTIONS = [
    PermissionOption(option_id="allow_once", name="Yes, proceed", kind="allow_once"),
    PermissionOption(
        option_id="allow_for_session", name="Yes, and don't ask again for these files", kind="allow_always",
    ),
    PermissionOption(option_id="cancel", name="No, and tell Codex what to do differently", kind="reject_once"),
]
_COMMAND_APPROVAL_OPTIONS = [
    PermissionOption(option_id="allow_once", name="Yes, proceed", kind="allow_once"),
    PermissionOption(option_id="decline", name="No, continue without running it", kind="reject_once"),
    PermissionOption(option_id="cancel", name="No, and tell Codex what to do differently", kind="reject_once"),
]


class _RawConnection:
    """Stand-in for the SDK's JSON-RPC connection beneath a client connection."""

    def __init__(self, owner: _AgentConnection) -> None:
        self.owner = owner
        self._closed = False
        self._disconnected = False

    async def send_request(self, method: str, params: object) -> object:
        """Record a raw request, such as a session title."""
        self.owner.raw_requests.append((method, params))
        if self.owner.raw_error is not None:
            raise self.owner.raw_error
        return {"title": "set"}


class _AgentConnection:
    """Scripted ACP client connection that records every request Arena sends."""

    def __init__(self, initialize: dict[str, object] | None = None, *, prefix: str = "session") -> None:
        self.initialize_response = InitializeResponse.model_validate(initialize or _CODEX_INITIALIZE)
        self.prefix = prefix
        self._conn = _RawConnection(self)
        self.raw_requests: list[tuple[str, object]] = []
        self.raw_error: BaseException | None = None
        self.sessions: list[dict[str, object]] = []
        self.modes: list[tuple[str, str]] = []
        self.mode_error: BaseException | None = None
        self.deleted: list[str] = []
        self.closed_sessions: list[str] = []
        self.cancelled: list[str] = []
        self.ext_requests: list[tuple[str, dict[str, Any]]] = []
        self.steering_answer: object = {"outcome": "injected"}
        self.steering_gate: asyncio.Event | None = None
        self.prompts: list[tuple[str, str]] = []
        self.turns: list[Callable[[str], Awaitable[str]]] = []

    async def initialize(self, **kwargs: object) -> InitializeResponse:
        """Return the scripted initialization response."""
        return self.initialize_response

    async def new_session(self, *, cwd: str, mcp_servers: list[object] | None = None) -> object:
        """Record a new session and its MCP servers."""
        self.sessions.append({"cwd": cwd, "mcp_servers": mcp_servers})
        return SimpleNamespace(session_id=f"{self.prefix}-{len(self.sessions)}")

    async def load_session(self, *, cwd: str, session_id: str) -> object:
        """Accept a loaded session."""
        return object()

    async def set_session_mode(self, *, session_id: str, mode_id: str) -> object:
        """Record a mode request, failing when scripted to."""
        self.modes.append((session_id, mode_id))
        if self.mode_error is not None:
            raise self.mode_error
        return object()

    async def set_config_option(self, **kwargs: object) -> object:
        """Accept a configuration option."""
        return object()

    async def delete_session(self, *, session_id: str) -> object:
        """Record a deleted session."""
        self.deleted.append(session_id)
        return object()

    async def close_session(self, *, session_id: str) -> object:
        """Record a closed session."""
        self.closed_sessions.append(session_id)
        return object()

    async def cancel(self, *, session_id: str) -> None:
        """Record a cancelled turn."""
        self.cancelled.append(session_id)

    async def ext_method(self, method: str, params: dict[str, Any]) -> object:
        """Answer an extension request from the script."""
        self.ext_requests.append((method, params))
        if self.steering_gate is not None:
            await self.steering_gate.wait()
        if isinstance(self.steering_answer, BaseException):
            raise self.steering_answer
        return self.steering_answer

    async def prompt(self, *, session_id: str, prompt: list[TextContentBlock]) -> object:
        """Run the next scripted turn and return its stop reason."""
        self.prompts.append((session_id, prompt[0].text))
        turn = self.turns.pop(0) if self.turns else None
        stop_reason = "end_turn" if turn is None else await turn(session_id)
        return SimpleNamespace(stop_reason=stop_reason)


class _AgentProcess:
    """Agent process whose exit the tests control."""

    def __init__(self) -> None:
        self.stderr = None
        self.returncode: int | None = None


def _serve_connections(monkeypatch: pytest.MonkeyPatch, *connections: _AgentConnection) -> list[dict[str, Any]]:
    """Serve each launched agent process from the next scripted connection and record its launch."""
    launches: list[dict[str, Any]] = []
    remaining = list(connections)

    class ProcessContext:
        def __init__(self, connection: _AgentConnection) -> None:
            self.connection = connection
            self.process = _AgentProcess()

        async def __aenter__(self) -> tuple[_AgentConnection, _AgentProcess]:
            return self.connection, self.process

        async def __aexit__(self, *args: object) -> None:
            self.process.returncode = 0

    def spawn(client: object, command: str, *args: str, **kwargs: object) -> ProcessContext:
        context = ProcessContext(remaining.pop(0))
        launches.append({"command": command, "args": args, **kwargs, "process": context.process})
        return context

    monkeypatch.setattr(acp_backend_module, "spawn_isolated_agent_process", spawn)
    return launches


def _judge_backend(**config: Any) -> ACPSubagentBackend:
    """Build an ACP backend configured like Arena's default judge."""
    settings: dict[str, Any] = {
        "type": "acp", "command": "codex-acp", "session_mode": "read-only", "permission_policy": "deny",
        "resumable": False,
    }
    return ACPSubagentBackend(
        name="judge", config=ACPSubagentConfig(**(settings | config)), description="Judge agent",
    )


def _judge_context(cwd: Path | None = None, title: str | None = "Arena judge run-1") -> SubagentSessionContext:
    """Return a session context carrying the judge MCP server and its credential."""
    server = SubagentMcpServer(
        name="arena_judge", url=_JUDGE_URL, headers=(("X-Arena-Judge-Token", "secret-token"),),
    )
    return SubagentSessionContext(cwd=cwd, mcp_servers=(server,), title=title)


def test_acp_backend_tracks_steering_support_per_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each initialization starts a connection generation; support never carries over."""
    first = _AgentConnection(prefix="first")
    second = _AgentConnection({"protocolVersion": 1, "_meta": "not an object"}, prefix="second")
    third = _AgentConnection(prefix="third")
    launches = _serve_connections(monkeypatch, first, second, third)
    backend = _judge_backend()

    async def scenario() -> None:
        old = await backend.new()
        assert backend.steering_capability(old) == SubagentSteeringCapability(supported=True, connection_generation=1)
        await backend.close()
        assert backend.steering_capability(old) == SubagentSteeringCapability(
            supported=False, reason="The agent process is not connected.",
        )
        current = await backend.new()
        # A malformed `_meta` means no steering support for this connection.
        assert backend.steering_capability(current) == SubagentSteeringCapability(
            supported=False, connection_generation=2, reason="The agent connection does not advertise steering.",
        )
        assert backend.steering_capability(old) == SubagentSteeringCapability(
            supported=False,
            connection_generation=2,
            reason="The session is not open on the current agent connection.",
        )
        # An exited agent is replaced by a new connection on the next request.
        launches[-1]["process"].returncode = 1
        replacement = await backend.new()
        assert replacement == "third-1"
        assert backend.steering_capability(replacement).connection_generation == 3
        assert backend.steering_capability(current).supported is False

    asyncio.run(scenario())

    assert [launch["env"]["INITIAL_AGENT_MODE"] for launch in launches] == ["read-only"] * 3


def test_acp_backend_new_session_context_adds_http_mcp_server_and_title(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A session context sets the session directory, adds the judge MCP server, and names the session."""
    connection = _AgentConnection()
    launches = _serve_connections(monkeypatch, connection)
    backend = _judge_backend()
    context = _judge_context(tmp_path)

    session_id = asyncio.run(backend.new(context))

    assert "secret-token" not in repr(context)
    (session,) = connection.sessions
    assert session["cwd"] == str(tmp_path)
    assert session["mcp_servers"] == [
        HttpMcpServer(
            type="http",
            name="arena_judge",
            url=_JUDGE_URL,
            headers=[HttpHeader(name="X-Arena-Judge-Token", value="secret-token")],
        )
    ]
    assert connection.modes == [(session_id, "read-only")]
    assert connection.raw_requests == [("session/set_title", {"sessionId": session_id, "title": "Arena judge run-1"})]
    # The process still starts from the workspace; only the session gets the temporary directory.
    assert launches[0]["cwd"] == backend._workspace_root
    assert backend._client._injected_mcp_servers[session_id] == frozenset({"arena_judge"})


def test_acp_backend_developer_sessions_keep_the_workspace_without_mcp_servers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sessions without a context are unchanged: workspace directory, no servers, no title."""
    connection = _AgentConnection()
    _serve_connections(monkeypatch, connection)
    backend = ACPSubagentBackend(
        name="developer", config=ACPSubagentConfig(type="acp", command="codex-acp"), description="Developer",
    )

    asyncio.run(backend.new())

    assert connection.sessions == [{"cwd": str(backend._workspace_root), "mcp_servers": None}]
    assert connection.raw_requests == []


def test_acp_backend_requires_http_mcp_support_for_injected_servers(monkeypatch: pytest.MonkeyPatch) -> None:
    """An agent that does not advertise HTTP MCP cannot host the judge session."""
    initialize = {**_CODEX_INITIALIZE, "agentCapabilities": {"mcpCapabilities": {"http": False}}}
    connection = _AgentConnection(initialize)
    _serve_connections(monkeypatch, connection)
    backend = _judge_backend()

    with pytest.raises(RuntimeError, match="does not advertise HTTP MCP servers"):
        asyncio.run(backend.new(_judge_context()))

    assert connection.sessions == []


def test_acp_backend_releases_a_session_whose_mode_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """A session that cannot enter its configured mode fails and is deleted."""
    connection = _AgentConnection()
    connection.mode_error = RequestError.invalid_params({"modeId": "read-only"})
    _serve_connections(monkeypatch, connection)
    backend = _judge_backend()

    with pytest.raises(RuntimeError, match="ACP session mode configuration failed"):
        asyncio.run(backend.new(_judge_context()))

    assert connection.deleted == ["session-1"]
    assert connection.raw_requests == []


def test_acp_backend_ignores_session_title_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Naming a session is best effort."""
    connection = _AgentConnection()
    connection.raw_error = RequestError.method_not_found("session/set_title")
    _serve_connections(monkeypatch, connection)

    assert asyncio.run(_judge_backend().new(_judge_context())) == "session-1"


def test_acp_backend_stop_and_release_never_start_an_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a connection, stopping and releasing only update local state."""

    def spawn(*args: object, **kwargs: object) -> object:
        raise AssertionError("stop and release must not start an agent process")

    monkeypatch.setattr(acp_backend_module, "spawn_isolated_agent_process", spawn)
    backend = _judge_backend()

    async def scenario() -> None:
        await backend.stop("session-1")
        assert await backend.job_status("session-1") is SubagentJobStatus.CANCELLED
        await backend.release("session-1")

    asyncio.run(scenario())

    assert backend._results == {}


@pytest.mark.parametrize(
    ("session_capabilities", "deleted", "closed"),
    [
        ({"close": {}, "delete": {}}, ["session-1"], []),
        ({"close": {}}, [], ["session-1"]),
        ({}, [], []),
    ],
)
def test_acp_backend_release_drops_the_session_as_advertised(
    monkeypatch: pytest.MonkeyPatch,
    session_capabilities: dict[str, object],
    deleted: list[str],
    closed: list[str],
) -> None:
    """Release deletes a session when supported, otherwise closes it, and forgets it locally."""
    initialize = {
        **_CODEX_INITIALIZE,
        "agentCapabilities": {"mcpCapabilities": {"http": True}, "sessionCapabilities": session_capabilities},
    }
    connection = _AgentConnection(initialize)
    _serve_connections(monkeypatch, connection)
    backend = _judge_backend()

    async def scenario() -> None:
        session_id = await backend.new(_judge_context())
        await backend.release(session_id)
        assert session_id not in backend._known_threads
        assert session_id not in backend._client._injected_mcp_servers
        assert backend.steering_capability(session_id).supported is False
        # A second release has nothing left to drop.
        await backend.release(session_id)

    asyncio.run(scenario())

    assert connection.deleted == deleted
    assert connection.closed_sessions == closed


async def _steerable_session(backend: ACPSubagentBackend) -> str:
    """Open a session and mark its turn as running."""
    session_id = await backend.new(_judge_context())
    backend._active_threads.add(session_id)
    return session_id


@pytest.mark.parametrize(
    ("answer", "outcome", "reason"),
    [
        ({"outcome": "injected"}, "injected", None),
        ({"outcome": "promptRequired", "reason": "noRunningTurn"}, "promptRequired", "(noRunningTurn)"),
        ({"outcome": "startedNewTurn"}, "startedNewTurn", "protocol mismatch"),
        ({"outcome": "failed", "reason": "turn/steer failed"}, "failed", "turn/steer failed"),
        ({}, "unconfirmed", "unrecognized steering response"),
        (None, "unconfirmed", "unrecognized steering response"),
        (RequestError.invalid_params({"idleBehavior": "later"}), "failed", "Invalid params (code -32602)"),
        (RequestError(-32002, "Session not found"), "failed", "Session not found (code -32002)"),
        (ConnectionError("Connection closed"), "unconfirmed", "closed after the message was sent"),
    ],
)
def test_acp_steering_sends_the_extension_and_maps_outcomes(
    monkeypatch: pytest.MonkeyPatch, answer: object, outcome: str, reason: str | None,
) -> None:
    """Steering uses the one documented request shape and reports each adapter answer."""
    connection = _AgentConnection()
    connection.steering_answer = answer
    _serve_connections(monkeypatch, connection)
    backend = _judge_backend()

    async def scenario() -> None:
        session_id = await _steerable_session(backend)
        result = await backend.steer(session_id, "Check the evaluation log too.")
        assert result.outcome == outcome
        assert result.connection_generation == 1
        if reason is None:
            assert result.reason is None
        else:
            assert reason in (result.reason or "")
        assert connection.ext_requests == [
            (
                "session/steering",
                {
                    "sessionId": session_id,
                    "prompt": [{"type": "text", "text": "Check the evaluation log too."}],
                    "_meta": _STEERING_PARAMS_META,
                },
            )
        ]
        # Steering never cancels the turn.
        assert connection.cancelled == []

    asyncio.run(scenario())


def test_acp_steering_method_not_found_disables_steering_for_the_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A definitive unsupported-method answer fails the message and the connection's support."""
    connection = _AgentConnection()
    connection.steering_answer = RequestError.method_not_found("_session/steering")
    _serve_connections(monkeypatch, connection)
    backend = _judge_backend()

    async def scenario() -> None:
        session_id = await _steerable_session(backend)
        result = await backend.steer(session_id, "Stop after the review.")
        assert result.outcome == "failed"
        assert "does not support steering" in (result.reason or "")
        assert backend.steering_capability(session_id) == SubagentSteeringCapability(
            supported=False, connection_generation=1, reason="The agent connection does not advertise steering.",
        )
        repeated = await backend.steer(session_id, "Stop after the review.")
        assert repeated.outcome == "failed"
        assert (repeated.reason or "").startswith("Not sent:")

    asyncio.run(scenario())

    assert len(connection.ext_requests) == 1


def test_acp_steering_timeout_is_unconfirmed_and_keeps_the_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """A slow answer is unconfirmed without cancelling the request; its late outcome stays available."""
    connection = _AgentConnection()
    connection.steering_gate = asyncio.Event()
    _serve_connections(monkeypatch, connection)
    backend = _judge_backend()
    backend.steering_timeout = 0.01

    async def scenario() -> None:
        assert connection.steering_gate is not None
        session_id = await _steerable_session(backend)
        result = await backend.steer(session_id, "Also check the costs.")
        assert result.outcome == "unconfirmed"
        assert "will not be resent" in (result.reason or "")
        assert result.late_result is not None
        assert not result.late_result.done()
        connection.steering_gate.set()
        late = await asyncio.wait_for(result.late_result, timeout=1)
        assert late.outcome == "injected"
        assert late.connection_generation == 1

    asyncio.run(scenario())

    assert len(connection.ext_requests) == 1


def test_acp_steering_is_not_sent_without_a_connection_or_running_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Arena checks its own connection and turn state before sending anything."""
    connection = _AgentConnection()
    _serve_connections(monkeypatch, connection)
    backend = _judge_backend()

    async def scenario() -> None:
        disconnected = await backend.steer("session-1", "Hello")
        assert (disconnected.outcome, disconnected.reason) == (
            "failed", "Not sent: The agent process is not connected.",
        )
        session_id = await backend.new(_judge_context())
        idle = await backend.steer(session_id, "Hello")
        assert (idle.outcome, idle.reason) == ("promptRequired", "Not sent: the session has no running turn.")
        connection._conn._disconnected = True
        backend._active_threads.add(session_id)
        lost = await backend.steer(session_id, "Hello")
        assert (lost.outcome, lost.reason) == ("failed", "Not sent: The agent process is not connected.")

    asyncio.run(scenario())

    assert connection.ext_requests == []


def test_acp_steering_reaches_a_running_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    """A steering request is sent while the session's prompt is still pending."""
    connection = _AgentConnection()
    release_turn = asyncio.Event()
    turn_started = asyncio.Event()

    async def long_turn(session_id: str) -> str:
        turn_started.set()
        await release_turn.wait()
        return "end_turn"

    connection.turns.append(long_turn)
    _serve_connections(monkeypatch, connection)
    backend = _judge_backend()

    async def scenario() -> None:
        session_id = await backend.new(_judge_context())
        turn = asyncio.create_task(backend.prompt(session_id, "Review the experiment."))
        await asyncio.wait_for(turn_started.wait(), timeout=1)
        result = await backend.steer(session_id, "Read the plan first.")
        assert result.outcome == "injected"
        assert not turn.done()
        release_turn.set()
        assert (await turn).state == "completed"

    asyncio.run(scenario())

    assert [method for method, _ in connection.ext_requests] == ["session/steering"]


def _record_permissions(backend: ACPSubagentBackend) -> list[SubagentActivityUpdate]:
    """Collect permission activity from a backend."""
    updates: list[SubagentActivityUpdate] = []
    backend.set_activity_sink(
        lambda _thread_id, update: updates.append(update) if update.kind is SubagentActivityKind.PERMISSION else None
    )
    return updates


@pytest.mark.parametrize("policy", ["deny", "ask", "allow_once"])
def test_acp_client_allows_injected_mcp_tool_calls_once(policy: str) -> None:
    """Approvals for tools of Arena's injected server are granted once under every policy."""
    backend = _judge_backend(permission_policy=policy)
    client = backend._client
    client.set_injected_mcp_servers("session-1", ["arena_judge"])
    permissions = _record_permissions(backend)

    async def scenario() -> None:
        # Codex reports the MCP call first, then asks by tool call ID alone.
        await client.session_update(
            "session-1",
            ToolCallStart(
                session_update="tool_call",
                tool_call_id="exec-1",
                title="mcp.arena_judge.finish_experiment",
                kind="execute",
                status="in_progress",
                raw_input={"server": "arena_judge", "tool": "finish_experiment", "arguments": {}},
            ),
        )
        correlated = await client.request_permission(
            "session-1",
            ToolCallUpdate(tool_call_id="exec-1", kind="execute", status="pending"),
            _MCP_APPROVAL_OPTIONS,
            is_mcp_tool_approval=True,
        )
        assert correlated.outcome.option_id == "allow_once"  # type: ignore[union-attr]
        # An approval Codex cannot correlate names the server itself.
        uncorrelated = await client.request_permission(
            "session-1",
            ToolCallUpdate(
                tool_call_id="elicitation:session-1:arena_judge:1",
                kind="execute",
                status="pending",
                title="MCP tool call approval",
                raw_input={"serverName": "arena_judge", "description": "Allow the tool?"},
            ),
            _MCP_APPROVAL_OPTIONS,
            is_mcp_tool_approval=True,
        )
        assert uncorrelated.outcome.option_id == "allow_once"  # type: ignore[union-attr]

    asyncio.run(scenario())

    assert [(update.message, update.tool_status) for update in permissions] == [
        ("mcp.arena_judge.finish_experiment", "allowed_once"),
        ("MCP tool call approval", "allowed_once"),
    ]
    assert not client.declined_during_turn("session-1")


def test_acp_deny_policy_cancels_other_mcp_tool_calls_only() -> None:
    """Other MCP servers, or Arena's server name in another session, get the one-time reject."""
    backend = _judge_backend()
    client = backend._client
    client.set_injected_mcp_servers("session-1", ["arena_judge"])

    async def scenario() -> None:
        for session_id, call_id, server in (
            ("session-1", "exec-1", "codex_apps"),
            ("session-2", "exec-2", "arena_judge"),
        ):
            await client.session_update(
                session_id,
                ToolCallStart(
                    session_update="tool_call",
                    tool_call_id=call_id,
                    title=f"mcp.{server}.search",
                    kind="execute",
                    status="in_progress",
                ),
            )
            response = await client.request_permission(
                session_id,
                ToolCallUpdate(tool_call_id=call_id, kind="execute", status="pending"),
                _MCP_APPROVAL_OPTIONS,
                is_mcp_tool_approval=True,
            )
            assert response.outcome.outcome == "selected"
            assert response.outcome.option_id == "cancel"  # type: ignore[union-attr]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("options", "selected"),
    [(_COMMAND_APPROVAL_OPTIONS, "decline"), (_EDIT_APPROVAL_OPTIONS, "cancel")],
)
def test_acp_deny_policy_declines_commands_and_edits(options: list[PermissionOption], selected: str) -> None:
    """Non-MCP requests get the decline option when offered, else the one-time reject, never an allow."""
    backend = _judge_backend()
    client = backend._client
    client.set_injected_mcp_servers("session-1", ["arena_judge"])
    permissions = _record_permissions(backend)

    response = asyncio.run(
        client.request_permission(
            "session-1",
            ToolCallUpdate(tool_call_id="exec-1", kind="execute", status="pending", title="touch probe.txt"),
            options,
        )
    )

    assert response.outcome.option_id == selected  # type: ignore[union-attr]
    assert [(update.message, update.tool_status) for update in permissions] == [("touch probe.txt", "denied")]
    assert client.declined_during_turn("session-1")
    client.begin_turn("session-1")
    assert not client.declined_during_turn("session-1")


def _declining_turn(backend: ACPSubagentBackend, *, reply: str | None = None) -> Callable[[str], Awaitable[str]]:
    """Return a turn that asks to edit a file and, like codex-acp, ends cancelled when declined."""

    async def turn(session_id: str) -> str:
        await backend._client.request_permission(
            session_id,
            ToolCallUpdate(tool_call_id="edit-1", kind="edit", status="pending", title="Edit files"),
            _EDIT_APPROVAL_OPTIONS,
        )
        return "cancelled"

    async def replying_turn(session_id: str) -> str:
        assert reply is not None
        await backend._client.session_update(
            session_id,
            AgentMessageChunk(session_update="agent_message_chunk", content=TextContentBlock(text=reply)),
        )
        return "end_turn"

    return turn if reply is None else replying_turn


def test_acp_backend_reprompts_after_its_own_decline_ends_the_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """A turn cancelled by Arena's decline continues on the same session with a corrective prompt."""
    connection = _AgentConnection()
    _serve_connections(monkeypatch, connection)
    backend = _judge_backend()
    connection.turns = [_declining_turn(backend), _declining_turn(backend, reply="Review finished.")]

    async def scenario() -> None:
        session_id = await backend.new(_judge_context())
        result = await backend.prompt(session_id, "Review the experiment.")
        assert (result.state, result.output) == ("completed", "Review finished.")

    asyncio.run(scenario())

    assert [text for _, text in connection.prompts] == [
        "Review the experiment.",
        acp_backend_module._DECLINE_CORRECTION_PROMPT,
    ]
    assert connection.cancelled == []


def test_acp_backend_fails_a_turn_that_keeps_ending_after_declines(monkeypatch: pytest.MonkeyPatch) -> None:
    """After two corrective prompts, a turn still ended by a decline fails with a clear reason."""
    connection = _AgentConnection()
    _serve_connections(monkeypatch, connection)
    backend = _judge_backend()
    connection.turns = [_declining_turn(backend) for _ in range(3)]

    async def scenario() -> None:
        session_id = await backend.new(_judge_context())
        result = await backend.prompt(session_id, "Review the experiment.")
        assert result.state == "failed"
        assert "Arena declined an action that needs approval" in result.output
        assert await backend.job_status(session_id) is not SubagentJobStatus.RUNNING

    asyncio.run(scenario())

    assert len(connection.prompts) == 3


def test_acp_backend_keeps_stopped_and_plain_cancelled_turns_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only Arena's own decline triggers a corrective prompt; stops and other cancellations do not."""
    connection = _AgentConnection()
    _serve_connections(monkeypatch, connection)
    backend = _judge_backend()

    async def stopped_after_decline(session_id: str) -> str:
        await _declining_turn(backend)(session_id)
        await backend.stop(session_id)
        return "cancelled"

    async def cancelled(session_id: str) -> str:
        return "cancelled"

    connection.turns = [stopped_after_decline, cancelled]

    async def scenario() -> None:
        session_id = await backend.new(_judge_context())
        assert (await backend.prompt(session_id, "First review.")).state == "cancelled"
        assert (await backend.prompt(session_id, "Second review.")).state == "cancelled"

    asyncio.run(scenario())

    assert [text for _, text in connection.prompts] == ["First review.", "Second review."]


def test_judge_review_runs_through_the_acp_backend_and_releases_its_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A judge run gets its own directory and credential, acts once, recovers from a decline, and is deleted."""
    agent_root = tmp_path / "agent-root"
    monkeypatch.setattr(arena_config, "AGENT_ROOT", agent_root)
    session_root = agent_root / "judge-sessions"
    connection = _AgentConnection()
    launches = _serve_connections(monkeypatch, connection)
    backend = _judge_backend()
    service = SubagentService(
        backends={"judge": backend},
        registry=Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda job: job.run_id),
        workspace_root=tmp_path,
        judge_mcp_url=_JUDGE_URL,
    )

    async def acting_turn(session_id: str) -> str:
        """Call the injected lifecycle tool, as the judge does, and report the decision."""
        await backend._client.session_update(
            session_id,
            ToolCallStart(
                session_update="tool_call",
                tool_call_id="exec-1",
                title="mcp.arena_judge.finish_experiment",
                kind="execute",
                status="in_progress",
                raw_input={"server": "arena_judge", "tool": "finish_experiment", "arguments": {}},
            ),
        )
        approval = await backend._client.request_permission(
            session_id,
            ToolCallUpdate(tool_call_id="exec-1", kind="execute", status="pending"),
            _MCP_APPROVAL_OPTIONS,
            is_mcp_tool_approval=True,
        )
        assert approval.outcome.option_id == "allow_once"  # type: ignore[union-attr]
        await backend._client.session_update(
            session_id,
            AgentMessageChunk(
                session_update="agent_message_chunk", content=TextContentBlock(text="Finished the experiment."),
            ),
        )
        return "end_turn"

    connection.turns = [_declining_turn(backend), acting_turn]

    async def scenario() -> None:
        job = await service.dispatch(
            "judge",
            "Review the evaluated policy.",
            experiment_id="experiment-1",
            run_dir=Path("runs/a"),
            src_dir=Path("src/a"),
        )
        (session,) = connection.sessions
        session_dir = Path(str(session["cwd"]))
        mcp_servers = session["mcp_servers"]
        assert isinstance(mcp_servers, list)
        (server,) = mcp_servers
        assert isinstance(server, HttpMcpServer)
        token = server.headers[0].value
        assert session_dir.parent == Path(os.path.realpath(session_root))
        assert service.resolve_judge_token(token) == job.run_id
        for _ in range(200):
            if service.get_job(job.run_id).status is SubagentJobStatus.DONE and not session_dir.exists():
                break
            await asyncio.sleep(0.01)

        finished = service.get_job(job.run_id)
        assert (finished.status, finished.response) == (SubagentJobStatus.DONE, "Finished the experiment.")
        assert connection.deleted == [job.thread_id]
        assert service.resolve_judge_token(token) is None
        assert not session_dir.exists()
        assert token not in (tmp_path / "jobs" / f"{job.run_id}.json").read_text(encoding="utf-8")
        await service.stop_all()

    asyncio.run(scenario())

    assert "Review the evaluated policy." in connection.prompts[0][1]
    assert connection.prompts[1][1] == acp_backend_module._DECLINE_CORRECTION_PROMPT
    assert launches[0]["env"]["INITIAL_AGENT_MODE"] == "read-only"
    assert [method for method, _ in connection.raw_requests] == ["session/set_title"]


def test_acp_backend_turn_continues_after_another_mcp_server_is_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cancelling a tool of another MCP server fails only that call; the turn completes without re-prompting."""
    connection = _AgentConnection()
    _serve_connections(monkeypatch, connection)
    backend = _judge_backend()

    async def turn(session_id: str) -> str:
        await backend._client.session_update(
            session_id,
            ToolCallStart(
                session_update="tool_call",
                tool_call_id="exec-1",
                title="mcp.codex_apps.search",
                kind="execute",
                status="in_progress",
                raw_input={"server": "codex_apps", "tool": "search", "arguments": {}},
            ),
        )
        response = await backend._client.request_permission(
            session_id,
            ToolCallUpdate(tool_call_id="exec-1", kind="execute", status="pending"),
            _MCP_APPROVAL_OPTIONS,
            is_mcp_tool_approval=True,
        )
        assert response.outcome.option_id == "cancel"  # type: ignore[union-attr]
        await backend._client.session_update(
            session_id,
            AgentMessageChunk(session_update="agent_message_chunk", content=TextContentBlock(text="Done without it.")),
        )
        return "end_turn"

    connection.turns = [turn]

    async def scenario() -> None:
        session_id = await backend.new(_judge_context())
        result = await backend.prompt(session_id, "Review the experiment.")
        assert (result.state, result.output) == ("completed", "Done without it.")

    asyncio.run(scenario())

    assert len(connection.prompts) == 1
