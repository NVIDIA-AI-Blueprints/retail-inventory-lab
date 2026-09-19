"""Tests for configured subagent backend construction."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from acp import text_block
from acp.exceptions import RequestError
from acp.schema import (
    AgentMessageChunk,
    PermissionOption,
    ToolCallLocation,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
)

import inventory_agent.services.subagents.backends.acp as acp_backend_module
import inventory_agent.services.subagents.backends.acp_process as acp_process_module
from inventory_agent.config import (
    ACPSubagentConfig,
    AIQSubagentConfig,
    ClaudeCodeSubagentConfig,
    CodexSubagentConfig,
)
from inventory_agent.services.subagents import (
    ACPSubagentBackend,
    AIQSubagentBackend,
    SubagentActivityKind,
    SubagentActivityUpdate,
    SubagentJob,
    SubagentJobStatus,
    SubagentNotConnectedError,
    SubagentOperationNotSupported,
    SubagentReconciliationAction,
    build_subagent_backend,
    build_subagent_backends,
)


class _FakeAIQSubagentBackend(AIQSubagentBackend):
    """AIQ backend with canned HTTP responses."""

    def __init__(self, responses: list[dict[str, object]]) -> None:
        super().__init__(
            name="researcher",
            config=AIQSubagentConfig(type="aiq", url="http://localhost:8000"),
            description="Research agent",
        )
        self.responses = responses
        self.requests: list[tuple[str, str]] = []

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
        timeout: int = 120,
    ) -> dict[str, object]:
        """Return the next canned response."""
        self.requests.append((method, path))
        return self.responses.pop(0)


def test_build_subagent_backend_creates_aiq_backend() -> None:
    """AIQ configs build AIQ backend objects."""
    config = AIQSubagentConfig(type="aiq", url="http://localhost:8000")

    backend = build_subagent_backend("researcher", config, "Research agent")

    assert isinstance(backend, AIQSubagentBackend)
    assert backend.name == "researcher"
    assert backend.description == "Research agent"
    assert backend.type == "aiq"
    assert backend.resumable is False
    assert backend.url == "http://localhost:8000"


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
    assert backend._client.activity("session-1") == ("Run tests: permission allowed once",)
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

    response = asyncio.run(
        backend._client.request_permission(
            "session-1",
            ToolCallUpdate(tool_call_id="tool-1"),
            [PermissionOption(option_id="once", name="Allow once", kind="allow_once")],
        )
    )

    assert response.outcome.outcome == "cancelled"
    assert backend._client.activity("session-1") == ("Use tool: permission denied",)


def test_acp_backend_separates_distinct_assistant_messages() -> None:
    """Persisted output separates messages without splitting streamed chunks."""
    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(type="acp", command="agent"),
        description="Developer agent",
    )

    async def capture_output() -> None:
        for message_id, text in (
            ("message-1", "First"),
            ("message-1", " message"),
            ("message-2", "Second message"),
        ):
            await backend._client.session_update(
                "session-1",
                AgentMessageChunk(
                    session_update="agent_message_chunk",
                    message_id=message_id,
                    content=text_block(text),
                ),
            )

    asyncio.run(capture_output())

    assert backend._client.output_text("session-1") == "First message\n\nSecond message"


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
                    content=text_block(text),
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

    assert backend._client.activity("session-1") == ("Edit file: src/policy.py: in_progress",)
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
            "researcher": AIQSubagentConfig(type="aiq", url="http://localhost:8000"),
            "developer": ACPSubagentConfig(type="acp", command="npx"),
        },
        {
            "researcher": "Research agent",
            "developer": "Developer agent",
        },
    )

    assert set(backends) == {"developer", "researcher"}
    assert isinstance(backends["researcher"], AIQSubagentBackend)
    assert isinstance(backends["developer"], ACPSubagentBackend)
    assert backends["researcher"].description == "Research agent"
    assert backends["developer"].description == "Developer agent"


def test_aiq_backend_implements_async_thread_contract() -> None:
    """AIQ backends expose the shared async backend contract."""
    backend = _FakeAIQSubagentBackend(
        responses=[
            {"choices": [{"message": {"content": "answer"}}]},
        ]
    )

    thread_id = asyncio.run(backend.new())
    with pytest.raises(SubagentOperationNotSupported, match="resume is not supported"):
        asyncio.run(backend.resume("previous-thread"))
    result = asyncio.run(backend.prompt(thread_id, "research this"))
    status = backend.status()
    job_status = asyncio.run(backend.job_status(thread_id))

    assert thread_id.startswith("researcher-")
    assert backend.resumable is False
    assert result.thread_id == thread_id
    assert result.state == "completed"
    assert result.output == "answer"
    assert status.name == "researcher"
    assert status.type == "aiq"
    assert status.state == "idle"
    assert status.active_turn_reasoning == ()
    assert job_status is SubagentJobStatus.DONE
    asyncio.run(backend.stop(thread_id))


def test_aiq_backend_polls_deep_research_job() -> None:
    """AIQ deep research jobs poll status, state, and final report."""
    backend = _FakeAIQSubagentBackend(
        responses=[
            {"choices": [{"message": {"content": "Job ID: 12345678-1234-1234-1234-123456789abc"}}]},
            {"status": "completed"},
            {"events": [{"type": "tool_call", "name": "search", "status": "completed"}]},
            {"report": "final report"},
        ]
    )

    result = asyncio.run(backend.prompt("thread-1", "research this"))

    assert result.state == "completed"
    assert result.output == "final report"
    assert backend.requests == [
        ("POST", "/chat"),
        ("GET", "/v1/jobs/async/job/12345678-1234-1234-1234-123456789abc"),
        ("GET", "/v1/jobs/async/job/12345678-1234-1234-1234-123456789abc/state"),
        ("GET", "/v1/jobs/async/job/12345678-1234-1234-1234-123456789abc/report"),
    ]


def test_aiq_backend_reports_synchronous_chat_as_running() -> None:
    """An active chat remains running while AIQ has not returned a remote job ID."""
    backend = _FakeAIQSubagentBackend(responses=[])
    backend._active_jobs["thread-1"] = None

    status = asyncio.run(backend.job_status("thread-1"))

    assert status is SubagentJobStatus.RUNNING


def test_aiq_backend_stop_cancels_active_job() -> None:
    """AIQ stop cancels the active async job for the thread."""
    backend = _FakeAIQSubagentBackend(responses=[{"status": "cancelled"}])
    backend._active_jobs["thread-1"] = "12345678-1234-1234-1234-123456789abc"

    asyncio.run(backend.stop("thread-1"))

    assert backend.requests == [
        ("POST", "/v1/jobs/async/job/12345678-1234-1234-1234-123456789abc/cancel"),
    ]


def test_aiq_backend_maps_remote_job_status() -> None:
    """AIQ job_status maps remote status strings to subagent job statuses."""
    backend = _FakeAIQSubagentBackend(responses=[{"status": "running"}])
    backend._active_jobs["thread-1"] = "12345678-1234-1234-1234-123456789abc"

    status = asyncio.run(backend.job_status("thread-1"))

    assert status is SubagentJobStatus.RUNNING
    assert backend.requests == [
        ("GET", "/v1/jobs/async/job/12345678-1234-1234-1234-123456789abc"),
    ]


def test_aiq_backend_recovers_remote_job_result() -> None:
    """AIQ backends can fetch final output for a durable remote job id."""
    backend = _FakeAIQSubagentBackend(
        responses=[
            {"status": "success"},
            {"report": "final report"},
        ]
    )

    result = asyncio.run(backend.remote_job_result("thread-1", "12345678-1234-1234-1234-123456789abc"))

    assert result.thread_id == "thread-1"
    assert result.state == "completed"
    assert result.output == "final report"
    assert backend.requests == [
        ("GET", "/v1/jobs/async/job/12345678-1234-1234-1234-123456789abc"),
        ("GET", "/v1/jobs/async/job/12345678-1234-1234-1234-123456789abc/report"),
    ]


def test_aiq_backend_reconciliation_restores_active_remote_job() -> None:
    """AIQ reconciliation restores and monitors durable active work."""
    backend = _FakeAIQSubagentBackend(responses=[{"status": "running"}])
    job = SubagentJob(
        subagent="researcher",
        thread_id="thread-1",
        remote_job_id="12345678-1234-1234-1234-123456789abc",
        status=SubagentJobStatus.RUNNING,
        prompt="research this",
    )

    outcome = asyncio.run(backend.reconcile(job))

    assert outcome.action is SubagentReconciliationAction.MONITOR
    assert outcome.backend_status == "RUNNING"
    assert backend.active_remote_job_id("thread-1") == job.remote_job_id


def test_aiq_backend_reconciliation_fails_ambiguous_submission() -> None:
    """AIQ reconciliation never redispatches work without a remote job id."""
    backend = _FakeAIQSubagentBackend(responses=[])
    job = SubagentJob(
        subagent="researcher",
        thread_id="thread-1",
        prompt="research this",
    )

    outcome = asyncio.run(backend.reconcile(job))

    assert outcome.action is SubagentReconciliationAction.FAIL
    assert "ambiguous" in outcome.reason


def test_acp_backend_launches_through_mocked_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """ACP backends initialize and close their command-launched process."""

    class FakeConnection:
        """Minimal initialized ACP connection."""

        initialized = False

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
