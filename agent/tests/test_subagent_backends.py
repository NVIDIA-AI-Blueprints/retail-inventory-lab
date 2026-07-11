"""Tests for configured subagent backend construction."""

from __future__ import annotations

import asyncio

import pytest

from inventory_lab_assistant.config import ACPSubagentConfig, AIQSubagentConfig
from inventory_lab_assistant.subagents import (
    ACPSubagentBackend,
    AIQSubagentBackend,
    SubagentJobStatus,
    SubagentNotConnectedError,
    SubagentOperationNotSupported,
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
    assert backend.url == "http://localhost:8000"


def test_build_subagent_backend_creates_acp_backend() -> None:
    """ACP configs build ACP backend objects."""
    config = ACPSubagentConfig(
        type="acp",
        command="npx",
        args=["@zed-industries/codex-acp"],
        env=["OPENAI_API_KEY"],
    )

    backend = build_subagent_backend("developer", config, "Developer agent")

    assert isinstance(backend, ACPSubagentBackend)
    assert backend.name == "developer"
    assert backend.description == "Developer agent"
    assert backend.type == "acp"
    assert backend.command == "npx"
    assert backend.args == ("@zed-industries/codex-acp",)
    assert backend.env == ("OPENAI_API_KEY",)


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
    resumed_thread_id = asyncio.run(backend.resume("previous-thread"))
    result = asyncio.run(backend.prompt(thread_id, "research this"))
    status = backend.status()
    job_status = asyncio.run(backend.job_status(thread_id))

    assert thread_id.startswith("researcher-")
    assert resumed_thread_id.startswith("researcher-")
    assert resumed_thread_id != "previous-thread"
    assert result.thread_id == thread_id
    assert result.state == "completed"
    assert result.output == "answer"
    assert status.name == "researcher"
    assert status.type == "aiq"
    assert status.state == "idle"
    assert status.active_turn_reasoning == ()
    assert job_status is SubagentJobStatus.DONE
    asyncio.run(backend.stop(thread_id))
    with pytest.raises(SubagentOperationNotSupported, match="steer is not supported"):
        asyncio.run(backend.steer(thread_id, "change direction"))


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


def test_acp_backend_implements_async_thread_contract() -> None:
    """ACP backends expose the shared async backend contract."""
    backend = ACPSubagentBackend(
        name="developer",
        config=ACPSubagentConfig(type="acp", command="npx"),
        description="Developer agent",
    )
    status = backend.status()

    assert status.name == "developer"
    assert status.type == "acp"
    assert status.state == "idle"
    assert status.active_turn_reasoning == ()

    with pytest.raises(SubagentNotConnectedError, match="no running process"):
        asyncio.run(backend.new())
    with pytest.raises(SubagentNotConnectedError, match="no running process"):
        asyncio.run(backend.resume("thread-1"))
    with pytest.raises(SubagentNotConnectedError, match="no running process"):
        asyncio.run(backend.prompt("thread-1", "implement this"))
    with pytest.raises(SubagentNotConnectedError, match="no running process"):
        asyncio.run(backend.job_status("thread-1"))
    with pytest.raises(SubagentNotConnectedError, match="no running process"):
        asyncio.run(backend.stop("thread-1"))
    with pytest.raises(SubagentNotConnectedError, match="no running process"):
        asyncio.run(backend.steer("thread-1", "use another approach"))

    asyncio.run(backend.close())
