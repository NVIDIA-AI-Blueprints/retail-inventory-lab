"""Tests for subagent agent middleware helpers."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, SystemMessage

from inventory_lab_assistant.subagents import SubagentJobStatus, SubagentService, SubagentStatus, SubagentTurnResult
from inventory_lab_assistant.subagents.middleware import (
    SubagentMiddleware,
    assistant_thread_context,
    build_subagent_system_prompt,
)
from inventory_lab_assistant.subagents.registry import SubagentRegistry


class _FakeBackend:
    """Minimal backend for subagent middleware tests."""

    name = "developer"
    type = "acp"
    resumable = True
    response_cache: Path | None = None
    description = "Developer agent"

    async def new(self) -> str:
        """Return a fake thread id."""
        return "thread-1"

    async def resume(self, thread_id: str) -> str:
        """Return a fake resumed thread id."""
        return thread_id

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Return a fake result."""
        return SubagentTurnResult(thread_id=thread_id, state="completed", output=f"done: {message}")

    async def job_status(self, thread_id: str) -> SubagentJobStatus:
        """Return a fake remote job status."""
        return SubagentJobStatus.PENDING

    def restore_active_job(self, thread_id: str, remote_job_id: str) -> None:
        """Accept restored runtime mappings."""

    async def stop(self, thread_id: str) -> None:
        """Accept stop requests."""

    async def cancel_remote_job(self, remote_job_id: str) -> None:
        """Accept remote cancellation requests."""

    async def close(self) -> None:
        """Accept close requests."""

    def status(self) -> SubagentStatus:
        """Return fake status."""
        return SubagentStatus(name=self.name, type="acp", state="idle")


class _BusyBackend(_FakeBackend):
    """Backend that keeps one prompt active for busy-thread tests."""

    def __init__(self) -> None:
        self.prompt_started = asyncio.Event()
        self.finish_prompt = asyncio.Event()

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Block until the test releases the active prompt."""
        self.prompt_started.set()
        await self.finish_prompt.wait()
        return SubagentTurnResult(thread_id=thread_id, state="completed", output="done")


def _service(tmp_path: Path) -> SubagentService:
    """Build a fake subagent service."""
    return SubagentService(backends={"developer": _FakeBackend()}, registry=SubagentRegistry(tmp_path / "jobs"))


async def _wait_for_job(service: SubagentService, run_id: str) -> None:
    """Wait until a persisted job reaches a terminal status."""
    for _ in range(100):
        if service.get_job(run_id).status in {SubagentJobStatus.DONE, SubagentJobStatus.FAIL}:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"job did not reach terminal status: {run_id}")


def test_build_subagent_system_prompt_lists_configured_subagents(tmp_path: Path) -> None:
    """Subagent prompt context lists configured subagents and usage guidance."""
    prompt = build_subagent_system_prompt("Base prompt.", _service(tmp_path))

    assert "Base prompt." in prompt
    assert "- developer (acp, resumable=true): Developer agent" in prompt
    assert "Subagent jobs are asynchronous" in prompt
    assert "Ordinary follow-ups are rejected while their thread is busy" in prompt
    assert "Not all jobs are resumable" in prompt
    assert "a new session is started instead" in prompt


def test_subagent_middleware_exposes_tools(tmp_path: Path) -> None:
    """SubagentMiddleware exposes subagent tools through the middleware API."""
    middleware = SubagentMiddleware(_service(tmp_path))

    assert [tool.name for tool in middleware.tools] == [
        "list_subagents",
        "get_subagent_status",
        "dispatch_subagent",
        "continue_subagent_job",
        "get_subagent_job",
        "list_subagent_jobs",
        "stop_subagent",
    ]


def test_subagent_middleware_appends_system_context(tmp_path: Path) -> None:
    """SubagentMiddleware appends subagent context to model requests."""

    async def run_middleware() -> None:
        middleware = SubagentMiddleware(_service(tmp_path))
        captured: dict[str, SystemMessage] = {}
        request = ModelRequest(
            model=object(),
            messages=[],
            system_message=SystemMessage(content="Base prompt."),
            state={},
            runtime=None,
        )

        async def handler(model_request: ModelRequest[None]) -> ModelResponse[None]:
            captured["system_message"] = model_request.system_message
            return ModelResponse(result=[AIMessage(content="ok")])

        await middleware.awrap_model_call(request, handler)

        text_blocks = [
            block["text"] for block in captured["system_message"].content_blocks if block.get("type") == "text"
        ]
        assert text_blocks[0] == "Base prompt."
        assert "Subagent service:" in text_blocks[1]
        assert "- developer (acp, resumable=true): Developer agent" in text_blocks[1]

    asyncio.run(run_middleware())


def test_subagent_tools_dispatch_and_read_job(tmp_path: Path) -> None:
    """Subagent tools dispatch jobs and read persisted results."""

    async def run_tools() -> None:
        service = _service(tmp_path)
        tools = {tool.name: tool for tool in SubagentMiddleware(service).tools}

        dispatch_result = await tools["dispatch_subagent"].ainvoke(
            {"subagent_name": "developer", "prompt": "implement the plan"}
        )
        dispatch_payload = json.loads(dispatch_result)
        await _wait_for_job(service, dispatch_payload["run_id"])

        job_result = tools["get_subagent_job"].invoke({"run_id": dispatch_payload["run_id"]})
        job_payload = json.loads(job_result)
        jobs_result = tools["list_subagent_jobs"].invoke({})
        jobs_payload = json.loads(jobs_result)
        alive_jobs_result = tools["list_subagent_jobs"].invoke({"alive_only": True})
        alive_jobs_payload = json.loads(alive_jobs_result)

        assert dispatch_payload["status"] == "PENDING"
        assert dispatch_payload["message"] == (
            "This subagent will run asynchronously and notify you when complete. Do not poll for subagent completion."
        )
        assert job_payload["status"] == "DONE"
        assert job_payload["response"] == "done: implement the plan"
        assert [job["run_id"] for job in jobs_payload] == [dispatch_payload["run_id"]]
        assert jobs_payload[0]["resumable"] is True
        assert alive_jobs_payload == []

    asyncio.run(run_tools())


def test_subagent_tools_continue_interrupted_job(tmp_path: Path) -> None:
    """The continuation tool resumes the saved subagent thread as a linked run."""

    async def run_tool() -> None:
        registry = SubagentRegistry(tmp_path / "jobs")
        interrupted = registry.create(
            subagent_name="developer",
            backend_type="acp",
            task="implement the plan",
            thread_id="developer-thread-1",
            launch_metadata={"assistant_thread_id": "assistant-thread-1"},
        )
        registry.mark_interrupted(interrupted.run_id, reason="server stopped")
        service = SubagentService(backends={"developer": _FakeBackend()}, registry=registry)
        tool = {tool.name: tool for tool in SubagentMiddleware(service).tools}["continue_subagent_job"]

        result = await tool.ainvoke({"run_id": interrupted.run_id, "prompt": "inspect the changes and continue"})
        payload = json.loads(result)
        await _wait_for_job(service, payload["run_id"])

        assert payload["thread_id"] == "developer-thread-1"
        assert payload["parent_run_id"] == interrupted.run_id
        assert service.get_job(interrupted.run_id).resolution_run_id == payload["run_id"]

    asyncio.run(run_tool())


def test_dispatch_subagent_tool_sends_follow_up_to_existing_thread(tmp_path: Path) -> None:
    """The dispatch tool accepts an existing thread ID for a follow-up turn."""

    async def run_tool() -> None:
        service = _service(tmp_path)
        tool = {tool.name: tool for tool in SubagentMiddleware(service).tools}["dispatch_subagent"]

        result = await tool.ainvoke(
            {
                "subagent_name": "developer",
                "prompt": "review the implementation",
                "thread_id": "developer-thread-1",
            }
        )
        payload = json.loads(result)
        await _wait_for_job(service, payload["run_id"])

        assert payload["thread_id"] == "developer-thread-1"

    asyncio.run(run_tool())


def test_dispatch_subagent_tool_reports_busy_thread(tmp_path: Path) -> None:
    """The dispatch tool tells the manager how to resolve a busy thread."""

    async def run_tool() -> None:
        backend = _BusyBackend()
        service = SubagentService(backends={"developer": backend}, registry=SubagentRegistry(tmp_path / "jobs"))
        tool = {tool.name: tool for tool in SubagentMiddleware(service).tools}["dispatch_subagent"]

        first_result = await tool.ainvoke(
            {"subagent_name": "developer", "prompt": "first task", "thread_id": "thread-1"}
        )
        first_payload = json.loads(first_result)
        await backend.prompt_started.wait()

        second_result = await tool.ainvoke(
            {"subagent_name": "developer", "prompt": "second task", "thread_id": "thread-1"}
        )
        second_payload = json.loads(second_result)

        assert second_payload["scheduled"] is False
        assert second_payload["thread_id"] == "thread-1"
        assert second_payload["active_run_ids"] == [first_payload["run_id"]]
        assert second_payload["suggested_action"] == "Use stop_subagent to cancel the current work, then retry."

        backend.finish_prompt.set()
        await _wait_for_job(service, first_payload["run_id"])

    asyncio.run(run_tool())


def test_dispatch_subagent_captures_assistant_thread_metadata(tmp_path: Path) -> None:
    """dispatch_subagent stores the launching assistant thread ID for event routing."""

    async def run_tool() -> None:
        service = _service(tmp_path)
        tool = {tool.name: tool for tool in SubagentMiddleware(service).tools}["dispatch_subagent"]
        runtime = SimpleNamespace(config={"configurable": {"thread_id": "assistant-thread-1"}})

        dispatch_result = await tool.coroutine(
            subagent_name="developer",
            prompt="implement the plan",
            runtime=runtime,
        )
        dispatch_payload = json.loads(dispatch_result)
        persisted_job = service.get_job(dispatch_payload["run_id"])

        assert dispatch_payload["launch_metadata"] == {"assistant_thread_id": "assistant-thread-1"}
        assert persisted_job.launch_metadata == {"assistant_thread_id": "assistant-thread-1"}

    asyncio.run(run_tool())


def test_dispatch_subagent_uses_tool_call_thread_metadata_fallback(tmp_path: Path) -> None:
    """dispatch_subagent falls back to middleware tool-call runtime metadata."""

    async def run_tool() -> None:
        service = _service(tmp_path)
        middleware = SubagentMiddleware(service)
        tool = {tool.name: tool for tool in middleware.tools}["dispatch_subagent"]
        request = SimpleNamespace(runtime=SimpleNamespace(config={"configurable": {"thread_id": "assistant-thread-1"}}))

        async def handler(_request: object) -> object:
            return await tool.coroutine(subagent_name="developer", prompt="implement the plan")

        dispatch_result = await middleware.awrap_tool_call(request, handler)  # type: ignore[arg-type]
        dispatch_payload = json.loads(dispatch_result)
        persisted_job = service.get_job(dispatch_payload["run_id"])

        assert dispatch_payload["launch_metadata"] == {"assistant_thread_id": "assistant-thread-1"}
        assert persisted_job.launch_metadata == {"assistant_thread_id": "assistant-thread-1"}

    asyncio.run(run_tool())


def test_dispatch_subagent_uses_frontend_thread_context_fallback(tmp_path: Path) -> None:
    """dispatch_subagent falls back to the active frontend assistant thread context."""

    async def run_tool() -> None:
        service = _service(tmp_path)
        tool = {tool.name: tool for tool in SubagentMiddleware(service).tools}["dispatch_subagent"]

        with assistant_thread_context("assistant-thread-1"):
            dispatch_result = await tool.ainvoke({"subagent_name": "developer", "prompt": "implement the plan"})

        dispatch_payload = json.loads(dispatch_result)
        persisted_job = service.get_job(dispatch_payload["run_id"])

        assert dispatch_payload["launch_metadata"] == {"assistant_thread_id": "assistant-thread-1"}
        assert persisted_job.launch_metadata == {"assistant_thread_id": "assistant-thread-1"}

    asyncio.run(run_tool())
