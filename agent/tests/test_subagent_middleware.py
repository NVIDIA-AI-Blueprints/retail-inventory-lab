"""Tests for subagent agent middleware helpers."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, SystemMessage

from inventory_agent.experiments import Experiment, ExperimentQueryService, ExperimentService
from inventory_agent.subagents import (
    SubagentJob,
    SubagentJobStatus,
    SubagentService,
    SubagentStatus,
    SubagentTurnResult,
)
from inventory_agent.subagents.middleware import (
    _SubagentToolsMiddleware,
    build_subagent_system_prompt,
)
from inventory_agent.utilities.registry import Registry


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


def _service(tmp_path: Path) -> SubagentService:
    """Build a fake subagent service."""
    return SubagentService(backends={"developer": _FakeBackend()}, registry=_registry(tmp_path / "jobs"))


def _registry(path: Path) -> Registry[SubagentJob]:
    """Build an isolated subagent registry."""
    return Registry(path, record_type=SubagentJob, key=lambda job: job.run_id)


def _queries(tmp_path: Path, subagents: SubagentService) -> ExperimentQueryService:
    """Build the required combined visibility layer."""
    experiments = ExperimentService(
        registry=Registry(
            tmp_path / "experiments",
            record_type=Experiment,
            key=lambda experiment: experiment.id,
        ),
        repo_root=tmp_path,
        subagents=subagents,
    )
    return ExperimentQueryService(experiments=experiments, subagents=subagents)


def test_build_subagent_system_prompt_lists_configured_subagents(tmp_path: Path) -> None:
    """Subagent prompt context lists configured subagents and usage guidance."""
    prompt = build_subagent_system_prompt("Base prompt.", _service(tmp_path))

    assert "Base prompt." in prompt
    assert "- developer (acp, resumable=true): Developer agent" in prompt
    assert "Subagent jobs are asynchronous" in prompt
    assert "Dispatch and continue experiment work through" in prompt
    assert "the experiment tools" in prompt
    assert "Never call" in prompt
    assert "backend directly" in prompt


def test_subagent_middleware_exposes_tools(tmp_path: Path) -> None:
    """The workflow's subagent component exposes its complete tool surface."""
    service = _service(tmp_path)
    middleware = _SubagentToolsMiddleware(service, _queries(tmp_path, service))

    assert [tool.name for tool in middleware.tools] == [
        "list_subagents",
        "get_subagent_status",
        "get_subagent_job",
        "list_subagent_jobs",
        "stop_subagent",
    ]


def test_subagent_middleware_appends_system_context(tmp_path: Path) -> None:
    """The workflow's subagent component appends model context."""

    async def run_middleware() -> None:
        service = _service(tmp_path)
        middleware = _SubagentToolsMiddleware(service, _queries(tmp_path, service))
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


def test_subagent_tools_read_jobs(tmp_path: Path) -> None:
    """Subagent tools expose persisted jobs without creating new work."""
    registry = _registry(tmp_path / "jobs")
    job = SubagentJob(
        subagent="developer",
        prompt="implement the plan",
        thread_id="developer-thread-1",
    )
    registry.save(job)
    service = SubagentService(backends={"developer": _FakeBackend()}, registry=registry)
    tools = {tool.name: tool for tool in _SubagentToolsMiddleware(service, _queries(tmp_path, service)).tools}

    job_payload = json.loads(tools["get_subagent_job"].invoke({"run_id": job.run_id}))
    jobs_payload = json.loads(tools["list_subagent_jobs"].invoke({}))

    assert job_payload["run_id"] == job.run_id
    assert [item["run_id"] for item in jobs_payload] == [job.run_id]
    assert jobs_payload[0]["resumable"] is True
