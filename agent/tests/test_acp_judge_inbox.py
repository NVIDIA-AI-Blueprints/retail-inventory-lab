# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline ACP reviews that call real Arena MCP tools before returning summaries."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from acp import text_block
from acp.schema import AgentMessageChunk

import inventory_agent.services.subagents.backends.acp as acp_backend_module
from eventbus_test_utils import wait_for_callbacks
from inventory_agent.agent.acp_judge import ACPJudge
from inventory_agent.config import ACPSubagentConfig, ExperimentConfig, MetricCatalog, MetricDefinition, SubagentsConfig
from inventory_agent.services.api.mcp import build_mcp_server
from inventory_agent.services.eventbus import EventBus
from inventory_agent.services.experiments import ExperimentService, ExperimentStatus
from inventory_agent.services.inbox import JudgeInboxService
from inventory_agent.services.subagents import SubagentService
from inventory_agent.services.subagents.events import JobEnd

_MCP_URL = "http://127.0.0.1:57341/mcp"


@pytest.fixture
def peer(monkeypatch: pytest.MonkeyPatch):
    """Mock the remote ACP peer while retaining client callbacks and real MCP tools."""
    state = SimpleNamespace(tools=["finish_experiment"], calls=[], prompts=[], sessions=[], error=False)

    class Connection:
        def __init__(self, client) -> None:
            self.client = client

        async def initialize(self, **kwargs: object) -> None:
            assert kwargs["client_info"].name == "inventory-lab-judge-subagent"

        async def new_session(self, *, cwd: str, mcp_servers=None) -> object:
            state.sessions.append(mcp_servers)
            return SimpleNamespace(session_id=f"judge-{len(state.sessions)}")

        async def prompt(self, *, session_id: str, prompt: list[object]) -> object:
            state.prompts.append("".join(getattr(block, "text", "") for block in prompt))
            if state.error:
                raise RuntimeError("ACP backend unavailable")
            experiment = state.experiments.get(state.experiment_id)
            # Simulate the harness's native filesystem reads, not preloaded evidence.
            assert "PLAN_EVIDENCE_SENTINEL" in experiment.plan_md_path.read_text()
            assert "REPORT_EVIDENCE_SENTINEL" in experiment.report_md_path.read_text()
            await state.server.call_tool("list_experiment_metrics", {})
            tool = state.tools.pop(0)
            arguments = {"experiment_id": state.experiment_id}
            if tool == "finish_experiment":
                arguments["metrics"] = {"reward": 1_250_000}
            elif tool == "block_experiment":
                arguments["message"] = "Restore the unavailable dependency."
            await state.server.call_tool(tool, arguments)
            state.calls.append(tool)
            for chunk in ("Review complete. ", "The lifecycle tool succeeded."):
                await self.client.session_update(
                    session_id, AgentMessageChunk(session_update="agent_message_chunk", content=text_block(chunk)),
                )
            return SimpleNamespace(stop_reason="end_turn")

    @asynccontextmanager
    async def spawn(client, *args: object, **kwargs: object):
        yield Connection(client), SimpleNamespace(stderr=None)

    monkeypatch.setattr(acp_backend_module, "spawn_isolated_agent_process", spawn)
    return state


def _services(tmp_path: Path, peer):
    bus = EventBus()
    subagents = SubagentService.from_config(
        SubagentsConfig(developer=ACPSubagentConfig(type="acp", command="offline-acp")),
        registry_path=tmp_path / "subagents", event_bus=bus, judge_type="acp", mcp_server_url=_MCP_URL,
    )
    experiments = ExperimentService.from_config(
        experiment_config=ExperimentConfig(metric_catalog=MetricCatalog(metrics=[MetricDefinition(
            key="reward", label="Reward", format="number", direction="maximize", display_order=0,
            leaderboard_priority=1,
        )])),
        registry_path=tmp_path / "experiments", repo_root=tmp_path, subagents=subagents, event_bus=bus,
    )
    inbox = JudgeInboxService.from_config(
        judge=ACPJudge(subagents, project_root=tmp_path), experiments=experiments,
        event_bus=bus, max_concurrent=1, registry_path=tmp_path / "inbox",
    )
    experiment = experiments.create(name="ACP MCP review", slug="acp-mcp-review")
    experiment.plan_md_path.write_text("# Plan\nPLAN_EVIDENCE_SENTINEL", encoding="utf-8")
    experiment.report_md_path.write_text("# Report\nREPORT_EVIDENCE_SENTINEL\nReward: 1250000.", encoding="utf-8")
    experiments.set_status(experiment.id, ExperimentStatus.DEVELOP)
    peer.server = build_mcp_server(experiments, subagents, inbox)
    peer.experiments = experiments
    peer.experiment_id = experiment.id
    return bus, subagents, experiments, inbox


def _completion(run_id: str, experiment_id: str) -> JobEnd:
    return JobEnd({
        "run_id": run_id, "subagent": "developer", "status": "DONE", "thread_id": "developer-1",
        "response": "DEVELOPER_CHAT_SENTINEL", "launch_metadata": {"experiment_id": experiment_id},
    })


async def _drain(bus: EventBus, inbox: JudgeInboxService) -> None:
    await wait_for_callbacks(bus)
    while inbox._experiment_tasks:
        await asyncio.gather(*tuple(inbox._experiment_tasks.values()), return_exceptions=True)
        await wait_for_callbacks(bus)


def test_acp_mcp_calls_finish_and_consume_fifo_without_recursive_judging(tmp_path: Path, peer) -> None:
    """Two completions each call actual MCP lifecycle tools, then return plain summaries."""
    async def scenario() -> None:
        peer.tools = ["finish_experiment", "finish_experiment"]
        bus, subagents, experiments, inbox = _services(tmp_path, peer)
        assert not inbox.is_ready
        try:
            await subagents.start()
            await inbox.start()
            assert inbox.is_ready
            for run_id in ("developer-run-1", "developer-run-2"):
                _completion(run_id, peer.experiment_id).publish(bus)
            await _drain(bus, inbox)

            result = experiments.get(peer.experiment_id)
            assert result.status is ExperimentStatus.SUCCESS and result.metrics == {"reward": 1_250_000}
            assert peer.calls == ["finish_experiment", "finish_experiment"]
            jobs = subagents.list_jobs()
            assert len(jobs) == 2 and all(job.subagent == "judge" for job in jobs)
            assert [job.launch_metadata["judge_event_id"] for job in sorted(jobs, key=lambda job: job.created_at)] == [
                "developer-run-1", "developer-run-2",
            ]
            for run_id in ("developer-run-1", "developer-run-2"):
                item = inbox.get(run_id)
                assert item is not None and item.consumed_at is not None and item.block is None
                assert item.output == "Review complete. The lifecycle tool succeeded."
            assert inbox.list_pending() == []
            assert all(inbox.get(job.run_id) is None and "experiment_id" not in job.launch_metadata for job in jobs)
            assert all(len(servers) == 1 and servers[0].name == "arena_judge" and servers[0].url == _MCP_URL
                       for servers in peer.sessions)
            assert all("DEVELOPER_CHAT_SENTINEL" not in prompt and "PLAN_EVIDENCE_SENTINEL" not in prompt
                       and "REPORT_EVIDENCE_SENTINEL" not in prompt for prompt in peer.prompts)
            assert "experiment.plan_md_path" in peer.prompts[0] and "experiment.report_md_path" in peer.prompts[0]
            assert subagents._get_backend("judge").config.permission_policy == "allow_once"
        finally:
            await inbox.close()
            await subagents.close()
            await experiments.close()
        assert not inbox.is_ready

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


def test_acp_mcp_block_can_resume_with_a_fresh_review(tmp_path: Path, peer) -> None:
    async def scenario() -> None:
        peer.tools = ["block_experiment", "finish_experiment"]
        bus, subagents, experiments, inbox = _services(tmp_path, peer)
        try:
            await subagents.start()
            await inbox.start()
            _completion("developer-run-1", peer.experiment_id).publish(bus)
            await _drain(bus, inbox)
            item = inbox.get("developer-run-1")
            assert item is not None and item.block is not None and item.block.kind == "judge_requested"
            assert item.consumed_at is None
            inbox.resume(item.event_id)
            await _drain(bus, inbox)
            completed = inbox.get(item.event_id)
            assert completed is not None and completed.consumed_at is not None and completed.block is None
            assert experiments.get(peer.experiment_id).status is ExperimentStatus.SUCCESS
            assert peer.calls == ["block_experiment", "finish_experiment"]
            assert sorted(job.launch_metadata["judge_revision"] for job in subagents.list_jobs()) == [0, 1]
            assert "Please retry" in peer.prompts[1]
        finally:
            await inbox.close()
            await subagents.close()
            await experiments.close()

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


def test_acp_backend_failure_blocks_completion_without_mcp_action(tmp_path: Path, peer) -> None:
    async def scenario() -> None:
        peer.error = True
        bus, subagents, experiments, inbox = _services(tmp_path, peer)
        try:
            await subagents.start()
            await inbox.start()
            _completion("developer-run-1", peer.experiment_id).publish(bus)
            await _drain(bus, inbox)
            item = inbox.get("developer-run-1")
            assert item is not None and item.block is not None and item.block.kind == "judge_error"
            assert item.consumed_at is None and "ACP backend unavailable" in (item.error or "")
            assert experiments.get(peer.experiment_id).status is ExperimentStatus.DEVELOP
            assert peer.calls == []
        finally:
            await inbox.close()
            await subagents.close()
            await experiments.close()

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))
