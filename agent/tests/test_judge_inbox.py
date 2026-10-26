# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for durable judge completion coordination."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage

from eventbus_test_utils import wait_for_callbacks
from inventory_agent.agent.judge import ACPJudge
from inventory_agent.services.eventbus import EventBus
from inventory_agent.services.experiments.models import Experiment
from inventory_agent.services.inbox import JudgeInboxItem, JudgeInboxService
from inventory_agent.services.subagents import SubagentJobStatus
from inventory_agent.services.subagents.events import JobCancelled, JobEnd


class _FakeExperiments:
    """Return persisted experiment context used by judge prompts."""

    def get(self, experiment_id: str) -> Experiment:
        """Return one experiment with artifact paths."""
        return Experiment(
            id=experiment_id,
            name="Test experiment",
            plan_md_path=Path("/workspace/plans/test.md"),
            report_md_path=Path("/workspace/src/test/README.md"),
        )


class _FakeJudgeGraph:
    """Simulate lifecycle tool selection while recording judge inputs."""

    def __init__(self, *outcomes: str) -> None:
        self.outcomes = list(outcomes or ("finish",))
        self.inputs: list[object] = []
        self.thread_ids: list[str] = []
        self.inbox: JudgeInboxService | None = None

    async def ainvoke(self, inputs: object, config: dict[str, object]) -> dict[str, object]:
        """Apply the configured tool outcome for one invocation."""
        self.inputs.append(inputs)
        configurable = cast(dict[str, str], config["configurable"])
        self.thread_ids.append(configurable["thread_id"])
        outcome = self.outcomes.pop(0) if self.outcomes else "finish"
        if outcome == "error":
            raise RuntimeError("model unavailable")
        if outcome == "block":
            assert self.inbox is not None
            self.inbox.block_experiment("experiment-1", "Restore the unavailable dependency.")
        return {"messages": [AIMessage(content=f"{outcome} response")]}


def _job_end(run_id: str, experiment_id: str = "experiment-1") -> JobEnd:
    """Build a routed developer completion event."""
    return JobEnd(
        {
            "run_id": run_id,
            "subagent": "developer",
            "status": "DONE",
            "thread_id": "thread-1",
            "response": "Persisted chat log that must not enter the judge prompt.",
            "launch_metadata": {"experiment_id": experiment_id},
        }
    )


def _service(tmp_path: Path, graph: _FakeJudgeGraph, event_bus: EventBus | None = None) -> JudgeInboxService:
    """Build one isolated inbox service."""
    service = JudgeInboxService.from_config(
        graph=graph,  # type: ignore[arg-type]
        experiments=_FakeExperiments(),  # type: ignore[arg-type]
        event_bus=event_bus or EventBus(),
        max_concurrent=2,
        registry_path=tmp_path / "inbox",
    )
    graph.inbox = service
    return service


def test_judge_readiness_requires_graph_and_completed_startup(tmp_path: Path) -> None:
    """Readiness covers graph construction, inbox startup, and shutdown."""
    service = JudgeInboxService.from_config(
        experiments=_FakeExperiments(),  # type: ignore[arg-type]
        event_bus=EventBus(),
        max_concurrent=1,
        registry_path=tmp_path / "inbox",
    )

    async def run() -> None:
        assert not service.is_ready
        service.set_graph(_FakeJudgeGraph())  # type: ignore[arg-type]
        assert not service.is_ready
        await service.start()
        assert service.is_ready
        await service.close()
        assert not service.is_ready

    asyncio.run(run())


def test_judge_inbox_ignores_legacy_structured_decision_fields() -> None:
    """Legacy structured-output state validates but is omitted when resaved."""
    item = JudgeInboxItem.model_validate(
        {
            "event_id": "run-1",
            "experiment_id": "experiment-1",
            "sequence": 1,
            "payload": {},
            "decision": {"rationale": "complete", "action": {"action": "finish"}},
            "applied_action_count": 1,
            "correction_attempts": 0,
            "correction": None,
            "block": {
                "kind": "apply_error",
                "message": "action could not be applied",
                "action_index": 0,
                "action": {"action": "dispatch_development"},
            },
        }
    )

    persisted = item.model_dump(mode="json")
    assert item.block is not None
    persisted_block = item.block.model_dump(mode="json")

    assert "decision" not in persisted
    assert "applied_action_count" not in persisted
    assert "correction_attempts" not in persisted
    assert "correction" not in persisted
    assert item.block.kind == "judge_error"
    assert "action_index" not in persisted_block
    assert "action" not in persisted_block


async def _wait_for_inbox(service: JudgeInboxService) -> None:
    """Wait until every scheduled experiment consumer finishes."""
    while service._experiment_tasks:
        await asyncio.gather(*tuple(service._experiment_tasks.values()), return_exceptions=True)


def test_judge_consumes_completion_after_lifecycle_tool_call(tmp_path: Path) -> None:
    """A successful lifecycle tool call consumes the completion event."""

    async def scenario() -> None:
        event_bus = EventBus()
        graph = _FakeJudgeGraph("finish")
        service = _service(tmp_path, graph, event_bus)
        await service.start()

        _job_end("run-1").publish(event_bus)
        await wait_for_callbacks(event_bus)
        await _wait_for_inbox(service)

        item = service.get("run-1")
        assert item is not None and item.consumed_at is not None
        assert item.block is None
        assert item.output == "finish response"
        assert item.error is None
        assert graph.thread_ids == ["judge:experiment-1:run-1:0"]
        judge_input = cast(dict[str, list[dict[str, str]]], graph.inputs[0])
        prompt = judge_input["messages"][0]["content"]
        assert '"response"' not in prompt
        assert "experiment.plan_md_path" in prompt
        assert "experiment.report_md_path" in prompt
        await service.close()

    asyncio.run(scenario())

def test_judge_processes_completion_events_in_fifo_order(tmp_path: Path) -> None:
    """One experiment's completion events remain serialized."""

    async def scenario() -> None:
        event_bus = EventBus()
        graph = _FakeJudgeGraph("finish", "finish")
        service = _service(tmp_path, graph, event_bus)
        await service.start()

        _job_end("run-1").publish(event_bus)
        _job_end("run-2").publish(event_bus)
        await wait_for_callbacks(event_bus)
        await _wait_for_inbox(service)

        assert graph.thread_ids == ["judge:experiment-1:run-1:0", "judge:experiment-1:run-2:0"]
        assert service.list_pending() == []
        await service.close()

    asyncio.run(scenario())


def test_judge_requested_block_can_be_resumed(tmp_path: Path) -> None:
    """The block tool persists recovery state and resume starts a fresh thread."""

    async def scenario() -> None:
        event_bus = EventBus()
        graph = _FakeJudgeGraph("block", "finish")
        service = _service(tmp_path, graph, event_bus)
        await service.start()

        _job_end("run-1").publish(event_bus)
        await wait_for_callbacks(event_bus)
        await _wait_for_inbox(service)
        blocked = service.get("run-1")
        assert blocked is not None and blocked.block is not None
        assert blocked.block.kind == "judge_requested"
        assert blocked.output == "block response"
        assert blocked.error is None

        resumed = service.resume("run-1")
        assert resumed.decision_revision == 1
        await _wait_for_inbox(service)

        completed = service.get("run-1")
        assert completed is not None and completed.consumed_at is not None
        assert completed.block is None
        assert completed.output == "finish response"
        assert completed.error is None
        assert graph.thread_ids == ["judge:experiment-1:run-1:0", "judge:experiment-1:run-1:1"]
        await service.close()

    asyncio.run(scenario())


def test_block_experiment_targets_oldest_pending_item(tmp_path: Path) -> None:
    """The MCP-facing block operation targets the active FIFO boundary."""
    graph = _FakeJudgeGraph()
    service = _service(tmp_path, graph)
    service._registry.save(
        JudgeInboxItem(
            event_id="run-1",
            experiment_id="experiment-1",
            sequence=1,
            payload=_job_end("run-1").payload,
        )
    )

    blocked = service.block_experiment("experiment-1", "Restore the model endpoint.")

    assert blocked.event_id == "run-1"
    assert blocked.block is not None
    assert blocked.block.message == "Restore the model endpoint."


def test_judge_model_error_creates_durable_block(tmp_path: Path) -> None:
    """Model failures remain recoverable through the judge inbox."""

    async def scenario() -> None:
        event_bus = EventBus()
        service = _service(tmp_path, _FakeJudgeGraph("error"), event_bus)
        await service.start()

        _job_end("run-1").publish(event_bus)
        await wait_for_callbacks(event_bus)
        await _wait_for_inbox(service)

        item = service.get("run-1")
        assert item is not None and item.block is not None
        assert item.block.kind == "judge_error"
        assert item.block.error_type == "RuntimeError"
        assert item.output is None
        assert item.error == "RuntimeError: model unavailable"
        await service.close()

    asyncio.run(scenario())


def test_cancelled_job_does_not_trigger_judge(tmp_path: Path) -> None:
    """Cancellation events never enqueue a judge evaluation."""

    async def run() -> None:
        event_bus = EventBus()
        graph = _FakeJudgeGraph()
        service = _service(tmp_path, graph, event_bus)
        await service.start()
        try:
            payload = {**_job_end("cancelled-run").payload, "status": "CANCELLED"}
            JobCancelled(payload).publish(event_bus)
            await wait_for_callbacks(event_bus)
            assert service.list_pending() == []
            assert service.get("cancelled-run") is None
            assert graph.inputs == []
        finally:
            await service.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("acted", "status", "error"),
    [
        (True, SubagentJobStatus.DONE, None),
        (False, SubagentJobStatus.DONE, "without a successful lifecycle tool call"),
        (True, SubagentJobStatus.CANCELLED, "ACP judge job judge-1 ended with"),
    ],
)
def test_acp_judge_consumes_only_completed_reviews_with_a_lifecycle_action(
    tmp_path: Path, acted: bool, status: SubagentJobStatus, error: str | None
) -> None:
    """An ACP review blocks its item unless its judge job completes after a lifecycle action in this review."""
    subagents, event_bus = MagicMock(), EventBus()
    service = _service(tmp_path, ACPJudge(subagents), event_bus)  # type: ignore[arg-type]
    # An action recorded by an earlier review must not count for this one.
    service.judge_actions.add("experiment-1")
    job = MagicMock(run_id="judge-1", status=status, response="Review complete.")

    async def dispatch(subagent: str, task: str) -> MagicMock:
        if acted:
            service.judge_actions.add("experiment-1")
        return MagicMock(run_id=job.run_id)

    subagents.dispatch = AsyncMock(side_effect=dispatch)
    subagents.wait_for_job = AsyncMock(return_value=job)

    async def scenario() -> None:
        await service.start()
        _job_end("run-1").publish(event_bus)
        await wait_for_callbacks(event_bus)
        await _wait_for_inbox(service)
        await service.close()

    asyncio.run(scenario())

    item = service.get("run-1")
    subagent, task = subagents.dispatch.await_args.args
    assert item is not None and subagent == "judge" and "project filesystem is rooted" in task
    if error is None:
        assert item.consumed_at is not None and item.output == "Review complete."
    else:
        assert item.consumed_at is None and item.block is not None and item.block.kind == "judge_error"
        assert error in (item.error or "")
