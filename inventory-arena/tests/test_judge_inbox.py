# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for durable judge completion coordination."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

import pytest
from langchain_core.messages import AIMessage

from eventbus_test_utils import wait_for_callbacks
from inventory_arena.services.eventbus import EventBus
from inventory_arena.services.experiments.conversation import MAX_CONVERSATION_CHARS, ConversationMessage
from inventory_arena.services.experiments.models import Experiment
from inventory_arena.services.inbox import JudgeInboxItem, JudgeInboxService
from inventory_arena.services.subagents.events import JobCancelled, JobEnd


class _FakeExperiments:
    """Return persisted experiment context used by judge prompts."""

    def __init__(self) -> None:
        self.records: dict[str, Experiment] = {}

    def get(self, experiment_id: str) -> Experiment:
        """Return one experiment with artifact paths."""
        return self.records.setdefault(experiment_id, Experiment(
            id=experiment_id,
            name="Test experiment",
            plan_md_path=Path("/workspace/plans/test.md"),
            report_md_path=Path("/workspace/src/test/README.md"),
        ))

    def get_messages(self, experiment_id: str) -> list[ConversationMessage]:
        """Return the experiment's public conversation."""
        return self.get(experiment_id).messages

    def add_message(self, experiment_id: str, content: str, **kwargs: object) -> ConversationMessage:
        """Record one final reply, ignoring a repeated completion."""
        messages = self.get(experiment_id).messages
        message_id = kwargs.pop("message_id", None)
        for existing in messages:
            if existing.id == message_id:
                return existing
        message = ConversationMessage.model_validate({"id": message_id, "content": content, **kwargs})
        messages.append(message)
        return message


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
        if outcome != "no_action":
            assert self.inbox is not None
            experiment_id = configurable["thread_id"].split(":")[1]
            with self.inbox.apply_judge_action(experiment_id):
                if outcome == "block":
                    self.inbox.block_experiment(experiment_id, "Restore the unavailable dependency.")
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


def test_recovered_completion_waits_for_judge_configuration(tmp_path: Path) -> None:
    """Startup completions remain queued until the judge can review them."""

    async def scenario() -> None:
        event_bus = EventBus()
        service = JudgeInboxService.from_config(
            experiments=_FakeExperiments(),  # type: ignore[arg-type]
            event_bus=event_bus,
            max_concurrent=1,
            registry_path=tmp_path / "inbox",
        )
        try:
            _job_end("recovered-run").publish(event_bus)
            await wait_for_callbacks(event_bus)
            await _wait_for_inbox(service)

            queued = service.get("recovered-run")
            assert queued is not None
            assert queued.consumed_at is None
            assert queued.block is None
            assert queued.error is None
            assert not service.is_judging("experiment-1")

            graph = _FakeJudgeGraph("finish")
            graph.inbox = service
            service.set_graph(graph)  # type: ignore[arg-type]
            await service.start()
            await _wait_for_inbox(service)

            completed = service.get("recovered-run")
            assert completed is not None and completed.consumed_at is not None
            assert completed.output == "finish response"
            assert completed.block is None
            assert completed.error is None
            assert service.list_blocked() == []
            assert graph.thread_ids == ["judge:experiment-1:recovered-run:0"]
        finally:
            await service.close()

    asyncio.run(scenario())


def test_reconcile_preserves_existing_judge_message(tmp_path: Path) -> None:
    """Saved conversation text wins when replaying a judge completion at startup."""
    from inventory_arena.services.experiments import ExperimentService
    from inventory_arena.services.registry import Registry

    registry = Registry(tmp_path / "experiments", record_type=Experiment, key=lambda item: item.id)
    original = ConversationMessage(id="judge:run-1:0", author="judge", content="Published review")
    registry.save(Experiment(id="experiment-1", name="Test", messages=[original]))
    experiments = ExperimentService(registry=registry, repo_root=tmp_path)
    item = JudgeInboxItem(
        event_id="run-1", experiment_id="experiment-1", sequence=1,
        payload={}, output="Different saved review",
    )
    Registry(
        tmp_path / "inbox", record_type=JudgeInboxItem, key=lambda entry: entry.event_id,
    ).save(item)
    # Reload so reconciliation uses the persisted completion, as on restart.
    service = JudgeInboxService.from_config(
        experiments=experiments, event_bus=EventBus(), max_concurrent=1,
        registry_path=tmp_path / "inbox",
    )
    service.set_graph(_FakeJudgeGraph())  # type: ignore[arg-type]

    async def scenario() -> None:
        await service.start()
        assert experiments.get("experiment-1").messages == [original]
        await service.close()

    asyncio.run(scenario())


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


def test_judge_receives_bounded_history_without_duplicate_snapshot_messages(tmp_path: Path) -> None:
    """Fresh judge sessions share the limit and retain the latest user request."""

    async def scenario() -> None:
        """Capture the judge prompt for a conversation beyond the budget."""
        graph = _FakeJudgeGraph("finish")
        service = _service(tmp_path, graph)
        experiment = service._experiments.get("experiment-1")
        experiment.messages = [
            ConversationMessage(author="developer", content="Old response. " + "x" * 40_000),
            ConversationMessage(author="user", content="Preserve the baseline."),
            ConversationMessage(author="evaluator", content="λ" * 39_000),
        ]
        original = list(experiment.messages)
        await service.start()
        await service.handle_events(_job_end("run-1"))
        await _wait_for_inbox(service)

        inputs = cast(dict[str, list[dict[str, str]]], graph.inputs[0])
        prompt = inputs["messages"][0]["content"]
        history = prompt.split("Experiment conversation, oldest first:\n\n", 1)[1]
        assert len(history) <= MAX_CONVERSATION_CHARS
        assert "Old response." not in history
        assert "Preserve the baseline." in history
        assert '"messages":' not in prompt
        assert "get_experiment_messages" in prompt
        assert experiment.messages[:3] == original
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


def test_judge_without_lifecycle_action_blocks_until_resumed(tmp_path: Path) -> None:
    """An explanatory answer cannot consume an event without a successful action."""

    async def scenario() -> None:
        event_bus = EventBus()
        graph = _FakeJudgeGraph("no_action", "finish", "finish")
        service = _service(tmp_path, graph, event_bus)
        await service.start()
        try:
            _job_end("run-1").publish(event_bus)
            _job_end("run-2").publish(event_bus)
            await wait_for_callbacks(event_bus)
            await _wait_for_inbox(service)

            blocked = service.get("run-1")
            assert blocked is not None and blocked.block is not None
            assert blocked.block.kind == "judge_error"
            assert blocked.block.message == "Judge review ended without a successful lifecycle tool call."
            assert blocked.consumed_at is None
            assert [item.event_id for item in service.list_pending()] == ["run-1", "run-2"]
            assert graph.thread_ids == ["judge:experiment-1:run-1:0"]
            with (
                pytest.raises(ValueError, match="not under review"),
                service.apply_judge_action("experiment-1"),
            ):
                pytest.fail("A completed review must release its action allowance.")

            service.resume("run-1")
            await _wait_for_inbox(service)

            assert service.list_pending() == []
            assert graph.thread_ids == [
                "judge:experiment-1:run-1:0",
                "judge:experiment-1:run-1:1",
                "judge:experiment-1:run-2:0",
            ]
        finally:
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
