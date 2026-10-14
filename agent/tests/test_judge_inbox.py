"""Tests for durable ACP judge coordination and service-owned actions."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from acp import text_block
from acp.schema import AgentMessageChunk

import inventory_agent.services.subagents.backends.acp as acp_backend_module
from eventbus_test_utils import wait_for_callbacks
from inventory_agent.agent.judge import ACPJudge, JudgeDecision
from inventory_agent.config import ACPSubagentConfig, ExperimentConfig, MetricCatalog, MetricDefinition, SubagentsConfig
from inventory_agent.services.eventbus import EventBus
from inventory_agent.services.experiments import ExperimentService
from inventory_agent.services.experiments.models import Experiment, ExperimentStatus
from inventory_agent.services.inbox import JudgeInboxItem, JudgeInboxService
from inventory_agent.services.subagents import SubagentService
from inventory_agent.services.subagents.events import JobEnd
from inventory_agent.services.subagents.models import SubagentJob, SubagentJobStatus


class _FakeExperiments:
    """Expose persisted evidence and record owning-service lifecycle actions."""

    def __init__(self, root: Path) -> None:
        self.plan = root / "plan.md"
        self.report = root / "report.md"
        self.plan.write_text("# Plan\nRun the requested evaluation.", encoding="utf-8")
        self.report.write_text("# Report\nEvaluation complete. Reward: 1250000.", encoding="utf-8")
        self.actions: list[tuple[str, str, dict[str, object]]] = []

    def get(self, experiment_id: str) -> Experiment:
        return Experiment(
            id=experiment_id, name="Test experiment", status=ExperimentStatus.DEVELOP,
            plan_md_path=self.plan, report_md_path=self.report,
        )

    def list_metric_definitions(self) -> list[MetricDefinition]:
        return [MetricDefinition(
            key="reward", label="Reward", format="number", direction="maximize", display_order=0,
        )]

    async def dispatch(
        self, experiment_id: str, prompt: str, *, thread_id: str | None = None, action_id: str | None = None
    ) -> SubagentJob:
        self.actions.append(("dispatch", experiment_id, {
            "prompt": prompt, "thread_id": thread_id, "action_id": action_id,
        }))
        return SubagentJob(subagent="developer", prompt=prompt, thread_id=thread_id)

    def finalize(self, experiment_id: str, *, status: ExperimentStatus, metrics: dict[str, float]) -> Experiment:
        self.actions.append(("finish", experiment_id, {"status": status, "metrics": metrics}))
        return self.get(experiment_id)

    async def cancel(self, experiment_id: str) -> Experiment:
        self.actions.append(("cancel", experiment_id, {}))
        return self.get(experiment_id)


class _FakeJudge:
    """Return review decisions while recording independent completion contexts."""

    def __init__(self, *outcomes: JudgeDecision | Exception) -> None:
        self.outcomes = list(outcomes or (JudgeDecision(action="finish", metrics={"reward": 1_250_000}),))
        self.prompts: list[str] = []
        self.calls: list[tuple[str, str, int]] = []

    async def review(self, prompt: str, *, event_id: str, experiment_id: str, revision: int) -> JudgeDecision:
        self.prompts.append(prompt)
        self.calls.append((event_id, experiment_id, revision))
        outcome = self.outcomes.pop(0) if self.outcomes else JudgeDecision(action="cancel")
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _job_end(run_id: str, experiment_id: str = "experiment-1") -> JobEnd:
    return JobEnd({
        "run_id": run_id, "subagent": "developer", "status": "DONE", "thread_id": "thread-1",
        "response": "Persisted chat log that must not enter the judge prompt.",
        "launch_metadata": {"experiment_id": experiment_id},
    })


def _service(
    tmp_path: Path, judge: _FakeJudge, event_bus: EventBus | None = None,
    *, experiments: _FakeExperiments | None = None,
) -> JudgeInboxService:
    return JudgeInboxService.from_config(
        judge=judge,  # type: ignore[arg-type]
        experiments=experiments or _FakeExperiments(tmp_path),  # type: ignore[arg-type]
        event_bus=event_bus or EventBus(), max_concurrent=2, registry_path=tmp_path / "inbox",
    )


async def _wait_for_inbox(service: JudgeInboxService) -> None:
    while service._experiment_tasks:
        await asyncio.gather(*tuple(service._experiment_tasks.values()), return_exceptions=True)


def test_judge_readiness_requires_reviewer_and_completed_startup(tmp_path: Path) -> None:
    service = JudgeInboxService.from_config(
        experiments=_FakeExperiments(tmp_path),  # type: ignore[arg-type]
        event_bus=EventBus(), max_concurrent=1, registry_path=tmp_path / "inbox",
    )

    async def run() -> None:
        assert not service.is_ready
        service.set_judge(_FakeJudge())  # type: ignore[arg-type]
        assert not service.is_ready
        await service.start()
        assert service.is_ready
        await service.close()
        assert not service.is_ready

    asyncio.run(run())


def test_judge_inbox_ignores_legacy_structured_decision_fields() -> None:
    item = JudgeInboxItem.model_validate({
        "event_id": "run-1", "experiment_id": "experiment-1", "sequence": 1, "payload": {},
        "decision": {"rationale": "complete", "action": {"action": "finish"}},
        "applied_action_count": 1, "correction_attempts": 0, "correction": None,
        "block": {
            "kind": "apply_error", "message": "action could not be applied", "action_index": 0,
            "action": {"action": "dispatch_development"},
        },
    })
    persisted = item.model_dump(mode="json")
    assert item.block is not None
    assert item.block.kind == "judge_error"
    assert not {"decision", "applied_action_count", "correction_attempts", "correction"}.intersection(persisted)
    assert not {"action_index", "action"}.intersection(item.block.model_dump(mode="json"))


def test_judge_consumes_completion_with_evidence_and_without_manager_chat(tmp_path: Path) -> None:
    async def scenario() -> None:
        event_bus = EventBus()
        judge = _FakeJudge()
        experiments = _FakeExperiments(tmp_path)
        service = _service(tmp_path, judge, event_bus, experiments=experiments)
        await service.start()

        _job_end("run-1").publish(event_bus)
        await wait_for_callbacks(event_bus)
        await _wait_for_inbox(service)

        item = service.get("run-1")
        assert item is not None and item.consumed_at is not None
        assert item.block is None and item.error is None
        assert json.loads(item.output or "{}")["action"] == "finish"
        assert judge.calls == [("run-1", "experiment-1", 0)]
        prompt = judge.prompts[0]
        assert '"response"' not in prompt
        assert "Persisted chat log" not in prompt
        assert "plan_markdown" in prompt and "Run the requested evaluation." in prompt
        assert "report_markdown" in prompt and "Reward: 1250000." in prompt
        assert "metric_definitions" in prompt and '"reward"' in prompt
        assert len(experiments.actions) == 1
        await service.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(("decision", "expected"), [
    (JudgeDecision(action="dispatch", prompt="Complete evaluation.", thread_id="thread-1"), (
        "dispatch", "experiment-1", {
            "prompt": "Complete evaluation.", "thread_id": "thread-1", "action_id": "judge:run-1:0",
        },
    )),
    (JudgeDecision(action="finish", metrics={"reward": 1_250_000}), (
        "finish", "experiment-1", {"status": ExperimentStatus.SUCCESS, "metrics": {"reward": 1_250_000}},
    )),
    (JudgeDecision(action="cancel"), ("cancel", "experiment-1", {})),
])
def test_judge_applies_exactly_one_action_through_experiment_service(
    tmp_path: Path, decision: JudgeDecision, expected: tuple[str, str, dict[str, object]],
) -> None:
    async def scenario() -> None:
        experiments = _FakeExperiments(tmp_path)
        service = _service(tmp_path, _FakeJudge(decision), experiments=experiments)
        await service.start()
        await service.handle_events(_job_end("run-1"))
        await _wait_for_inbox(service)
        assert experiments.actions == [expected]
        item = service.get("run-1")
        assert item is not None and item.consumed_at is not None
        await service.close()

    asyncio.run(scenario())


def test_judge_processes_completion_events_in_fifo_order(tmp_path: Path) -> None:
    async def scenario() -> None:
        event_bus = EventBus()
        judge = _FakeJudge(JudgeDecision(action="cancel"), JudgeDecision(action="cancel"))
        service = _service(tmp_path, judge, event_bus)
        await service.start()
        _job_end("run-1").publish(event_bus)
        _job_end("run-2").publish(event_bus)
        await wait_for_callbacks(event_bus)
        await _wait_for_inbox(service)
        assert judge.calls == [("run-1", "experiment-1", 0), ("run-2", "experiment-1", 0)]
        assert service.list_pending() == []
        await service.close()

    asyncio.run(scenario())


def test_judge_requested_block_can_be_resumed(tmp_path: Path) -> None:
    async def scenario() -> None:
        judge = _FakeJudge(
            JudgeDecision(action="block", message="Restore the unavailable dependency."),
            JudgeDecision(action="finish", metrics={"reward": 1_250_000}),
        )
        experiments = _FakeExperiments(tmp_path)
        service = _service(tmp_path, judge, experiments=experiments)
        await service.start()
        await service.handle_events(_job_end("run-1"))
        await _wait_for_inbox(service)
        blocked = service.get("run-1")
        assert blocked is not None and blocked.block is not None
        assert blocked.block.kind == "judge_requested"
        assert blocked.block.message == "Restore the unavailable dependency."
        assert blocked.consumed_at is None
        assert experiments.actions == []

        resumed = service.resume("run-1")
        assert resumed.decision_revision == 1
        await _wait_for_inbox(service)
        completed = service.get("run-1")
        assert completed is not None and completed.consumed_at is not None
        assert completed.block is None and completed.error is None
        assert judge.calls == [("run-1", "experiment-1", 0), ("run-1", "experiment-1", 1)]
        assert "retry" in judge.prompts[1].lower()
        assert len(experiments.actions) == 1
        await service.close()

    asyncio.run(scenario())


def test_block_experiment_targets_oldest_pending_item(tmp_path: Path) -> None:
    service = _service(tmp_path, _FakeJudge())
    service._registry.save(JudgeInboxItem(
        event_id="run-1", experiment_id="experiment-1", sequence=1, payload=_job_end("run-1").payload,
    ))
    blocked = service.block_experiment("experiment-1", "Restore the ACP backend.")
    assert blocked.event_id == "run-1" and blocked.block is not None
    assert blocked.block.message == "Restore the ACP backend."


def test_judge_backend_error_creates_durable_block(tmp_path: Path) -> None:
    async def scenario() -> None:
        experiments = _FakeExperiments(tmp_path)
        service = _service(tmp_path, _FakeJudge(RuntimeError("ACP backend unavailable")), experiments=experiments)
        await service.start()
        await service.handle_events(_job_end("run-1"))
        await _wait_for_inbox(service)
        item = service.get("run-1")
        assert item is not None and item.block is not None
        assert item.block.kind == "judge_error" and item.block.error_type == "RuntimeError"
        assert item.output is None and item.consumed_at is None
        assert "ACP backend unavailable" in (item.error or "")
        assert experiments.actions == []
        await service.close()

        restarted = _service(tmp_path, _FakeJudge(), experiments=experiments)
        await restarted.start()
        assert restarted.is_blocked("experiment-1")
        assert experiments.actions == []
        await restarted.close()

    asyncio.run(scenario())


def test_judge_recovers_persisted_pending_completion_on_startup(tmp_path: Path) -> None:
    async def scenario() -> None:
        judge = _FakeJudge(JudgeDecision(action="cancel"))
        service = _service(tmp_path, judge)
        service._registry.save(JudgeInboxItem(
            event_id="run-1", experiment_id="experiment-1", sequence=1, payload=_job_end("run-1").payload,
        ))
        await service.start()
        await _wait_for_inbox(service)
        assert judge.calls == [("run-1", "experiment-1", 0)]
        assert service.list_pending() == []
        await service.close()

    asyncio.run(scenario())


def test_judge_completions_do_not_recursively_enqueue_reviews(tmp_path: Path) -> None:
    async def scenario() -> None:
        event_bus = EventBus()
        judge = _FakeJudge()
        service = _service(tmp_path, judge, event_bus)
        await service.start()
        JobEnd({
            "run_id": "judge-run-1", "subagent": "judge", "status": "DONE",
            "response": '{"action":"cancel"}',
            "launch_metadata": {
                "judge_event_id": "run-1", "judge_experiment_id": "experiment-1", "judge_revision": 0,
            },
        }).publish(event_bus)
        await wait_for_callbacks(event_bus)
        await _wait_for_inbox(service)
        assert judge.calls == []
        assert service.list_pending() == []
        assert service.get("judge-run-1") is None
        await service.close()

    asyncio.run(scenario())


def test_invalid_acp_decision_blocks_without_lifecycle_action(tmp_path: Path) -> None:
    async def scenario() -> None:
        experiments = _FakeExperiments(tmp_path)
        invalid_job = SubagentJob(
            subagent="judge", prompt="Review experiment.", status=SubagentJobStatus.DONE,
            response='{"action":"finish","metrics":{},"prompt":"Also run a worker"}',
        )
        subagents = SimpleNamespace(
            list_jobs=lambda **kwargs: [], dispatch=AsyncMock(return_value=invalid_job),
            wait_for_job=AsyncMock(return_value=invalid_job),
        )
        judge = ACPJudge(subagents, project_root=tmp_path)  # type: ignore[arg-type]
        service = JudgeInboxService.from_config(
            judge=judge, experiments=experiments,  # type: ignore[arg-type]
            event_bus=EventBus(), max_concurrent=1, registry_path=tmp_path / "inbox",
        )
        await service.start()
        await service.handle_events(_job_end("run-1"))
        await _wait_for_inbox(service)
        item = service.get("run-1")
        assert item is not None and item.block is not None
        assert item.block.kind == "judge_error" and item.consumed_at is None
        assert experiments.actions == []
        await service.close()

    asyncio.run(scenario())


def test_acp_completion_flows_through_real_services_to_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stream ACP output through durable jobs, judging, and experiment finalization."""
    prompts: list[tuple[str, str]] = []
    contexts: list[FakeProcessContext] = []

    class FakeConnection:
        """Mock only the remote ACP peer; retain its real client callbacks."""

        def __init__(self, client) -> None:
            self.client = client
            self.role = ""

        async def initialize(self, **kwargs: object) -> None:
            self.role = kwargs["client_info"].name

        async def new_session(self, *, cwd: str) -> object:
            assert cwd
            return SimpleNamespace(session_id=f"{self.role}-session")

        async def prompt(self, *, session_id: str, prompt: list[object]) -> object:
            prompts.append((self.role, "".join(getattr(block, "text", "") for block in prompt)))
            chunks = (
                ['{"action":"finish",', '"metrics":{"reward":1250000}}']
                if self.role == "inventory-lab-judge-subagent"
                else ["Evaluation complete. See the persisted report."]
            )
            for chunk in chunks:
                await self.client.session_update(
                    session_id, AgentMessageChunk(session_update="agent_message_chunk", content=text_block(chunk)),
                )
            return SimpleNamespace(stop_reason="end_turn")

    class FakeProcessContext:
        """Replace subprocess creation while recording normal backend teardown."""

        def __init__(self, client) -> None:
            self.connection = FakeConnection(client)
            self.closed = False

        async def __aenter__(self) -> tuple[FakeConnection, object]:
            return self.connection, SimpleNamespace(stderr=None)

        async def __aexit__(self, *args: object) -> None:
            self.closed = True

    def spawn(client, *args: object, **kwargs: object) -> FakeProcessContext:
        context = FakeProcessContext(client)
        contexts.append(context)
        return context

    monkeypatch.setattr(acp_backend_module, "spawn_isolated_agent_process", spawn)

    async def scenario() -> None:
        event_bus = EventBus()
        subagents = SubagentService.from_config(
            SubagentsConfig(developer=ACPSubagentConfig(type="acp", command="offline-acp")),
            registry_path=tmp_path / "subagents", event_bus=event_bus, max_concurrent=1,
        )
        experiments = ExperimentService.from_config(
            experiment_config=ExperimentConfig(metric_catalog=MetricCatalog(metrics=[MetricDefinition(
                key="reward", label="Reward", format="number", direction="maximize", display_order=0,
                leaderboard_priority=1,
            )])),
            registry_path=tmp_path / "experiments", repo_root=tmp_path,
            subagents=subagents, event_bus=event_bus,
        )
        inbox = JudgeInboxService.from_config(
            judge=ACPJudge(subagents, project_root=tmp_path), experiments=experiments,
            event_bus=event_bus, max_concurrent=1, registry_path=tmp_path / "inbox",
        )
        try:
            await subagents.start()
            await experiments.start()
            await inbox.start()
            experiment = experiments.create(name="Offline integration", slug="offline-integration")
            assert experiment.plan_md_path is not None and experiment.report_md_path is not None
            experiment.plan_md_path.write_text("# Plan\nEvaluate the requested policy.", encoding="utf-8")
            experiment.report_md_path.write_text("# Report\nEvaluation complete. Reward: 1250000.", encoding="utf-8")
            developer_job = await experiments.dispatch(experiment.id, "Evaluate the requested policy.")
            await subagents.wait_for_job(developer_job.run_id)
            await wait_for_callbacks(event_bus)
            await _wait_for_inbox(inbox)
            # Deliver the judge's own JobEnd before asserting it did not enqueue another review.
            await wait_for_callbacks(event_bus)
            await _wait_for_inbox(inbox)

            finished = experiments.get(experiment.id)
            assert finished.status is ExperimentStatus.SUCCESS
            assert finished.metrics == {"reward": 1_250_000}
            jobs = subagents.list_jobs()
            assert len(jobs) == 2
            judge_jobs = [job for job in jobs if job.subagent == "judge"]
            assert len(judge_jobs) == 1
            judge_job = judge_jobs[0]
            assert judge_job.status is SubagentJobStatus.DONE
            assert judge_job.launch_metadata == {
                "judge_event_id": developer_job.run_id,
                "judge_experiment_id": experiment.id,
                "judge_revision": 0,
            }
            item = inbox.get(developer_job.run_id)
            assert item is not None and item.consumed_at is not None
            assert item.block is None and item.error is None
            assert inbox.get(judge_job.run_id) is None
            assert inbox.list_pending() == []
            assert [role for role, _ in prompts] == [
                "inventory-lab-developer-subagent", "inventory-lab-judge-subagent",
            ]
            assert "Evaluation complete. Reward: 1250000." in prompts[1][1]
            assert "metric_definitions" in prompts[1][1]
        finally:
            await inbox.close()
            await subagents.close()
            await experiments.close()
            await wait_for_callbacks(event_bus)

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert len(contexts) == 2 and all(context.closed for context in contexts)
