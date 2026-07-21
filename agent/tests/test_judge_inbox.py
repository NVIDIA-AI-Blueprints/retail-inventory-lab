"""Tests for durable judge completion coordination."""

from __future__ import annotations

import asyncio
from pathlib import Path

from eventbus_test_utils import wait_for_callbacks
from inventory_agent.agent.inbox import JudgeInboxItem, JudgeInboxService
from inventory_agent.agent.judge import JudgeDecision, SetStatusAction, WaitAction
from inventory_agent.experiments.models import ExperimentStatus
from inventory_agent.subagents.events import JobEnd
from inventory_agent.utilities.eventbus import EventBus


class _FakeExperiments:
    """Record programmatically applied judge actions."""

    def __init__(self) -> None:
        self.statuses: list[tuple[str, ExperimentStatus]] = []

    def set_status(self, experiment_id: str, status: ExperimentStatus) -> None:
        self.statuses.append((experiment_id, status))


def _job_end(run_id: str, experiment_id: str = "experiment-1") -> JobEnd:
    """Build one experiment-linked terminal subagent event."""
    return JobEnd(
        {
            "run_id": run_id,
            "subagent": "developer",
            "status": "DONE",
            "launch_metadata": {
                "experiment_id": experiment_id,
                "assistant_workspace_root": "/workspace",
            },
        }
    )


def _decision(item: JudgeInboxItem) -> JudgeDecision:
    """Return a deterministic decision for one inbox item."""
    return JudgeDecision(
        completion_run_id=item.event_id,
        experiment_id=item.experiment_id,
        rationale="The completed step is ready for evaluation.",
        actions=[SetStatusAction(action="set_status", status=ExperimentStatus.EVALUATE)],
    )


async def _wait_for_inbox(service: JudgeInboxService) -> None:
    """Wait until every scheduled experiment consumer finishes."""
    while service._experiment_tasks:
        await asyncio.gather(*tuple(service._experiment_tasks.values()), return_exceptions=True)


def test_judge_inbox_serializes_fifo_and_applies_decisions(tmp_path: Path) -> None:
    """Completion events are judged and applied in experiment FIFO order."""

    async def scenario() -> None:
        event_bus = EventBus()
        experiments = _FakeExperiments()
        judged: list[str] = []

        async def run_judge(item: JudgeInboxItem) -> JudgeDecision:
            judged.append(item.event_id)
            return _decision(item)

        service = JudgeInboxService.from_config(
            run_judge=run_judge,
            experiments=experiments,  # type: ignore[arg-type]
            event_bus=event_bus,
            max_concurrent=2,
            registry_path=tmp_path / "inbox",
        )
        await service.start()
        _job_end("run-1").publish(event_bus)
        _job_end("run-2").publish(event_bus)
        await wait_for_callbacks(event_bus)
        await _wait_for_inbox(service)

        assert judged == ["run-1", "run-2"]
        assert experiments.statuses == [
            ("experiment-1", ExperimentStatus.EVALUATE),
            ("experiment-1", ExperimentStatus.EVALUATE),
        ]
        assert service.list_pending() == []

        _job_end("run-1").publish(event_bus)
        await wait_for_callbacks(event_bus)
        await _wait_for_inbox(service)
        assert judged == ["run-1", "run-2"]
        await service.close()

    asyncio.run(scenario())


def test_judge_inbox_resumes_persisted_decision_without_rerunning_judge(tmp_path: Path) -> None:
    """Restart resumes unapplied actions from the persisted judge decision."""

    async def scenario() -> None:
        registry_path = tmp_path / "inbox"
        first_bus = EventBus()

        class FailingExperiments(_FakeExperiments):
            def set_status(self, experiment_id: str, status: ExperimentStatus) -> None:
                raise RuntimeError("temporary persistence failure")

        async def run_first_judge(item: JudgeInboxItem) -> JudgeDecision:
            return _decision(item)

        first_service = JudgeInboxService.from_config(
            run_judge=run_first_judge,
            experiments=FailingExperiments(),  # type: ignore[arg-type]
            event_bus=first_bus,
            max_concurrent=1,
            registry_path=registry_path,
        )
        await first_service.start()
        _job_end("run-1").publish(first_bus)
        await wait_for_callbacks(first_bus)
        await _wait_for_inbox(first_service)
        pending = first_service.list_pending()
        assert pending[0].decision is not None
        assert pending[0].applied_action_count == 0
        await first_service.close()

        experiments = _FakeExperiments()

        async def unexpected_judge(item: JudgeInboxItem) -> JudgeDecision:
            raise AssertionError(f"judge reran for {item.event_id}")

        second_service = JudgeInboxService.from_config(
            run_judge=unexpected_judge,
            experiments=experiments,  # type: ignore[arg-type]
            event_bus=EventBus(),
            max_concurrent=1,
            registry_path=registry_path,
        )
        await second_service.start()
        await _wait_for_inbox(second_service)

        assert experiments.statuses == [("experiment-1", ExperimentStatus.EVALUATE)]
        assert second_service.list_pending() == []
        await second_service.close()

    asyncio.run(scenario())


def test_judge_inbox_ignores_jobs_without_an_experiment(tmp_path: Path) -> None:
    """Unlinked subagent completions do not enter the judge workflow."""

    async def scenario() -> None:
        event_bus = EventBus()

        async def run_judge(item: JudgeInboxItem) -> JudgeDecision:
            return JudgeDecision(
                completion_run_id=item.event_id,
                experiment_id=item.experiment_id,
                rationale="No changes needed.",
                actions=[WaitAction(action="wait", reason="No experiment context.")],
            )

        service = JudgeInboxService.from_config(
            run_judge=run_judge,
            experiments=_FakeExperiments(),  # type: ignore[arg-type]
            event_bus=event_bus,
            max_concurrent=1,
            registry_path=tmp_path / "inbox",
        )
        await service.start()
        JobEnd({"run_id": "run-1", "status": "DONE"}).publish(event_bus)
        await wait_for_callbacks(event_bus)

        assert service.list_pending() == []
        await service.close()

    asyncio.run(scenario())
