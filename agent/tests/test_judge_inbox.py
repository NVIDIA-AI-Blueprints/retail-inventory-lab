"""Tests for durable judge completion coordination."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from pathlib import Path
from typing import cast

from eventbus_test_utils import wait_for_callbacks
from inventory_agent.agent.judge import JudgeDecision, SetStatusAction
from inventory_agent.services.eventbus import EventBus
from inventory_agent.services.experiments.models import ExperimentStatus
from inventory_agent.services.inbox import JudgeInboxItem, JudgeInboxService
from inventory_agent.services.inbox import service as inbox
from inventory_agent.services.subagents.events import JobEnd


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


def _decision(event_id: str, experiment_id: str) -> JudgeDecision:
    """Return a deterministic decision for one completion event."""
    return JudgeDecision(
        completion_run_id=event_id,
        experiment_id=experiment_id,
        rationale="The completed step is ready for evaluation.",
        actions=[SetStatusAction(action="set_status", status=ExperimentStatus.DEVELOP)],
    )


class _FakeJudgeGraph:
    """Return structured decisions while recording judge thread IDs."""

    def __init__(self, *, fail_on_invoke: bool = False) -> None:
        self.thread_ids: list[str] = []
        self._fail_on_invoke = fail_on_invoke

    async def ainvoke(self, inputs: object, config: dict[str, object]) -> dict[str, object]:
        del inputs
        configurable = cast(dict[str, str], config["configurable"])
        thread_id = configurable["thread_id"]
        self.thread_ids.append(thread_id)
        if self._fail_on_invoke:
            raise AssertionError(f"judge reran for {thread_id}")
        _, experiment_id, event_id = thread_id.split(":", maxsplit=2)
        return {"structured_response": _decision(event_id, experiment_id).model_dump()}


async def _wait_for_inbox(service: JudgeInboxService) -> None:
    """Wait until every scheduled experiment consumer finishes."""
    while service._experiment_tasks:
        await asyncio.gather(*tuple(service._experiment_tasks.values()), return_exceptions=True)


def test_judge_inbox_task_map_reports_judging_state(tmp_path: Path, monkeypatch) -> None:
    """The existing per-experiment consumer tracks Dashboard judging state."""

    async def scenario() -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        service = JudgeInboxService.from_config(
            graph=_FakeJudgeGraph(),  # type: ignore[arg-type]
            experiments=_FakeExperiments(),  # type: ignore[arg-type]
            event_bus=EventBus(),
            max_concurrent=1,
            registry_path=tmp_path / "inbox",
        )

        async def blocking_judge(item: JudgeInboxItem) -> JudgeDecision:
            started.set()
            await release.wait()
            return _decision(item.event_id, item.experiment_id)

        monkeypatch.setattr(service, "_run_judge", blocking_judge)
        await service.handle_events(_job_end("run-1"))
        await started.wait()

        assert service.is_judging("experiment-1") is True

        release.set()
        await _wait_for_inbox(service)
        assert service.is_judging("experiment-1") is False

    asyncio.run(scenario())


def test_judge_inbox_serializes_fifo_and_applies_decisions(tmp_path: Path, monkeypatch) -> None:
    """Completion events are judged and applied in experiment FIFO order."""

    async def scenario() -> None:
        event_bus = EventBus()
        experiments = _FakeExperiments()
        graph = _FakeJudgeGraph()
        trace_contexts: list[dict[str, object]] = []

        @contextmanager
        def fake_tracing_context(**kwargs: object):
            trace_contexts.append(kwargs)
            yield

        monkeypatch.setattr(inbox, "tracing_context", fake_tracing_context)

        service = JudgeInboxService.from_config(
            graph=graph,  # type: ignore[arg-type]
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

        assert graph.thread_ids == ["judge:experiment-1:run-1", "judge:experiment-1:run-2"]
        assert trace_contexts == [
            {
                "parent": False,
                "tags": ["judge"],
                "metadata": {
                    "thread_id": "judge:experiment-1:run-1",
                    "experiment_id": "experiment-1",
                    "completion_run_id": "run-1",
                },
            },
            {
                "parent": False,
                "tags": ["judge"],
                "metadata": {
                    "thread_id": "judge:experiment-1:run-2",
                    "experiment_id": "experiment-1",
                    "completion_run_id": "run-2",
                },
            },
        ]
        assert experiments.statuses == [
            ("experiment-1", ExperimentStatus.DEVELOP),
            ("experiment-1", ExperimentStatus.DEVELOP),
        ]
        assert service.get("run-1") is not None
        assert service.get("missing") is None
        assert service.list_pending() == []

        _job_end("run-1").publish(event_bus)
        await wait_for_callbacks(event_bus)
        await _wait_for_inbox(service)
        assert graph.thread_ids == ["judge:experiment-1:run-1", "judge:experiment-1:run-2"]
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

        first_service = JudgeInboxService.from_config(
            graph=_FakeJudgeGraph(),  # type: ignore[arg-type]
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

        second_service = JudgeInboxService.from_config(
            graph=_FakeJudgeGraph(fail_on_invoke=True),  # type: ignore[arg-type]
            experiments=experiments,  # type: ignore[arg-type]
            event_bus=EventBus(),
            max_concurrent=1,
            registry_path=registry_path,
        )
        await second_service.start()
        await _wait_for_inbox(second_service)

        assert experiments.statuses == [("experiment-1", ExperimentStatus.DEVELOP)]
        assert second_service.list_pending() == []
        await second_service.close()

    asyncio.run(scenario())


def test_judge_inbox_ignores_jobs_without_an_experiment(tmp_path: Path) -> None:
    """Unlinked subagent completions do not enter the judge workflow."""

    async def scenario() -> None:
        event_bus = EventBus()

        service = JudgeInboxService.from_config(
            graph=_FakeJudgeGraph(),  # type: ignore[arg-type]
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
