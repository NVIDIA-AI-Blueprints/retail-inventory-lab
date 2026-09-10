"""Tests for durable judge completion coordination."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from pathlib import Path
from typing import cast

from eventbus_test_utils import wait_for_callbacks
from inventory_agent.agent.judge import (
    BlockAction,
    DispatchDevelopmentAction,
    DispatchResearchAction,
    FinalizeAction,
    JudgeDecision,
)
from inventory_agent.services.eventbus import EventBus
from inventory_agent.services.experiments import ExperimentActionRejectedError
from inventory_agent.services.experiments.models import Experiment, ExperimentKPIs, ExperimentStatus
from inventory_agent.services.inbox import JudgeBlock, JudgeInboxItem, JudgeInboxService
from inventory_agent.services.inbox import service as inbox
from inventory_agent.services.inbox.events import JudgeApplyBlocked
from inventory_agent.services.subagents import SubagentDisabledError, SubagentJob
from inventory_agent.services.subagents.events import JobEnd


class _FakeExperiments:
    """Record programmatically applied judge actions."""

    def __init__(self) -> None:
        self.development_dispatches: list[tuple[str, str, str | None, str]] = []

    async def dispatch_developer(
        self,
        experiment_id: str,
        prompt: str,
        *,
        thread_id: str | None,
        action_id: str,
    ) -> None:
        """Record a requested developer dispatch."""
        self.development_dispatches.append((experiment_id, prompt, thread_id, action_id))

    def get(self, experiment_id: str) -> Experiment:
        """Return the persisted experiment context used by the judge prompt."""
        return Experiment(id=experiment_id, name="Test experiment")


class _FakeSubagents:
    """Return persisted completed-job chat logs to the judge inbox."""

    def get_job(self, run_id: str) -> SubagentJob:
        """Return a persisted job with a multi-message response."""
        return SubagentJob(
            subagent="developer",
            run_id=run_id,
            prompt="Implement the experiment.",
            response="First message.\n\nSecond message.",
        )


def _job_end(
    run_id: str,
    experiment_id: str = "experiment-1",
    thread_id: str | None = None,
    response: str | None = None,
) -> JobEnd:
    """Build one experiment-linked terminal subagent event."""
    payload: dict[str, object] = {
        "run_id": run_id,
        "subagent": "developer",
        "status": "DONE",
        "response": response,
        "launch_metadata": {
            "experiment_id": experiment_id,
        },
    }
    if thread_id is not None:
        payload["thread_id"] = thread_id
    return JobEnd(payload)


def _decision(event_id: str, experiment_id: str) -> JudgeDecision:
    """Return a deterministic decision for one completion event."""
    return JudgeDecision(
        completion_run_id=event_id,
        experiment_id=experiment_id,
        rationale="The completed step is ready for evaluation.",
        action=DispatchDevelopmentAction(action="dispatch_development", prompt="Continue the evaluation."),
    )


def _block_decision(event_id: str, experiment_id: str) -> JudgeDecision:
    """Return a deterministic human-intervention decision."""
    return JudgeDecision(
        completion_run_id=event_id,
        experiment_id=experiment_id,
        rationale="The backend cannot make progress without intervention.",
        action=BlockAction(action="block", message="Restore the researcher backend connection."),
    )


def _structured_response(decision: JudgeDecision) -> dict[str, object]:
    """Return only the fields selected by the model-facing judge schema."""
    return decision.model_dump(exclude={"completion_run_id", "experiment_id"})


def _judge_thread_context(thread_id: str) -> tuple[str, str]:
    """Extract the experiment and event ids from a versioned judge thread."""
    _, experiment_id, event_id, _ = thread_id.split(":")
    return experiment_id, event_id


class _FakeJudgeGraph:
    """Return structured decisions while recording judge thread IDs."""

    def __init__(self, *, fail_on_invoke: bool = False) -> None:
        self.thread_ids: list[str] = []
        self.run_names: list[str] = []
        self.inputs: list[object] = []
        self._fail_on_invoke = fail_on_invoke

    async def ainvoke(self, inputs: object, config: dict[str, object]) -> dict[str, object]:
        self.inputs.append(inputs)
        self.run_names.append(cast(str, config["run_name"]))
        configurable = cast(dict[str, str], config["configurable"])
        thread_id = configurable["thread_id"]
        self.thread_ids.append(thread_id)
        if self._fail_on_invoke:
            raise AssertionError(f"judge reran for {thread_id}")
        experiment_id, event_id = _judge_thread_context(thread_id)
        return {"structured_response": _structured_response(_decision(event_id, experiment_id))}


class _BlockingJudgeGraph(_FakeJudgeGraph):
    """Request intervention once, then return a decision after recovery."""

    async def ainvoke(self, inputs: object, config: dict[str, object]) -> dict[str, object]:
        self.inputs.append(inputs)
        configurable = cast(dict[str, str], config["configurable"])
        thread_id = configurable["thread_id"]
        self.thread_ids.append(thread_id)
        experiment_id, event_id = _judge_thread_context(thread_id)
        decision = (
            _block_decision(event_id, experiment_id)
            if len(self.thread_ids) == 1
            else _decision(event_id, experiment_id)
        )
        return {"structured_response": _structured_response(decision)}


async def _wait_for_inbox(service: JudgeInboxService) -> None:
    """Wait until every scheduled experiment consumer finishes."""
    while service._experiment_tasks:
        await asyncio.gather(*tuple(service._experiment_tasks.values()), return_exceptions=True)


def test_judge_inbox_clears_blocks_by_thread_or_experiment(tmp_path: Path) -> None:
    """Successful recovery and finalization consume stale judge blocks."""
    service = JudgeInboxService.from_config(
        graph=_FakeJudgeGraph(),  # type: ignore[arg-type]
        experiments=_FakeExperiments(),  # type: ignore[arg-type]
        event_bus=EventBus(),
        max_concurrent=1,
        registry_path=tmp_path / "inbox",
    )
    for sequence, (event_id, experiment_id, thread_id) in enumerate(
        [
            ("run-1", "experiment-1", "thread-1"),
            ("run-2", "experiment-1", "thread-2"),
            ("run-3", "experiment-2", "thread-1"),
        ],
        start=1,
    ):
        service._registry.save(
            JudgeInboxItem(
                event_id=event_id,
                experiment_id=experiment_id,
                sequence=sequence,
                payload={"thread_id": thread_id},
                block=JudgeBlock(kind="judge_error", message="Temporary backend failure."),
            )
        )

    assert service.clear_blocked_for_thread("thread-1") == 2
    assert [item.event_id for item in service.list_blocked()] == ["run-2"]
    cleared = service.get("run-1")
    assert cleared is not None
    assert cleared.block is None
    assert cleared.consumed_at is not None

    assert service.clear_blocked_for_experiment("experiment-1") == 1
    assert service.list_blocked() == []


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
            subagents=_FakeSubagents(),  # type: ignore[arg-type]
            event_bus=event_bus,
            max_concurrent=2,
            registry_path=tmp_path / "inbox",
        )
        await service.start()
        _job_end("run-1").publish(event_bus)
        _job_end("run-2").publish(event_bus)
        await wait_for_callbacks(event_bus)
        await _wait_for_inbox(service)

        assert graph.thread_ids == ["judge:experiment-1:run-1:0", "judge:experiment-1:run-2:0"]
        assert graph.run_names == ["judge_agent", "judge_agent"]
        assert trace_contexts == [
            {
                "parent": False,
                "tags": ["judge"],
                "metadata": {
                    "thread_id": "judge:experiment-1:run-1:0",
                    "experiment_id": "experiment-1",
                    "completion_run_id": "run-1",
                },
            },
            {
                "parent": False,
                "tags": ["judge"],
                "metadata": {
                    "thread_id": "judge:experiment-1:run-2:0",
                    "experiment_id": "experiment-1",
                    "completion_run_id": "run-2",
                },
            },
        ]
        assert experiments.development_dispatches == [
            ("experiment-1", "Continue the evaluation.", None, "judge:run-1:0:0"),
            ("experiment-1", "Continue the evaluation.", None, "judge:run-2:0:0"),
        ]
        first_input = cast(dict[str, list[dict[str, str]]], graph.inputs[0])
        judge_prompt = first_input["messages"][0]["content"]
        assert '"plan_markdown"' not in judge_prompt
        assert '"report_markdown"' not in judge_prompt
        assert '"plan_md_path"' in judge_prompt
        assert '"report_md_path"' in judge_prompt
        assert "completed_job.response" in judge_prompt
        assert "experiment.plan_md_path" in judge_prompt
        assert "experiment.report_md_path" in judge_prompt
        assert '"response": "First message.\\n\\nSecond message."' in judge_prompt
        assert service.get("run-1") is not None
        assert service.get("missing") is None
        assert service.list_pending() == []

        _job_end("run-1").publish(event_bus)
        await wait_for_callbacks(event_bus)
        await _wait_for_inbox(service)
        assert graph.thread_ids == ["judge:experiment-1:run-1:0", "judge:experiment-1:run-2:0"]
        await service.close()

    asyncio.run(scenario())


def test_judge_requested_block_waits_for_manual_resume(tmp_path: Path) -> None:
    """A resumed judge-requested block receives a fresh judge decision."""

    async def scenario() -> None:
        event_bus = EventBus()
        graph = _BlockingJudgeGraph()
        blocked_event = event_bus.wait_for(JudgeApplyBlocked)
        service = JudgeInboxService.from_config(
            graph=graph,  # type: ignore[arg-type]
            experiments=_FakeExperiments(),  # type: ignore[arg-type]
            event_bus=event_bus,
            max_concurrent=1,
            registry_path=tmp_path / "inbox",
        )

        await service.handle_events(_job_end("run-1"))
        await _wait_for_inbox(service)
        await wait_for_callbacks(event_bus)

        item = service.get("run-1")
        assert item is not None
        assert item.block is not None
        assert item.block.kind == "judge_requested"
        assert item.block.message == "Restore the researcher backend connection."
        assert item.applied_action_count == 1
        assert item.consumed_at is None
        assert (await blocked_event).payload["message"] == "Restore the researcher backend connection."

        await service.reconcile()
        await _wait_for_inbox(service)
        assert graph.thread_ids == ["judge:experiment-1:run-1:0"]

        service.resume("run-1")
        await _wait_for_inbox(service)

        assert graph.thread_ids == ["judge:experiment-1:run-1:0", "judge:experiment-1:run-1:1"]
        assert "The user has indicated this problem should be resolved" in str(graph.inputs[1])
        assert "dispatch a fresh subagent of the same role" in str(graph.inputs[1])
        assert "Do not treat the failed completion as successful evidence" in str(graph.inputs[1])
        assert '"run_id": "run-1"' in str(graph.inputs[1])
        resumed = service.get("run-1")
        assert resumed is not None
        assert resumed.decision == _decision("run-1", "experiment-1")
        assert service.list_pending() == []
        await service.close()

    asyncio.run(scenario())


def test_judge_execution_error_blocks_without_automatic_retry(tmp_path: Path) -> None:
    """An uncaught judge error becomes durable blocked work."""

    async def scenario() -> None:
        graph = _FakeJudgeGraph(fail_on_invoke=True)
        service = JudgeInboxService.from_config(
            graph=graph,  # type: ignore[arg-type]
            experiments=_FakeExperiments(),  # type: ignore[arg-type]
            event_bus=EventBus(),
            max_concurrent=1,
            registry_path=tmp_path / "inbox",
        )

        await service.handle_events(_job_end("run-1"))
        await _wait_for_inbox(service)
        item = service.get("run-1")
        assert item is not None
        assert item.decision is None
        assert item.block is not None
        assert item.block.kind == "judge_error"
        assert item.block.error_type == "AssertionError"

        await service.reconcile()
        await _wait_for_inbox(service)
        assert graph.thread_ids == ["judge:experiment-1:run-1:0"]
        await service.close()

    asyncio.run(scenario())


def test_judge_inbox_blocks_failed_apply_until_manually_resumed(tmp_path: Path) -> None:
    """A failed apply stays blocked until resume retries its persisted decision."""

    async def scenario() -> None:
        registry_path = tmp_path / "inbox"
        first_bus = EventBus()

        class FailingExperiments(_FakeExperiments):
            async def dispatch_developer(
                self,
                experiment_id: str,
                prompt: str,
                *,
                thread_id: str | None,
                action_id: str,
            ) -> None:
                del experiment_id, prompt, thread_id, action_id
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
        assert pending[0].block is not None
        assert pending[0].block.kind == "apply_error"
        assert pending[0].block.action_index == 0
        assert pending[0].block.error_type == "RuntimeError"
        assert pending[0].block.message == "temporary persistence failure"
        assert first_service.is_blocked("experiment-1") is True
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

        assert experiments.development_dispatches == []
        second_service.resume("run-1")
        await _wait_for_inbox(second_service)

        assert experiments.development_dispatches == [
            ("experiment-1", "Continue the evaluation.", None, "judge:run-1:0:0")
        ]
        assert second_service.list_pending() == []
        assert second_service.is_blocked("experiment-1") is False
        await second_service.close()

    asyncio.run(scenario())


def test_judge_inbox_corrects_dispatch_to_disabled_subagent(tmp_path: Path) -> None:
    """A disabled subagent dispatch returns to the judge as a rejected decision."""

    async def scenario() -> None:
        class CorrectingGraph(_FakeJudgeGraph):
            """Dispatch disabled research once, then select development."""

            async def ainvoke(self, inputs: object, config: dict[str, object]) -> dict[str, object]:
                self.inputs.append(inputs)
                configurable = cast(dict[str, str], config["configurable"])
                thread_id = configurable["thread_id"]
                self.thread_ids.append(thread_id)
                experiment_id, event_id = _judge_thread_context(thread_id)
                if len(self.thread_ids) == 1:
                    decision = JudgeDecision(
                        completion_run_id=event_id,
                        experiment_id=experiment_id,
                        rationale="Research should run next.",
                        action=DispatchResearchAction(action="dispatch_research", prompt="Research the policy."),
                    )
                else:
                    decision = _decision(event_id, experiment_id)
                return {"structured_response": _structured_response(decision)}

        class DisabledResearchExperiments(_FakeExperiments):
            """Reject research dispatches because the role is disabled."""

            async def dispatch_researcher(
                self,
                experiment_id: str,
                prompt: str,
                *,
                action_id: str,
            ) -> None:
                del experiment_id, prompt, action_id
                raise SubagentDisabledError("researcher", "Research is disabled; continue without this step.")

        graph = CorrectingGraph()
        experiments = DisabledResearchExperiments()
        service = JudgeInboxService.from_config(
            graph=graph,  # type: ignore[arg-type]
            experiments=experiments,  # type: ignore[arg-type]
            event_bus=EventBus(),
            max_concurrent=1,
            registry_path=tmp_path / "inbox",
        )

        await service.handle_events(_job_end("run-1"))
        await _wait_for_inbox(service)

        item = service.get("run-1")
        assert item is not None
        assert item.block is None
        assert item.consumed_at is not None
        assert item.correction_attempts == 1
        assert graph.thread_ids == ["judge:experiment-1:run-1:0", "judge:experiment-1:run-1:1"]
        assert experiments.development_dispatches == [
            ("experiment-1", "Continue the evaluation.", None, "judge:run-1:1:0")
        ]

    asyncio.run(scenario())


def test_judge_inbox_requeues_rejected_decision_for_correction(tmp_path: Path) -> None:
    """A domain-rejected action returns to the judge instead of blocking the experiment."""

    async def scenario() -> None:
        invalid = JudgeDecision(
            completion_run_id="run-1",
            experiment_id="experiment-1",
            rationale="The experiment succeeded.",
            action=FinalizeAction(
                action="finalize",
                status=ExperimentStatus.SUCCESS,
            ),
        )
        corrected = JudgeDecision(
            completion_run_id="run-1",
            experiment_id="experiment-1",
            rationale="The missing KPI evidence requires a failed result.",
            action=FinalizeAction(
                action="finalize",
                status=ExperimentStatus.FAIL,
            ),
        )

        class CorrectingGraph(_FakeJudgeGraph):
            def __init__(self) -> None:
                super().__init__()
                self.prompts: list[str] = []

            async def ainvoke(self, inputs: object, config: dict[str, object]) -> dict[str, object]:
                messages = cast(dict[str, list[dict[str, str]]], inputs)["messages"]
                self.prompts.append(messages[0]["content"])
                configurable = cast(dict[str, str], config["configurable"])
                self.thread_ids.append(configurable["thread_id"])
                decision = invalid if len(self.thread_ids) == 1 else corrected
                return {"structured_response": _structured_response(decision)}

        class RejectingExperiments(_FakeExperiments):
            def __init__(self) -> None:
                super().__init__()
                self.finalizations: list[ExperimentStatus] = []

            def finalize(
                self,
                experiment_id: str,
                *,
                status: ExperimentStatus,
                kpis: ExperimentKPIs,
            ) -> None:
                del experiment_id
                if status is ExperimentStatus.SUCCESS and kpis.mean_total_cost is None:
                    raise ExperimentActionRejectedError(
                        "Successful experiments require all evaluation KPIs: mean_total_cost"
                    )
                self.finalizations.append(status)

        graph = CorrectingGraph()
        experiments = RejectingExperiments()
        service = JudgeInboxService.from_config(
            graph=graph,  # type: ignore[arg-type]
            experiments=experiments,  # type: ignore[arg-type]
            event_bus=EventBus(),
            max_concurrent=1,
            registry_path=tmp_path / "inbox",
        )

        await service.handle_events(_job_end("run-1"))
        await _wait_for_inbox(service)

        item = service.get("run-1")
        assert item is not None
        assert item.block is None
        assert item.consumed_at is not None
        assert item.correction_attempts == 1
        assert item.decision_revision == 1
        assert graph.thread_ids == ["judge:experiment-1:run-1:0", "judge:experiment-1:run-1:1"]
        assert "Successful experiments require all evaluation KPIs" in graph.prompts[1]
        assert experiments.finalizations == [ExperimentStatus.FAIL]
        await service.close()

    asyncio.run(scenario())


def test_judge_inbox_maps_nested_finalization_kpis(tmp_path: Path) -> None:
    """Nested structured-output fields become the experiment KPI model."""

    async def scenario() -> None:
        decision = JudgeDecision(
            completion_run_id="run-1",
            experiment_id="experiment-1",
            rationale="The evaluation passed.",
            action=FinalizeAction(
                action="finalize",
                status=ExperimentStatus.SUCCESS,
                kpis=ExperimentKPIs(
                    mean_total_cost=100.0,
                    mean_fill_rate_percentage=98.0,
                    mean_service_level_percentage=97.0,
                    total_cost_std=5.0,
                    cvar_95_total_cost=110.0,
                ),
            ),
        )

        class FinalizingGraph(_FakeJudgeGraph):
            async def ainvoke(self, inputs: object, config: dict[str, object]) -> dict[str, object]:
                del inputs, config
                return {"structured_response": _structured_response(decision)}

        class RecordingExperiments(_FakeExperiments):
            def __init__(self) -> None:
                super().__init__()
                self.finalizations: list[tuple[str, ExperimentStatus, ExperimentKPIs]] = []

            def finalize(
                self,
                experiment_id: str,
                *,
                status: ExperimentStatus,
                kpis: ExperimentKPIs,
            ) -> None:
                self.finalizations.append((experiment_id, status, kpis))

        graph = FinalizingGraph()
        experiments = RecordingExperiments()
        service = JudgeInboxService.from_config(
            graph=graph,  # type: ignore[arg-type]
            experiments=experiments,  # type: ignore[arg-type]
            event_bus=EventBus(),
            max_concurrent=1,
            registry_path=tmp_path / "inbox",
        )

        await service.handle_events(_job_end("run-1"))
        await _wait_for_inbox(service)

        assert experiments.finalizations == [
            (
                "experiment-1",
                ExperimentStatus.SUCCESS,
                ExperimentKPIs(
                    mean_total_cost=100.0,
                    mean_fill_rate_percentage=98.0,
                    mean_service_level_percentage=97.0,
                    total_cost_std=5.0,
                    cvar_95_total_cost=110.0,
                ),
            )
        ]
        await service.close()

    asyncio.run(scenario())


def test_judge_inbox_blocks_after_repeated_rejected_corrections(tmp_path: Path) -> None:
    """Repeated invalid corrections eventually become durable blocked work."""

    async def scenario() -> None:
        class InvalidGraph(_FakeJudgeGraph):
            async def ainvoke(self, inputs: object, config: dict[str, object]) -> dict[str, object]:
                del inputs
                configurable = cast(dict[str, str], config["configurable"])
                thread_id = configurable["thread_id"]
                self.thread_ids.append(thread_id)
                experiment_id, event_id = _judge_thread_context(thread_id)
                decision = JudgeDecision(
                    completion_run_id=event_id,
                    experiment_id=experiment_id,
                    rationale="The incomplete evidence is sufficient for success.",
                    action=FinalizeAction(
                        action="finalize",
                        status=ExperimentStatus.SUCCESS,
                    ),
                )
                return {"structured_response": _structured_response(decision)}

        class AlwaysRejectingExperiments(_FakeExperiments):
            def finalize(self, *args: object, **kwargs: object) -> None:
                raise ExperimentActionRejectedError("Successful experiments require all evaluation KPIs")

        graph = InvalidGraph()
        service = JudgeInboxService.from_config(
            graph=graph,  # type: ignore[arg-type]
            experiments=AlwaysRejectingExperiments(),  # type: ignore[arg-type]
            event_bus=EventBus(),
            max_concurrent=1,
            registry_path=tmp_path / "inbox",
        )

        await service.handle_events(_job_end("run-1"))
        await _wait_for_inbox(service)

        item = service.get("run-1")
        assert item is not None
        assert item.block is not None
        assert item.block.kind == "decision_rejected"
        assert item.correction_attempts == 3
        assert item.decision_revision == 3
        assert len(graph.thread_ids) == 4
        await service.close()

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
