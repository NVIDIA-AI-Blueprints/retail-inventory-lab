# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live steering, Stop and send, and progression that Arena itself interrupts."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from eventbus_test_utils import wait_for_callbacks
from inventory_arena import config as arena_config
from inventory_arena.config import EvaluationConfig
from inventory_arena.services.eventbus import EventBus
from inventory_arena.services.experiments import ExperimentActionRejectedError, ExperimentStatus
from inventory_arena.services.experiments.conversation import format_conversation
from inventory_arena.services.experiments.service import CONVERSATION_MESSAGE_ID_METADATA_KEY, ExperimentService
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import (
    SubagentJob,
    SubagentJobStatus,
    SubagentRunStoppedError,
    SubagentService,
    SubagentServiceClosingError,
    SubagentSteeringCapability,
    SubagentSteeringError,
    SubagentSteeringResult,
    SubagentThreadBusyError,
)
from inventory_arena.services.subagents.events import JobEnd
from inventory_arena.services.subagents.prompts import build_subagent_prompt
from inventory_arena.services.subagents.runner import job_event_payload
from test_evaluation_process_integration import _metric_catalog, _write_runner
from test_experiment_service import (
    _developing,
    _end,
    _experiment_registry,
    _FakeSubagents,
    _latest,
    _receipt,
    _reviewing,
    _roles,
    _service,
)
from test_subagent_service import _JUDGE_URL, _JudgeBackend, _SteerableBackend, _wait_for_job, _wait_until


class _SteerableJudge(_JudgeBackend):
    """Judge backend whose connection advertises steering and accepts messages."""

    def steering_capability(self, thread_id: str) -> SubagentSteeringCapability:
        """Advertise steering on every review session."""
        return SubagentSteeringCapability(supported=True, connection_generation=3)

    async def steer(self, thread_id: str, text: str) -> SubagentSteeringResult:
        """Accept every message into the running review."""
        self.steering_requests.append((thread_id, text))
        return SubagentSteeringResult("injected", None, 3)


@pytest.fixture(autouse=True)
def _use_temporary_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run experiment artifact tests inside their isolated workspace."""
    monkeypatch.chdir(tmp_path)


def _message_ids(service: ExperimentService, experiment_id: str) -> list[str]:
    """Return the conversation's message IDs in order."""
    return [message.id for message in service.get(experiment_id).messages]


def test_steering_records_the_message_once_and_leaves_the_run_going(tmp_path: Path) -> None:
    """The user message keeps the delivery's ID; a repeat returns the same delivery without sending."""

    async def run_test() -> None:
        service, subagents, experiment, developer = await _developing(tmp_path)
        developer.status = SubagentJobStatus.RUNNING
        before = service.get(experiment.id)

        delivery = await service.steer(developer.run_id, content="Use the smaller network.", message_id="steer-1")
        repeated = await service.steer(developer.run_id, content="Use the smaller network.", message_id="steer-1")

        assert delivery == repeated
        assert (delivery.message_id, delivery.outcome) == ("steer-1", "injected")
        assert subagents.steered == [(developer.run_id, "steer-1", "Use the smaller network.")]
        current = service.get(experiment.id)
        message = next(message for message in current.messages if message.id == "steer-1")
        assert (message.author, message.content, message.run_id) == ("user", "Use the smaller network.", None)
        assert message.recipient == "developer"
        assert _message_ids(service, experiment.id).count("steer-1") == 1
        assert (current.status, current.current_run_id) == (before.status, developer.run_id)
        assert developer.status is SubagentJobStatus.RUNNING
        assert _roles(subagents) == ["developer"]
        with pytest.raises(ExperimentActionRejectedError, match="different message"):
            await service.steer(developer.run_id, content="Something else.", message_id="steer-1")

    asyncio.run(run_test())


def test_steering_rejects_runs_that_cannot_accept_it_without_recording(tmp_path: Path) -> None:
    """Evaluations, ended runs, and agents without steering get a reason and no conversation entry."""

    async def run_test() -> None:
        service, subagents, experiment, developer = await _developing(tmp_path)
        await _end(service, developer, SubagentJobStatus.DONE, "Ready.")
        evaluation = _latest(subagents, "evaluator")
        evaluation.status = SubagentJobStatus.RUNNING
        before = _message_ids(service, experiment.id)

        with pytest.raises(SubagentSteeringError, match="evaluator"):
            await service.steer(evaluation.run_id, content="Hurry.", message_id="steer-1")
        with pytest.raises(SubagentSteeringError, match="not running"):
            await service.steer(developer.run_id, content="Too late.", message_id="steer-2")
        evaluation.status = SubagentJobStatus.FAIL
        resumed = await service.dispatch(experiment.id, "developer", message="Keep going.")
        resumed.status = SubagentJobStatus.RUNNING
        subagents.steering_supported = False
        with pytest.raises(SubagentSteeringError, match="does not advertise"):
            await service.steer(resumed.run_id, content="Faster.", message_id="steer-3")
        with pytest.raises(ValueError, match="nonblank"):
            await service.steer(resumed.run_id, content="  ", message_id="steer-4")
        with pytest.raises(KeyError):
            await service.steer("subagent-run-missing", content="Hello.", message_id="steer-5")
        standalone = SubagentJob(subagent="developer", status=SubagentJobStatus.RUNNING, prompt="Standalone work.")
        subagents.jobs[standalone.run_id] = standalone
        with pytest.raises(ExperimentActionRejectedError, match="not linked to an experiment"):
            await service.steer(standalone.run_id, content="Hello.", message_id="steer-6")

        ids = _message_ids(service, experiment.id)
        assert not {"steer-1", "steer-2", "steer-3", "steer-4"} & set(ids)
        assert set(before) <= set(ids)
        assert subagents.steered == []

    asyncio.run(run_test())


def test_stop_and_send_resumes_the_developer_thread_with_the_message(tmp_path: Path) -> None:
    """The developer is superseded, resumed with the message once, and its stop never blocks."""

    async def run_test() -> None:
        service, subagents, experiment, developer = await _developing(tmp_path)
        developer.status = SubagentJobStatus.RUNNING

        resumed = await service.stop_and_send(
            developer.run_id, content="Stop tuning and export the bundle.", message_id="send-1",
        )

        assert developer.status is SubagentJobStatus.CANCELLED
        assert developer.superseded
        assert subagents.superseded_threads == [("developer", developer.thread_id)]
        assert resumed.experiment_role == "developer"
        assert resumed.thread_id == developer.thread_id
        assert resumed.messages[-1].id == "send-1"
        assert resumed.messages[-1].content == "Stop tuning and export the bundle."
        assert resumed.launch_metadata[CONVERSATION_MESSAGE_ID_METADATA_KEY] == "send-1"
        current = service.get(experiment.id)
        assert (current.status, current.current_run_id, current.block) == (
            ExperimentStatus.DEVELOP, resumed.run_id, None,
        )
        assert _message_ids(service, experiment.id).count("send-1") == 1

        await _end(service, developer, SubagentJobStatus.CANCELLED)
        assert service.get(experiment.id).block is None
        assert _roles(subagents) == ["developer", "developer"]
        assert await service.stop_and_send(
            developer.run_id, content="Stop tuning and export the bundle.", message_id="send-1",
        ) == resumed
        assert _roles(subagents) == ["developer", "developer"]

    asyncio.run(run_test())


def test_stop_and_send_replaces_a_review_without_using_the_automatic_rerun(tmp_path: Path) -> None:
    """A judge that has not acted is replaced by a new review that receives the message."""

    async def run_test() -> None:
        service, subagents, experiment, judge = await _reviewing(tmp_path)
        judge.status = SubagentJobStatus.RUNNING

        review = await service.stop_and_send(
            judge.run_id, content="Also compare the seeds in the report.", message_id="send-judge",
        )

        assert judge.superseded and judge.status is SubagentJobStatus.CANCELLED
        assert review.experiment_role == "judge"
        assert review.run_id != judge.run_id
        assert review.launch_metadata[CONVERSATION_MESSAGE_ID_METADATA_KEY] == "send-judge"
        assert review.messages[-1].id == "send-judge"
        current = service.get(experiment.id)
        assert (current.status, current.current_run_id, current.judge_reruns) == (
            ExperimentStatus.JUDGE, review.run_id, 0,
        )

        await _end(service, judge, SubagentJobStatus.CANCELLED)
        assert _roles(subagents).count("judge") == 2
        assert service.get(experiment.id).block is None

        # The replacement still has its automatic rerun when it ends without acting.
        await _end(service, review, SubagentJobStatus.DONE, "No decision.")
        rerun = _latest(subagents, "judge")
        assert rerun.run_id not in {judge.run_id, review.run_id}
        assert service.get(experiment.id).judge_reruns == 1

    asyncio.run(run_test())


def test_stop_and_send_rejects_evaluations_acted_reviews_and_ended_runs(tmp_path: Path) -> None:
    """Runs that cannot receive a message, or must not be replaced, are left alone."""

    async def run_test() -> None:
        service, subagents, experiment, developer = await _developing(tmp_path)
        await _end(service, developer, SubagentJobStatus.DONE, "Ready.")
        evaluation = _latest(subagents, "evaluator")
        evaluation.status = SubagentJobStatus.RUNNING

        with pytest.raises(ExperimentActionRejectedError, match="evaluation process cannot receive messages"):
            await service.stop_and_send(evaluation.run_id, content="Stop.", message_id="send-1")
        with pytest.raises(ExperimentActionRejectedError, match="not running"):
            await service.stop_and_send(developer.run_id, content="Too late.", message_id="send-2")
        assert evaluation.status is SubagentJobStatus.RUNNING

        await _end(service, evaluation, SubagentJobStatus.DONE, _receipt(service, experiment.id))
        judge = _latest(subagents, "judge")
        judge.status = SubagentJobStatus.RUNNING
        await service.block(experiment.id, "The cluster credentials expired.", actor_run_id=judge.run_id)

        with pytest.raises(ExperimentActionRejectedError, match="already applied block_experiment"):
            await service.stop_and_send(judge.run_id, content="Look again.", message_id="send-3")
        assert judge.status is SubagentJobStatus.RUNNING
        assert subagents.stopped_threads == []
        ids = _message_ids(service, experiment.id)
        assert not {"send-1", "send-2", "send-3"} & set(ids)

    asyncio.run(run_test())


def test_stop_and_send_blocks_the_stage_when_the_new_run_cannot_start(tmp_path: Path) -> None:
    """The stopped run never advances the stage, so a failed replacement leaves a retry."""

    async def run_test() -> None:
        service, subagents, experiment, developer = await _developing(tmp_path)
        developer.status = SubagentJobStatus.RUNNING
        subagents.failing_subagents.add("developer")

        with pytest.raises(RuntimeError, match="developer backend unavailable"):
            await service.stop_and_send(developer.run_id, content="Export now.", message_id="send-1")

        current = service.get(experiment.id)
        assert developer.superseded
        assert current.block is not None
        assert (current.block.stage, current.block.retry_role) == (ExperimentStatus.DEVELOP, "developer")
        assert "could not start" in current.block.reason
        assert _message_ids(service, experiment.id).count("send-1") == 1
        subagents.failing_subagents.clear()

        resumed = await service.retry(experiment.id)

        assert resumed.messages[-1].id == "send-1"
        assert service.get(experiment.id).block is None

    asyncio.run(run_test())


@pytest.mark.parametrize("action", ["develop", "cancel", "pause", "finish", "delete"])
def test_reviews_still_starting_are_stopped_by_run(tmp_path: Path, action: str) -> None:
    """A review whose session has no thread yet is stopped as superseded by its run ID."""

    async def run_test() -> None:
        service, subagents, experiment, judge = await _reviewing(tmp_path)
        judge.thread_id = None

        if action == "develop":
            await service.dispatch(experiment.id, "developer", message="Rework the policy.")
        elif action == "cancel":
            await service.cancel(experiment.id, reason="Out of budget.")
        elif action == "pause":
            await service.pause(experiment.id)
        elif action == "finish":
            await service.finish(experiment.id)
        else:
            await service.delete(experiment.id)

        assert subagents.stopped_runs == [judge.run_id]
        assert judge.status is SubagentJobStatus.CANCELLED
        assert judge.superseded

    asyncio.run(run_test())


def test_a_judges_own_cancel_never_stops_its_run(tmp_path: Path) -> None:
    """The acting review keeps running while the rest of the experiment's work stops."""

    async def run_test() -> None:
        service, subagents, experiment, judge = await _reviewing(tmp_path)
        judge.thread_id = None

        await service.cancel(experiment.id, reason="The policy reads hidden seeds.", actor_run_id=judge.run_id)

        assert judge.status is SubagentJobStatus.PENDING
        assert subagents.stopped_runs == []
        assert service.get(experiment.id).status is ExperimentStatus.FAIL

    asyncio.run(run_test())


@pytest.mark.parametrize(
    ("stage", "error"),
    [
        ("evaluate", SubagentServiceClosingError("Arena is shutting down.")),
        ("review", SubagentServiceClosingError("Arena is shutting down.")),
        ("review", SubagentRunStoppedError("The review was stopped before its session started.")),
        ("send-back", SubagentServiceClosingError("Arena is shutting down.")),
    ],
)
def test_shutdown_and_superseded_dispatches_leave_the_stage_for_the_startup_scan(
    tmp_path: Path, stage: str, error: BaseException,
) -> None:
    """Automatic steps that Arena itself interrupts never block; the next startup scan continues them."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        registry = _experiment_registry(tmp_path / "experiments")
        service, _, experiment, developer = await _developing(tmp_path, subagents=subagents, registry=registry)
        role = {"evaluate": "evaluator", "review": "judge", "send-back": "developer"}[stage]
        if stage == "evaluate":
            subagents.dispatch_errors[role] = error
            ended = developer
            await _end(service, developer, SubagentJobStatus.DONE, "Ready.")
        else:
            await _end(service, developer, SubagentJobStatus.DONE, "Ready.")
            ended = _latest(subagents, "evaluator")
            subagents.dispatch_errors[role] = error
            if stage == "review":
                await _end(service, ended, SubagentJobStatus.DONE, _receipt(service, experiment.id))
            else:
                await _end(service, ended, SubagentJobStatus.FAIL, "Crash.")

        current = service.get(experiment.id)
        assert current.block is None
        assert current.current_run_id == ended.run_id
        assert role not in _roles(subagents)[2 if stage != "evaluate" else 1:]
        subagents.dispatch_errors.clear()

        restarted = _service(tmp_path, subagents=subagents, registry=registry, progression=True)
        await asyncio.gather(*restarted.scan())

        assert _latest(subagents, role).run_id == restarted.get(experiment.id).current_run_id
        assert restarted.get(experiment.id).block is None

    asyncio.run(run_test())


def test_a_failure_after_progression_stops_does_not_block(tmp_path: Path) -> None:
    """Once shutdown stops progression, an automatic step that fails leaves no block."""

    async def run_test() -> None:
        subagents = _FakeSubagents()
        service, _, experiment, developer = await _developing(tmp_path, subagents=subagents)

        class StoppingError(RuntimeError):
            """A backend failure that shutdown caused."""

        original = subagents.dispatch

        async def stop_then_fail(subagent_name: str, *args: object, **kwargs: object) -> SubagentJob:
            if subagent_name == "evaluator":
                service.stop_progression()
                raise StoppingError("The backend closed.")
            return await original(subagent_name, *args, **kwargs)  # type: ignore[arg-type]

        subagents.dispatch = stop_then_fail  # type: ignore[method-assign]
        await _end(service, developer, SubagentJobStatus.DONE, "Ready.")

        current = service.get(experiment.id)
        assert current.block is None
        assert current.current_run_id == developer.run_id

    asyncio.run(run_test())


def test_a_review_retry_stopped_before_its_session_starts_is_rejected(tmp_path: Path) -> None:
    """A manual retry whose new review was superseded reports it instead of failing obscurely."""

    async def run_test() -> None:
        service, subagents, experiment, judge = await _reviewing(tmp_path)
        await _end(service, judge, SubagentJobStatus.FAIL, "The adapter crashed.")
        subagents.dispatch_errors["judge"] = SubagentRunStoppedError("Stopped before its session started.")

        with pytest.raises(ExperimentActionRejectedError, match="stopped before its session started"):
            await service.retry(experiment.id)

        assert service.get(experiment.id).block is not None

    asyncio.run(run_test())


@pytest.mark.parametrize("role", ["developer", "judge"])
def test_a_cancelled_stop_and_send_still_blocks_the_stage(tmp_path: Path, role: str) -> None:
    """A request abandoned after the run was stopped leaves a retry instead of a stage with nothing running."""

    async def run_test() -> None:
        if role == "developer":
            service, subagents, experiment, run = await _developing(tmp_path)
        else:
            service, subagents, experiment, run = await _reviewing(tmp_path)
        run.status = SubagentJobStatus.RUNNING
        subagents.dispatch_errors[role] = asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            await service.stop_and_send(run.run_id, content="Change course.", message_id="send-1")

        assert run.superseded
        block = service.get(experiment.id).block
        assert block is not None
        assert block.retry_role == role
        assert "cancelled" in block.reason

    asyncio.run(run_test())


def test_messages_sent_to_one_role_are_labelled_for_the_other(tmp_path: Path) -> None:
    """Steering and Stop and send record their recipient, which other roles' prompts show."""

    async def run_test() -> None:
        service, subagents, experiment, judge = await _reviewing(tmp_path)
        judge.status = SubagentJobStatus.RUNNING

        await service.steer(judge.run_id, content="The missing plot is acceptable.", message_id="to-judge")
        resumed = await service.dispatch(
            experiment.id, "developer", message="Remove the seed lookup.", actor_run_id=judge.run_id,
        )

        sent = next(message for message in resumed.messages if message.id == "to-judge")
        assert (sent.author, sent.recipient) == ("user", "judge")
        transcript = format_conversation(resumed.messages)
        assert "user (to judge):\nThe missing plot is acceptable." in transcript
        assert "user:\nThe missing plot is acceptable." not in transcript
        resumed.status = SubagentJobStatus.RUNNING
        replacement = await service.stop_and_send(resumed.run_id, content="Export now.", message_id="send-1")
        assert next(message for message in replacement.messages if message.id == "send-1").recipient == "developer"
        assert _roles(subagents)[-1] == "developer"

    asyncio.run(run_test())


# Real SubagentService: races and adapters that answer steering unexpectedly.


def _real_services(
    tmp_path: Path, backends: dict[str, object], *, event_bus: EventBus | None = None, **options: object,
) -> tuple[ExperimentService, SubagentService]:
    """Wire the real experiment and subagent services around fake agent backends."""
    subagents = SubagentService(
        backends=backends,  # type: ignore[arg-type]
        registry=Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda job: job.run_id),
        workspace_root=tmp_path,
        event_bus=event_bus,
        **options,  # type: ignore[arg-type]
    )
    experiments = ExperimentService(
        registry=_experiment_registry(tmp_path / "experiments"),
        repo_root=tmp_path,
        subagents=subagents,
        event_bus=event_bus,
        metric_catalog=_metric_catalog(),
    )
    return experiments, subagents


def test_a_message_recorded_before_the_run_ended_is_reported_as_saved(tmp_path: Path) -> None:
    """A run that ends while a message waits for delivery rejects it, saying it reaches the next run once."""

    async def run_test() -> None:
        backend = _SteerableBackend()
        backend.steer_gate = asyncio.Event()
        experiments, subagents = _real_services(tmp_path, {"developer": backend})
        experiment = experiments.create(name="Race", slug="race")
        developer = await experiments.dispatch(experiment.id, "developer", message="Develop the policy.")
        await backend.status_checked.wait()
        await _wait_until(lambda: subagents.steering_status(developer.run_id).supported)
        try:
            first = asyncio.create_task(experiments.steer(developer.run_id, content="First", message_id="m-1"))
            await backend.steer_started.wait()
            second = asyncio.create_task(experiments.steer(developer.run_id, content="Second", message_id="m-2"))
            await _wait_until(lambda: "m-2" in _message_ids(experiments, experiment.id))
            backend.finish_prompt.set()
            await _wait_for_job(subagents, developer.run_id)
            backend.steer_gate.set()

            assert (await first).outcome == "injected"
            with pytest.raises(SubagentSteeringError, match="added to the experiment conversation"):
                await second
            with pytest.raises(SubagentSteeringError, match="added to the experiment conversation"):
                await experiments.steer(developer.run_id, content="Second", message_id="m-2")

            assert _message_ids(experiments, experiment.id).count("m-2") == 1
            following = await experiments.dispatch(experiment.id, "developer", message="Keep going.")
            assert [message.id for message in following.messages].count("m-2") == 1
            await _wait_for_job(subagents, following.run_id)
        finally:
            backend.finish_prompt.set()
            backend.steer_gate.set()
            await subagents.stop_all()

    asyncio.run(run_test())


@pytest.mark.parametrize("mode", ["steer", "stop_and_send"])
def test_a_message_to_the_judge_reaches_the_resumed_developer_labelled(
    tmp_path: Path, mode: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The developer sees that a user message was sent to the judge, not to it."""
    monkeypatch.setattr(arena_config, "AGENT_ROOT", tmp_path / "agent-root")
    runner = _write_runner(tmp_path, "eval_runner.py", "sum(numbers)")

    async def run_test() -> None:
        developer = _SteerableBackend()
        judge = _SteerableJudge()
        experiments, subagents = _real_services(
            tmp_path, {"developer": developer, "judge": judge},
            evaluation_config=EvaluationConfig(runner=runner), judge_mcp_url=_JUDGE_URL,
        )
        experiments.start_progression()
        experiment = experiments.create(name="Recipient", slug="recipient")
        assert experiment.run_dir_path is not None and experiment.report_md_path is not None
        bundle = experiments.artifact_path(experiment.run_dir_path / "policy-bundle")
        bundle.mkdir()
        (bundle / "candidate.txt").write_text("1 2 3\n", encoding="utf-8")
        experiments.artifact_path(experiment.report_md_path).write_text("# Report\n", encoding="utf-8")
        try:
            first = await experiments.dispatch(experiment.id, "developer", message="Develop the policy.")
            await developer.status_checked.wait()
            developer.finish_prompt.set()
            await _wait_for_job(subagents, first.run_id)
            await experiments.handle_events(JobEnd(job_event_payload(subagents.get_job(first.run_id))))
            evaluation_id = experiments.get(experiment.id).current_run_id
            assert evaluation_id is not None
            await _wait_until(lambda: subagents.get_job(evaluation_id).finished_at is not None)
            await experiments.handle_events(JobEnd(job_event_payload(subagents.get_job(evaluation_id))))
            review_id = experiments.get(experiment.id).current_run_id
            assert review_id is not None
            await judge.status_checked.wait()

            to_judge = "Only review integrity; the missing plot is acceptable."
            if mode == "steer":
                delivery = await experiments.steer(review_id, content=to_judge, message_id="to-judge")
                assert delivery.outcome == "injected"
                acting = review_id
            else:
                acting = (await experiments.stop_and_send(review_id, content=to_judge, message_id="to-judge")).run_id
                await _wait_until(lambda: subagents.get_job(acting).status is SubagentJobStatus.RUNNING)

            resumed = await experiments.dispatch(
                experiment.id, "developer", message="Remove the seed lookup and re-export.", actor_run_id=acting,
            )

            assert resumed.thread_id == first.thread_id
            prompt = build_subagent_prompt(resumed)
            assert f"user (to judge):\n{to_judge}" in prompt
            assert f"user:\n{to_judge}" not in prompt
        finally:
            developer.finish_prompt.set()
            judge.finish_prompt.set()
            await subagents.stop_all()

    asyncio.run(run_test())


def test_an_agent_that_starts_its_own_turn_for_steering_blocks_development(tmp_path: Path) -> None:
    """Through the event bus, an unowned turn blocks Develop, refuses resume, and clears when the thread stops."""

    async def run_test() -> None:
        bus = EventBus()
        backend = _SteerableBackend()
        backend.results = [SubagentSteeringResult("startedNewTurn", "The agent started a new turn.", 7)]
        experiments, subagents = _real_services(tmp_path, {"developer": backend}, event_bus=bus)
        experiments.start_progression()
        experiment = experiments.create(name="Old adapter", slug="old-adapter")
        try:
            developer = await experiments.dispatch(experiment.id, "developer", message="Develop the policy.")
            await backend.status_checked.wait()
            await _wait_until(lambda: subagents.steering_status(developer.run_id).supported)

            delivery = await experiments.steer(developer.run_id, content="Also retrain.", message_id="steer-1")
            assert delivery.outcome == "startedNewTurn"
            await _wait_until(lambda: experiments.get(experiment.id).block is not None)
            backend.finish_prompt.set()
            await _wait_for_job(subagents, developer.run_id)
            await wait_for_callbacks(bus)

            current = experiments.get(experiment.id)
            assert current.status is ExperimentStatus.DEVELOP
            assert current.block is not None and current.block.retry_role == "developer"
            assert "started a turn of its own" in current.block.reason
            assert [job.experiment_role for job in subagents.list_jobs()] == ["developer"]
            with pytest.raises(SubagentThreadBusyError):
                await experiments.retry(experiment.id)
            assert experiments.get(experiment.id).block == current.block

            assert developer.thread_id is not None
            await subagents.stop_thread("developer", developer.thread_id)
            resumed = await experiments.retry(experiment.id)
            assert resumed.thread_id == developer.thread_id
            assert "steer-1" not in [message.id for message in resumed.messages]
            await _wait_for_job(subagents, resumed.run_id)
        finally:
            backend.finish_prompt.set()
            await experiments.stop_all()
            await subagents.stop_all()

    asyncio.run(run_test())
