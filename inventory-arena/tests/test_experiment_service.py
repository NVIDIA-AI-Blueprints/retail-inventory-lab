# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for experiment records and the stage pipeline that moves them."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from pydantic import ValidationError

from eventbus_test_utils import wait_for_callbacks
from inventory_arena.services.eventbus import EventBus
from inventory_arena.services.experiments import (
    STAGES,
    Experiment,
    ExperimentService,
    ExperimentStatus,
)
from inventory_arena.services.experiments.errors import (
    ExperimentActionRejectedError,
    ExperimentNotFoundError,
    ExperimentParentRequiredError,
    ExperimentServiceUnavailableError,
)
from inventory_arena.services.experiments.events import (
    ExperimentBlocked,
    ExperimentResultsChanged,
    ExperimentStatusChanged,
    ExperimentUpdated,
)
from inventory_arena.services.experiments.service import RETURN_LIMIT
from inventory_arena.services.sandbox.errors import SandboxUnavailable
from inventory_arena.services.subagents import SubagentJob, SubagentJobStatus
from inventory_arena.services.subagents.errors import SubagentNotConnectedError
from inventory_arena.services.subagents.events import JobEnd
from inventory_arena.services.subagents.models import SteeringResult, SteeringStatus
from pipeline_test_utils import FakeSubagents, build_service, end_run, reach_judge

DEVELOP, EVALUATE, JUDGE = ExperimentStatus.DEVELOP, ExperimentStatus.EVALUATE, ExperimentStatus.JUDGE
SUCCESS, FAIL, DRAFT = ExperimentStatus.SUCCESS, ExperimentStatus.FAIL, ExperimentStatus.DRAFT


@pytest.fixture(autouse=True)
def _use_temporary_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run experiment artifact tests inside their isolated workspace."""
    monkeypatch.chdir(tmp_path)


def _pipeline(tmp_path: Path, event_bus: EventBus | None = None) -> tuple[FakeSubagents, ExperimentService, str]:
    """Build a progressing service with one draft experiment."""
    subagents = FakeSubagents(tmp_path)
    service = build_service(tmp_path, subagents, event_bus=event_bus)
    experiment = service.create(name="Policy search", slug="policy-search")
    return subagents, service, experiment.id


def _stop_arena_during_dispatch(service: ExperimentService, subagents: FakeSubagents) -> None:
    """Make the next dispatch fail the way it does once Arena has begun shutting down."""

    def dispatch(*_args: object, **_kwargs: object) -> None:
        service.stop_progression()
        raise SubagentNotConnectedError("Arena is shutting down.")

    subagents.dispatch = dispatch  # type: ignore[method-assign]


async def _restart(tmp_path: Path, subagents: FakeSubagents) -> ExperimentService:
    """Start a new service over the same records and wait for its startup scan."""
    del subagents.dispatch
    restarted = build_service(tmp_path, subagents)
    restarted.scan()
    await asyncio.gather(*restarted._tasks)
    return restarted


## RECORDS


def test_statuses_follow_the_stage_table(tmp_path: Path) -> None:
    """Columns are ordered by the stage table, with Judge between Evaluate and Success."""
    statuses = build_service(tmp_path).list_statuses()

    assert [detail.status for detail in statuses] == [DRAFT, DEVELOP, EVALUATE, JUDGE, SUCCESS, FAIL]
    assert [detail.label for detail in statuses][3] == "Judge"
    assert [detail.status for detail in statuses if detail.terminal] == [SUCCESS, FAIL]
    assert [detail.status for detail in statuses if detail.follow_up == "judge"] == [SUCCESS, FAIL]
    assert {stage.subagent for stage in STAGES.values()} == {None, "developer", "evaluator", "judge"}


def test_service_creates_standard_artifacts(tmp_path: Path) -> None:
    """Creation materializes and persists the standard experiment artifacts."""
    service = build_service(tmp_path)
    created = service.create(name="Policy search", slug="policy-search")

    assert created.src_dir_path == Path("src") / "policy-search"
    assert created.plan_md_path == Path("plans") / "policy-search.md"
    assert created.run_dir_path == Path("runs") / "policy-search"
    assert created.report_md_path == Path("src") / "policy-search" / "README.md"
    assert created.src_dir_path.is_dir() and created.run_dir_path.is_dir()
    assert created.plan_md_path.is_file() and created.report_md_path.is_file()
    assert service.get(created.id) == created
    assert (created.current_run_id, created.block, created.returns, created.reruns) == (None, None, 0, 0)


def test_child_experiment_requires_existing_parent(tmp_path: Path) -> None:
    """Only the first experiment may omit a parent."""
    service = build_service(tmp_path)

    with pytest.raises(KeyError, match="missing-parent"):
        service.create(name="Child", slug="child", parent_id="missing-parent")
    parent = service.create(name="Parent", slug="parent")
    with pytest.raises(ExperimentParentRequiredError, match="required after the first"):
        service.create(name="Root sibling", slug="root-sibling")
    assert service.create(name="Child", slug="child", parent_id=parent.id).parent_id == parent.id


@pytest.mark.parametrize("slug", ["", ".", "..", "nested/experiment"])
def test_service_rejects_invalid_slugs(tmp_path: Path, slug: str) -> None:
    """Experiment slugs must stay within the standard artifact directories."""
    with pytest.raises(ValueError, match="one non-empty relative path segment"):
        build_service(tmp_path).create(name="Invalid", slug=slug)


def test_service_rejects_slug_with_existing_artifact_path(tmp_path: Path) -> None:
    """An existing standard artifact path means the slug is already in use."""
    (tmp_path / "runs" / "baseline").mkdir(parents=True)
    service = build_service(tmp_path)

    with pytest.raises(FileExistsError, match="slug 'baseline' is not unique"):
        service.create(name="Baseline", slug="baseline")
    assert service.list_all() == []
    assert not (tmp_path / "src" / "baseline").exists()


def test_service_updates_metadata_and_plan(tmp_path: Path) -> None:
    """Editable metadata and plans persist, keep lineage acyclic, and tolerate replay."""

    async def run_test() -> None:
        event_bus = EventBus()
        service = build_service(tmp_path, event_bus=event_bus)
        root = service.create(name="Root", slug="root")
        child = service.create(name="Child", slug="child", parent_id=root.id)
        sibling = service.create(name="Sibling", slug="sibling", parent_id=root.id)
        update_event = event_bus.wait_for(ExperimentUpdated)

        updated = service.update(child.id, name="Renamed", parent_id=sibling.id)

        assert (updated.name, updated.parent_id) == ("Renamed", sibling.id)
        assert (await update_event).payload["id"] == child.id
        assert service.update(child.id, name="Renamed") == updated
        with pytest.raises(ValueError, match="at least one experiment field"):
            service.update(child.id)
        with pytest.raises(ValueError, match="cannot be its own ancestor"):
            service.update(root.id, parent_id=child.id)

    asyncio.run(run_test())


def test_delete_removes_only_an_idle_record(tmp_path: Path) -> None:
    """Deleting keeps artifacts and cannot orphan a live run."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        _experiment, job = await service.move(experiment_id, DEVELOP)
        assert job is not None

        with pytest.raises(ExperimentActionRejectedError, match=job.run_id):
            service.delete(experiment_id)
        await end_run(service, job)
        await end_run(service, subagents.latest("evaluator"), SubagentJobStatus.FAIL)
        await service.move(experiment_id, DRAFT)

        deleted = service.delete(experiment_id)
        with pytest.raises(ExperimentNotFoundError):
            service.get(experiment_id)
        assert deleted.run_dir_path.exists()

    asyncio.run(run_test())


@pytest.mark.parametrize("value", [True, "1.2", None, float("nan"), float("inf"), -float("inf")])
def test_metric_model_rejects_non_json_numbers(value: object) -> None:
    """Experiment metrics accept only finite JSON numbers."""
    with pytest.raises(ValidationError, match="finite JSON numbers"):
        Experiment(name="Invalid", metrics={"reward": value})


## STAGE PIPELINE


def test_one_developer_move_runs_every_stage_and_the_judge_finishes_it(tmp_path: Path) -> None:
    """Develop, Evaluate, and Judge advance without further moves; the judge's move finishes."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        experiment, developer = await service.move(experiment_id, DEVELOP, message="Train it.")

        assert developer is not None and experiment.current_run_id == developer.run_id
        assert experiment.status is DEVELOP
        root = tmp_path.resolve()
        assert developer.launch_metadata["run_dir"] == (root / "runs" / "policy-search").as_posix()
        assert developer.launch_metadata["experiment_stage"] == "DEVELOP"
        assert developer.launch_metadata["project_root"] == root.as_posix()
        assert [message.content for message in developer.messages] == ["Train it."]

        await end_run(service, developer, response="The policy is ready.")
        evaluator = subagents.latest("evaluator")
        assert service.get(experiment_id).status is EVALUATE
        assert service.get(experiment_id).current_run_id == evaluator.run_id

        await end_run(service, evaluator, response='{"metrics": {"score": 9}}', metrics={"score": 9, "extra": 1})
        judged = service.get(experiment_id)
        judge = subagents.latest("judge")
        assert (judged.status, judged.metrics, judged.current_run_id) == (JUDGE, {"score": 9}, judge.run_id)
        assert judged.evaluation is not None
        assert judge.launch_metadata["evaluation_result_path"] == (
            root / judged.evaluation.response_path
        ).as_posix()

        finished, job = await service.move(
            experiment_id, SUCCESS, message="Integrity checks pass.", actor_run_id=judge.run_id,
        )
        assert job is None
        assert (finished.status, finished.metrics, finished.current_run_id) == (SUCCESS, {"score": 9}, None)
        assert judge.run_id not in subagents.stopped
        await end_run(service, judge, response="Finished as successful.")
        assert service.get(experiment_id).status is SUCCESS
        assert [(message.author, message.content) for message in service.get_messages(experiment_id)][-2:] == [
            ("judge", "Integrity checks pass."), ("judge", "Finished as successful."),
        ]

    asyncio.run(run_test())


def test_developer_failure_blocks_and_moving_into_its_stage_retries(tmp_path: Path) -> None:
    """A failed developer run blocks Develop; moving into Develop clears the block and retries."""

    async def run_test() -> None:
        _subagents, service, experiment_id = _pipeline(tmp_path)
        _experiment, developer = await service.move(experiment_id, DEVELOP)

        await end_run(service, developer, SubagentJobStatus.FAIL, "Model quota exceeded.")

        blocked = service.get(experiment_id)
        assert blocked.status is DEVELOP and blocked.current_run_id is None
        assert blocked.block is not None and blocked.block.stage is DEVELOP
        assert "ended with status FAIL" in blocked.block.reason
        assert service.get_messages(experiment_id)[-1].author == "arena"

        retried, retry = await service.move(experiment_id, DEVELOP, message="Try again.")
        assert retry is not None and retry.run_id != developer.run_id
        assert retried.block is None and retried.current_run_id == retry.run_id

    asyncio.run(run_test())


def test_evaluation_failures_and_judge_returns_share_one_limit(tmp_path: Path) -> None:
    """Automatic returns to Develop count together; the next one fails the experiment."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        judge = await reach_judge(service, subagents, experiment_id)
        await service.move(
            experiment_id, DEVELOP, message="Restore the original cost function.", actor_run_id=judge.run_id,
        )
        assert service.get(experiment_id).returns == 1
        assert service.get(experiment_id).metrics == {}

        for returns in range(2, RETURN_LIMIT + 1):
            await end_run(service, subagents.latest("developer"))
            await end_run(service, subagents.latest("evaluator"), SubagentJobStatus.FAIL, "exit 1")
            returned = service.get(experiment_id)
            assert (returned.status, returned.returns) == (DEVELOP, returns)
            assert subagents.latest("developer").messages[-1].author == "arena"

        await end_run(service, subagents.latest("developer"))
        await end_run(service, subagents.latest("evaluator"), SubagentJobStatus.FAIL, "exit 1")

        failed = service.get(experiment_id)
        assert (failed.status, failed.returns, failed.current_run_id) == (FAIL, RETURN_LIMIT, None)
        assert "automatic returns" in service.get_messages(experiment_id)[-1].content

    asyncio.run(run_test())


@pytest.mark.parametrize(
    ("metrics", "reason"),
    [({}, "missing configured metrics: score"), ({"score": -1}, "must be >= 0"), (None, "requires metrics")],
)
def test_rejected_evaluation_results_return_to_develop(
    tmp_path: Path, metrics: dict[str, float] | None, reason: str,
) -> None:
    """Catalog validation failures count as evaluation failures and record no metrics."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        await service.move(experiment_id, EVALUATE)

        await end_run(service, subagents.latest("evaluator"), metrics=metrics)

        returned = service.get(experiment_id)
        assert (returned.status, returned.returns, returned.metrics, returned.evaluation) == (DEVELOP, 1, {}, None)
        assert reason in subagents.latest("developer").messages[-1].content

    asyncio.run(run_test())


def test_judge_that_does_not_move_is_rerun_once_then_blocked(tmp_path: Path) -> None:
    """A judge run that ends without acting is repeated once per experiment run."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        first = await reach_judge(service, subagents, experiment_id)

        await end_run(service, first, response="I reviewed the files.")
        second = subagents.latest("judge")
        assert second.run_id != first.run_id
        assert service.get(experiment_id).reruns == 1

        await end_run(service, second, response="Still reviewing.")
        blocked = service.get(experiment_id)
        assert blocked.status is JUDGE and blocked.block is not None and blocked.current_run_id is None
        assert subagents.latest("judge").run_id == second.run_id

        await service.move(experiment_id, DRAFT)
        reset = service.get(experiment_id)
        assert (reset.reruns, reset.returns, reset.block) == (0, 0, None)
        assert (reset.metrics, reset.evaluation) == ({}, None)

    asyncio.run(run_test())


def test_a_judge_rerun_interrupted_by_shutdown_is_started_by_the_startup_scan(tmp_path: Path) -> None:
    """The rerun is saved with its note and count but no run; the next startup starts it."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        first = await reach_judge(service, subagents, experiment_id)
        _stop_arena_during_dispatch(service, subagents)

        await end_run(service, first, response="I reviewed the files.")
        interrupted = service.get(experiment_id)
        assert (interrupted.status, interrupted.current_run_id, interrupted.block) == (JUDGE, None, None)
        assert interrupted.reruns == 1

        restarted = await _restart(tmp_path, subagents)
        rerun = restarted.get(experiment_id)
        assert (rerun.block, rerun.reruns) == (None, 1)
        assert rerun.current_run_id == subagents.latest("judge").run_id != first.run_id
        notes = [message.content for message in restarted.get_messages(experiment_id)]
        assert sum("so Arena started it again" in note for note in notes) == 1

    asyncio.run(run_test())


@pytest.mark.parametrize("judge_sends_back", [False, True])
def test_a_move_interrupted_by_shutdown_is_started_by_the_startup_scan(
    tmp_path: Path, judge_sends_back: bool,
) -> None:
    """The target stage is saved with its counters and notes but no run; blocked stages stay blocked."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        judge = await reach_judge(service, subagents, experiment_id)
        other = service.create(name="Other", slug="other", parent_id=experiment_id).id
        subagents.start_errors["developer"] = ValueError("thread is busy")
        await service.move(other, DEVELOP)
        del subagents.start_errors["developer"]
        _stop_arena_during_dispatch(service, subagents)

        actor_run_id = judge.run_id if judge_sends_back else None
        moved, job = await service.move(experiment_id, DEVELOP, message="Restore the costs.", actor_run_id=actor_run_id)
        assert job is None
        assert (moved.status, moved.current_run_id, moved.block, moved.returns) == (
            DEVELOP, None, None, int(judge_sends_back),
        )

        restarted = await _restart(tmp_path, subagents)
        developer = subagents.latest("developer")
        resumed = restarted.get(experiment_id)
        assert (resumed.current_run_id, resumed.returns) == (developer.run_id, int(judge_sends_back))
        assert "Restore the costs." in [message.content for message in developer.messages]
        notes = [message.content for message in restarted.get_messages(experiment_id)]
        assert sum("automatic return" in note for note in notes) == int(judge_sends_back)
        assert restarted.get(other).block is not None
        assert [job.launch_metadata["experiment_id"] for job in subagents.jobs.values()].count(other) == 0

    asyncio.run(run_test())


def test_a_stopped_current_run_blocks_its_stage(tmp_path: Path) -> None:
    """Stopping the current run outside a move blocks its stage instead of applying the failure rule."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        await service.move(experiment_id, EVALUATE)
        evaluator = subagents.latest("evaluator")

        await end_run(service, evaluator, SubagentJobStatus.CANCELLED, "Cancelled by user.")

        blocked = service.get(experiment_id)
        assert (blocked.status, blocked.returns, blocked.current_run_id) == (EVALUATE, 0, None)
        assert blocked.block is not None
        assert blocked.block.reason == f"The evaluator run {evaluator.run_id} was stopped."

    asyncio.run(run_test())


@pytest.mark.parametrize(("column", "subagent"), [(DEVELOP, "developer"), (EVALUATE, "evaluator"), (JUDGE, "judge")])
def test_a_run_interrupted_by_a_restart_reruns_its_stage(
    tmp_path: Path, column: ExperimentStatus, subagent: str,
) -> None:
    """An interrupted current run starts its stage again without changing any counter."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        await reach_judge(service, subagents, experiment_id)
        if column is not JUDGE:
            await service.move(experiment_id, column)
        interrupted = subagents.latest(subagent)
        before = service.get(experiment_id)

        await end_run(service, interrupted, SubagentJobStatus.INTERRUPTED, "Arena restarted.")

        rerun = service.get(experiment_id)
        assert (rerun.status, rerun.block) == (column, None)
        assert rerun.current_run_id == subagents.latest(subagent).run_id != interrupted.run_id
        assert (rerun.returns, rerun.reruns) == (before.returns, before.reruns)
        assert rerun.metrics == before.metrics
        last = service.get_messages(experiment_id)[-1]
        assert last.author == "arena" and "restart interrupted" in last.content

    asyncio.run(run_test())


@pytest.mark.parametrize(
    ("column", "status", "note"),
    [
        (JUDGE, SubagentJobStatus.INTERRUPTED, "restart interrupted"),
        (JUDGE, SubagentJobStatus.DONE, "so Arena started it again"),
        (EVALUATE, SubagentJobStatus.FAIL, "automatic return 1 of 3"),
    ],
)
def test_a_rule_cut_off_during_its_dispatch_adds_its_note_once(
    tmp_path: Path, column: ExperimentStatus, status: SubagentJobStatus, note: str,
) -> None:
    """Shutdown cancelled the rule before its stage change was saved; the next startup applies it with one note."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        await reach_judge(service, subagents, experiment_id)
        if column is EVALUATE:
            await service.move(experiment_id, EVALUATE)
        ended = subagents.latest(str(STAGES[column].subagent))

        def cancelled_dispatch(*_args: object, **_kwargs: object) -> None:
            raise asyncio.CancelledError

        subagents.dispatch = cancelled_dispatch  # type: ignore[method-assign]
        with pytest.raises(asyncio.CancelledError):
            await end_run(service, ended, status, "Ended.")
        assert service.get(experiment_id).current_run_id == ended.run_id

        restarted = await _restart(tmp_path, subagents)
        assert restarted.get(experiment_id).current_run_id not in {None, ended.run_id}
        notes = [message.content for message in restarted.get_messages(experiment_id) if message.author == "arena"]
        assert sum(note in content for content in notes) == 1

    asyncio.run(run_test())


def test_failed_judge_run_blocks_and_a_judge_move_retries_the_review(tmp_path: Path) -> None:
    """A failed judge blocks Judge; moving into Judge keeps the evaluation and starts a review."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        judge = await reach_judge(service, subagents, experiment_id)

        await end_run(service, judge, SubagentJobStatus.FAIL, "\nModel quota exceeded.\nRetry after 60 seconds.")
        block = service.get(experiment_id).block
        # The block names the failed run's cause: the first line of its response.
        assert block is not None
        assert block.reason == f"The judge run {judge.run_id} ended with status FAIL: Model quota exceeded."

        retried, review = await service.move(experiment_id, JUDGE)
        assert review is not None and review.subagent == "judge"
        assert retried.block is None and retried.metrics == {"score": 7}

    asyncio.run(run_test())


def test_only_the_current_run_can_act_and_only_once(tmp_path: Path) -> None:
    """A judge acts on its own experiment while current; its first action ends its authority."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        judge = await reach_judge(service, subagents, experiment_id)
        developer = subagents.latest("developer")

        with pytest.raises(ExperimentActionRejectedError, match="not the current run"):
            await service.move(experiment_id, SUCCESS, message="Approve.", actor_run_id=developer.run_id)

        blocked = await service.block(experiment_id, "The cluster is down.", actor_run_id=judge.run_id)
        assert blocked.block is not None and blocked.block.stage is JUDGE
        assert judge.run_id not in subagents.stopped
        for action in (
            service.move(experiment_id, FAIL, message="Fail it.", actor_run_id=judge.run_id),
            service.block(experiment_id, "Again.", actor_run_id=judge.run_id),
        ):
            with pytest.raises(ExperimentActionRejectedError, match="no longer move or block"):
                await action
        assert service.get(experiment_id).status is JUDGE

    asyncio.run(run_test())


def test_moving_to_judge_or_success_requires_this_runs_evaluation(tmp_path: Path) -> None:
    """Judge and Success need metrics from this experiment run; Fail needs nothing."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        with pytest.raises(ExperimentActionRejectedError, match="requires metrics"):
            await service.move(experiment_id, JUDGE)
        await service.move(experiment_id, DEVELOP)
        with pytest.raises(ExperimentActionRejectedError, match="requires metrics"):
            await service.move(experiment_id, JUDGE)
        with pytest.raises(ExperimentActionRejectedError, match="requires metrics"):
            await service.move(experiment_id, SUCCESS)
        assert subagents.stopped == []

        failed, _job = await service.move(experiment_id, FAIL)
        assert failed.status is FAIL and failed.metrics == {}

        await service.move(experiment_id, DRAFT)
        await reach_judge(service, subagents, experiment_id)
        await service.move(experiment_id, FAIL)
        rejudged, review = await service.move(experiment_id, JUDGE)
        assert review is not None and rejudged.status is JUDGE

    asyncio.run(run_test())


def test_moves_stop_running_work_and_ignore_its_end(tmp_path: Path) -> None:
    """A move stops the current run; ends of runs that are no longer current change nothing."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        _experiment, developer = await service.move(experiment_id, DEVELOP)

        paused, job = await service.move(experiment_id, DRAFT)
        assert job is None and paused.status is DRAFT
        assert subagents.stopped == [developer.run_id]
        await end_run(service, developer, SubagentJobStatus.CANCELLED)
        await end_run(service, developer)

        assert service.get(experiment_id).status is DRAFT
        assert service.get(experiment_id).block is None
        assert [job.subagent for job in subagents.jobs.values()] == ["developer"]

    asyncio.run(run_test())


def test_a_run_that_cannot_start_blocks_its_stage(tmp_path: Path) -> None:
    """Every start failure, including a lost agent connection, blocks the target stage; moving again retries."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        subagents.start_errors["developer"] = ValueError("thread is busy")

        moved, job = await service.move(experiment_id, DEVELOP, message="Build it.")
        assert job is None and moved.status is DEVELOP
        assert moved.block is not None and "could not start: thread is busy" in moved.block.reason

        subagents.start_errors["evaluator"] = SubagentNotConnectedError("agent failed to initialize")
        blocked, job = await service.move(experiment_id, EVALUATE)
        assert job is None and blocked.status is EVALUATE
        assert blocked.block is not None and "agent failed to initialize" in blocked.block.reason

        del subagents.start_errors["evaluator"]
        retried, job = await service.move(experiment_id, EVALUATE)
        assert job is not None and (retried.block, retried.current_run_id) == (None, job.run_id)

    asyncio.run(run_test())


def test_unavailable_sandbox_holds_new_work_until_the_stage_is_retried(tmp_path: Path) -> None:
    """A readiness refusal creates no job, and other experiments' jobs keep their state."""

    async def run_test() -> None:
        subagents, service, first_id = _pipeline(tmp_path)
        _, first_job = await service.move(first_id, DEVELOP)
        assert first_job is not None
        experiment_id = service.create(name="Other", slug="other", parent_id=first_id).id
        reason = "OpenShell sandbox is Error. Retry Develop after restoring OpenShell."
        subagents.readiness_errors["developer"] = SandboxUnavailable(reason)

        blocked, job = await service.move(experiment_id, DEVELOP, message="Train it.")

        assert job is None
        assert (blocked.status, blocked.current_run_id) == (DEVELOP, None)
        assert blocked.block is not None and reason in blocked.block.reason
        assert (blocked.returns, blocked.reruns) == (0, 0)
        assert service.get(first_id).current_run_id == first_job.run_id
        assert list(subagents.jobs) == [first_job.run_id] and subagents.stopped == []

        del subagents.readiness_errors["developer"]
        retried, job = await service.move(experiment_id, DEVELOP)

        assert job is not None and (retried.block, retried.current_run_id) == (None, job.run_id)
        assert "Train it." in [message.content for message in job.messages]

    asyncio.run(run_test())


def test_shutdown_during_readiness_check_does_not_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A move already in progress saves its target for the startup scan if Arena stops during admission."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        checking = asyncio.Event()
        checked = asyncio.Event()

        async def ensure_ready(_subagent: str) -> None:
            checking.set()
            await checked.wait()

        monkeypatch.setattr(subagents, "ensure_ready", ensure_ready)
        move = asyncio.create_task(service.move(experiment_id, DEVELOP))
        await checking.wait()
        service.stop_progression()
        checked.set()
        moved, job = await move

        assert job is None and not subagents.jobs
        assert (moved.status, moved.current_run_id, moved.block) == (DEVELOP, None, None)

    asyncio.run(run_test())


def test_block_holds_an_agent_stage_and_stops_its_work(tmp_path: Path) -> None:
    """Manual blocks stop work; only agent stages can be blocked."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        with pytest.raises(ExperimentActionRejectedError, match="can be blocked"):
            await service.block(experiment_id, "Wait.")
        _experiment, developer = await service.move(experiment_id, DEVELOP)

        blocked = await service.block(experiment_id, "Waiting for a GPU.")

        assert blocked.block is not None and blocked.block.reason == "Waiting for a GPU."
        assert subagents.stopped == [developer.run_id]
        await end_run(service, developer, SubagentJobStatus.CANCELLED)
        assert service.get(experiment_id).block == blocked.block

    asyncio.run(run_test())


def test_repeated_message_id_does_not_move_again(tmp_path: Path) -> None:
    """A retried request returns the current state; changed text under its ID is rejected."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        _experiment, first = await service.move(experiment_id, DEVELOP, message="Train it.", message_id="m-1")

        _experiment, replay = await service.move(experiment_id, DEVELOP, message="Train it.", message_id="m-1")

        assert replay == first and len(subagents.jobs) == 1 and subagents.stopped == []
        with pytest.raises(ExperimentActionRejectedError, match="different message"):
            await service.move(experiment_id, DEVELOP, message="Other text.", message_id="m-1")

    asyncio.run(run_test())


def test_progression_gates_moves_and_the_scan_resumes_ended_runs(tmp_path: Path) -> None:
    """Ends seen while progression is off wait for the startup scan."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        _experiment, developer = await service.move(experiment_id, DEVELOP)
        service.stop_progression()

        with pytest.raises(ExperimentServiceUnavailableError):
            await service.move(experiment_id, DRAFT)
        await end_run(service, developer)
        assert service.get(experiment_id).status is DEVELOP

        restarted = build_service(tmp_path, subagents, progressing=False)
        restarted.scan()
        await asyncio.sleep(0)
        assert restarted.get(experiment_id).status is DEVELOP
        restarted.start_progression()
        restarted.scan()
        await asyncio.gather(*restarted._tasks)
        assert restarted.get(experiment_id).status is EVALUATE
        await restarted.close()

    asyncio.run(run_test())


## FOLLOW-UPS


async def _follow_up(
    tmp_path: Path, column: ExperimentStatus = SUCCESS,
) -> tuple[FakeSubagents, ExperimentService, str, SubagentJob]:
    """Finish one experiment in a column, send it a question, and return the run that answers."""
    subagents, service, experiment_id = _pipeline(tmp_path)
    judge = await reach_judge(service, subagents, experiment_id)
    await service.move(experiment_id, column, message="Decided.", actor_run_id=judge.run_id)
    await end_run(service, judge, response="The review is finished.")
    await service.send_message(experiment_id, "Why does it order early?")
    return subagents, service, experiment_id, subagents.latest("judge")


@pytest.mark.parametrize("column", [SUCCESS, FAIL])
def test_a_message_to_a_finished_experiment_is_answered_in_place(tmp_path: Path, column: ExperimentStatus) -> None:
    """The stage's follow-up runs with the judge's session, and its reply leaves the result untouched."""

    async def run_test() -> None:
        subagents, service, experiment_id, answer = await _follow_up(tmp_path, column)
        asked = service.get(experiment_id)

        assert (asked.status, asked.current_run_id) == (column, answer.run_id)
        assert answer.session == STAGES[JUDGE].session and answer.session.read_only
        assert answer.launch_metadata["experiment_stage"] == column.value
        assert answer.messages[-1].content == "Why does it order early?"

        await end_run(service, answer, response="It covers the lead time.")

        answered = service.get(experiment_id)
        assert (answered.status, answered.metrics, answered.current_run_id) == (column, {"score": 7}, None)
        assert (answered.block, answered.returns, answered.reruns) == (None, 0, 0)
        last = service.get_messages(experiment_id)[-1]
        assert (last.author, last.content, last.run_id) == ("judge", "It covers the lead time.", answer.run_id)
        assert [job.subagent for job in subagents.jobs.values()] == ["developer", "evaluator", "judge", "judge"]

    asyncio.run(run_test())


def test_a_message_starts_a_follow_up_only_in_a_finished_stage_without_a_run(tmp_path: Path) -> None:
    """Draft and a blocked stage name no follow-up, and a live follow-up is steered instead of joined."""

    async def run_test() -> None:
        subagents, service, experiment_id = _pipeline(tmp_path)
        await service.send_message(experiment_id, "A note on the draft.")
        _experiment, developer = await service.move(experiment_id, DEVELOP)
        await end_run(service, developer, SubagentJobStatus.FAIL, "The agent crashed.")
        await service.send_message(experiment_id, "What went wrong?")
        blocked = service.get(experiment_id)
        assert blocked.block is not None and blocked.current_run_id is None
        assert [job.subagent for job in subagents.jobs.values()] == ["developer"]

    async def run_live() -> None:
        subagents, service, experiment_id, answer = await _follow_up(tmp_path / "live")
        subagents.steering = SteeringResult(SteeringStatus.INJECTED)
        await service.send_message(experiment_id, "And in week three?")
        assert subagents.steered == [(answer.run_id, "And in week three?")]
        assert subagents.latest("judge") is answer

        await end_run(service, answer, response="It covers the lead time.")
        service.stop_progression()
        await service.send_message(experiment_id, "Still there?")
        assert subagents.latest("judge") is answer and service.get(experiment_id).current_run_id is None

    asyncio.run(run_test())
    (tmp_path / "live").mkdir()
    asyncio.run(run_live())


@pytest.mark.parametrize("ended", [False, True])
def test_a_message_that_misses_the_follow_up_is_answered_when_it_ends(tmp_path: Path, ended: bool) -> None:
    """A message that the answering run did not take live starts one more follow-up, which reads it."""

    async def run_test() -> None:
        subagents, service, experiment_id, answer = await _follow_up(tmp_path)
        if ended:
            answer.status = SubagentJobStatus.DONE
        await service.send_message(experiment_id, "And in week three?")
        await end_run(service, answer, response="It covers the lead time.")

        second = subagents.latest("judge")
        assert second is not answer and service.get(experiment_id).current_run_id == second.run_id
        assert [message.content for message in second.messages if message.author == "user"][-1] == "And in week three?"

        await end_run(service, second, response="Demand peaks then.")
        assert subagents.latest("judge") is second and service.get(experiment_id).current_run_id is None

    asyncio.run(run_test())


def test_a_follow_up_can_only_send_the_experiment_to_develop(tmp_path: Path) -> None:
    """Arena rejects a decision or a block from a follow-up; its send-back starts development without a return."""

    async def run_test() -> None:
        subagents, service, experiment_id, answer = await _follow_up(tmp_path)

        for column in (FAIL, SUCCESS, JUDGE):
            with pytest.raises(ExperimentActionRejectedError, match="can only send"):
                await service.move(experiment_id, column, message="Decide again.", actor_run_id=answer.run_id)
        with pytest.raises(ExperimentActionRejectedError, match="can be blocked"):
            await service.block(experiment_id, "Hold it.", actor_run_id=answer.run_id)
        untouched = service.get(experiment_id)
        assert (untouched.status, untouched.metrics, untouched.current_run_id) == (SUCCESS, {"score": 7}, answer.run_id)

        moved, developer = await service.move(
            experiment_id, DEVELOP, message="Add the weekly order plot.", actor_run_id=answer.run_id,
        )

        assert developer is not None and developer.subagent == "developer"
        assert (moved.status, moved.metrics, moved.returns) == (DEVELOP, {}, 0)
        assert answer.run_id not in subagents.stopped
        assert ("judge", "Add the weekly order plot.") in [(m.author, m.content) for m in developer.messages]
        assert not any("automatic return" in message.content for message in service.get_messages(experiment_id))
        await end_run(service, answer, response="Sent to the developer.")
        assert service.get(experiment_id).current_run_id == developer.run_id

    asyncio.run(run_test())


@pytest.mark.parametrize("status", [SubagentJobStatus.FAIL, SubagentJobStatus.CANCELLED])
def test_a_follow_up_that_does_not_answer_leaves_the_experiment_finished(
    tmp_path: Path, status: SubagentJobStatus,
) -> None:
    """A failed or stopped follow-up adds an Arena notice; it never blocks or moves the experiment."""

    async def run_test() -> None:
        _subagents, service, experiment_id, answer = await _follow_up(tmp_path)

        await end_run(service, answer, status, "The agent lost its connection.")

        finished = service.get(experiment_id)
        assert (finished.status, finished.metrics, finished.current_run_id) == (SUCCESS, {"score": 7}, None)
        assert finished.block is None
        last = service.get_messages(experiment_id)[-1]
        assert last.author == "arena"
        assert last.content == f"The judge run {answer.run_id} ended with status {status} before it answered."

    asyncio.run(run_test())


def test_a_follow_up_interrupted_by_a_restart_is_started_again(tmp_path: Path) -> None:
    """The question is not lost with the run: Arena notes the restart once and starts another answer."""

    async def run_test() -> None:
        subagents, service, experiment_id, answer = await _follow_up(tmp_path)

        await end_run(service, answer, SubagentJobStatus.INTERRUPTED, "Arena restarted.")
        await service.handle_events(JobEnd({"run_id": answer.run_id, "launch_metadata": answer.launch_metadata}))

        again = subagents.latest("judge")
        restarted = service.get(experiment_id)
        assert again is not answer
        assert [m.content for m in again.messages if m.author == "user"][-1] == "Why does it order early?"
        assert (restarted.status, restarted.metrics, restarted.current_run_id) == (SUCCESS, {"score": 7}, again.run_id)
        notes = [m.content for m in service.get_messages(experiment_id) if m.id == f"arena:{answer.run_id}"]
        assert notes == ["An Arena restart interrupted the judge's answer, so Arena started it again."]

    asyncio.run(run_test())


@pytest.mark.parametrize("column", [SUCCESS, FAIL])
@pytest.mark.parametrize("refusal", ["dispatch", "readiness"])
def test_a_follow_up_that_cannot_start_adds_a_notice_without_blocking(
    tmp_path: Path, column: ExperimentStatus, refusal: str,
) -> None:
    """A refused answer preserves the result and can be retried by sending another message."""

    async def run_test() -> None:
        subagents, service, experiment_id, answer = await _follow_up(tmp_path, column)
        await end_run(service, answer, response="It covers the lead time.")
        before = service.get(experiment_id)
        jobs = list(subagents.jobs)
        errors = subagents.readiness_errors if refusal == "readiness" else subagents.start_errors
        errors["judge"] = SandboxUnavailable("judge unavailable")

        await service.send_message(experiment_id, "And in week three?")

        finished = service.get(experiment_id)
        assert (finished.status, finished.block, finished.current_run_id) == (column, None, None)
        assert (finished.metrics, finished.evaluation) == (before.metrics, before.evaluation)
        assert list(subagents.jobs) == jobs
        last = service.get_messages(experiment_id)[-1]
        assert (last.author, last.content) == ("arena", "The judge run could not start: judge unavailable")

        del errors["judge"]
        await service.send_message(experiment_id, "Please try again.")
        retry = subagents.latest("judge")
        assert retry is not answer and service.get(experiment_id).current_run_id == retry.run_id
        assert retry.messages[-1].content == "Please try again."

    asyncio.run(run_test())


def test_pipeline_publishes_status_result_and_block_events(tmp_path: Path) -> None:
    """Subscribers see status changes with their previous status, new results, and blocks."""

    async def run_test() -> None:
        event_bus = EventBus()
        received: list[tuple[str, dict[str, object]]] = []
        event_bus.listen("experiments.*", lambda event: received.append((event.topic, event.payload)))
        subagents, service, experiment_id = _pipeline(tmp_path, event_bus=event_bus)

        judge = await reach_judge(service, subagents, experiment_id)
        await service.block(experiment_id, "Needs a person.", actor_run_id=judge.run_id)
        await wait_for_callbacks(event_bus)

        changes = [payload["previous_status"] for topic, payload in received if topic == ExperimentStatusChanged.topic]
        assert changes == ["DRAFT", "DEVELOP", "EVALUATE"]
        assert any(topic == ExperimentResultsChanged.topic for topic, _payload in received)
        blocked = [payload for topic, payload in received if topic == ExperimentBlocked.topic]
        assert len(blocked) == 1 and blocked[0]["block"]["reason"] == "Needs a person."

    asyncio.run(run_test())


def test_service_uses_default_reconcile_and_closes(tmp_path: Path) -> None:
    """Startup needs no reconciliation; shutdown stops progression and publishes its stop event."""

    async def run_test() -> None:
        event_bus = EventBus()
        service = build_service(tmp_path, event_bus=event_bus)

        assert await service.reconcile() is None
        stop_future = event_bus.wait_for("experiments.stop")
        await service.close()
        assert (await stop_future).topic == "experiments.stop"
        assert service.progression_enabled is False

    asyncio.run(run_test())
