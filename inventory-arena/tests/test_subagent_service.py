# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for subagent registry and service behavior."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from eventbus_test_utils import wait_for_callbacks
from inventory_arena.config import ACPSubagentConfig, SubagentsConfig
from inventory_arena.services.eventbus import AssistantEvent, EventBus
from inventory_arena.services.experiments.conversation import ConversationMessage
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import (
    ACPSubagentBackend,
    SubagentActivityKind,
    SubagentActivitySink,
    SubagentActivityUpdate,
    SubagentJob,
    SubagentJobStatus,
    SubagentPermissionOption,
    SubagentService,
    SubagentStatus,
    SubagentThreadBusyError,
    SubagentTurnResult,
)
from inventory_arena.services.subagents.backends import SubagentReconciliation, SubagentReconciliationAction
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessBackend
from inventory_arena.services.subagents.backends.evaluation.contract import EvaluationRequest
from inventory_arena.services.subagents.events import JobCancelled, JobEnd, Stop
from inventory_arena.services.subagents.runner import BackendObserved, JobFinished, SubmissionStarted


def test_subagent_stop_event_topic() -> None:
    """The typed subagent stop event exposes the service stop topic."""
    assert Stop.topic == "subagents.stop"


class _FakeBackend:
    """Minimal backend test double for SubagentService."""

    name = "developer"
    type = "acp"
    resumable = True
    response_cache: Path | None = None
    description = "Developer agent"

    def __init__(self, *, fail: bool = False, on_prompt: Callable[[], None] | None = None) -> None:
        self.fail = fail
        self.closed = False
        self.on_prompt = on_prompt
        self.prompts: list[tuple[str, str]] = []
        self.resumed_threads: list[str] = []
        self.workspace_roots: list[Path] = []
        self.activity_sink: SubagentActivitySink | None = None
        self.permission_resolution: tuple[str, str, str] | None = None

    async def new(self) -> str:
        """Return a stable fake thread id."""
        return "thread-1"

    async def resume(self, thread_id: str) -> str:
        """Return the provided thread id."""
        self.resumed_threads.append(thread_id)
        return thread_id

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Return a fake completed turn or raise."""
        self.prompts.append((thread_id, message))
        if self.on_prompt is not None:
            self.on_prompt()
        if self.fail:
            raise RuntimeError("developer failed")
        return SubagentTurnResult(thread_id=thread_id, state="completed", output="done")

    async def invoke(self, job: SubagentJob) -> SubagentTurnResult:
        """Execute the persisted task without adding backend-owned instructions."""
        assert job.thread_id is not None
        return await self.prompt(job.thread_id, job.prompt)

    async def reconcile(self, job: SubagentJob) -> SubagentReconciliation:
        """Return the restart policy expected from a resumable local backend."""
        if job.status is SubagentJobStatus.PENDING:
            return SubagentReconciliation(
                SubagentReconciliationAction.REDISPATCH,
                "prompt was not submitted",
                thread_id=job.thread_id,
            )
        return SubagentReconciliation(
            SubagentReconciliationAction.INTERRUPT,
            "local process was lost; continuation is available",
            thread_id=job.thread_id,
        )

    async def job_status(self, thread_id: str) -> SubagentJobStatus:
        """Return a fake remote job status."""
        return SubagentJobStatus.PENDING

    def active_remote_job_id(self, thread_id: str) -> str | None:
        """Return no active remote job by default."""
        return None

    def restore_active_job(self, thread_id: str, remote_job_id: str) -> None:
        """Accept restored runtime mappings."""

    async def remote_job_status(self, remote_job_id: str) -> SubagentJobStatus:
        """Return a fake remote job status."""
        return SubagentJobStatus.PENDING

    async def remote_job_result(self, thread_id: str, remote_job_id: str) -> SubagentTurnResult:
        """Return a fake remote job result."""
        return SubagentTurnResult(thread_id=thread_id, state="completed", output="done")

    async def cancel_remote_job(self, remote_job_id: str) -> None:
        """Accept remote cancellation requests."""

    async def stop(self, thread_id: str) -> None:
        """Accept stop requests."""

    async def resolve_permission(self, thread_id: str, permission_id: str, option_id: str) -> None:
        """Record a fake permission resolution."""
        self.permission_resolution = (thread_id, permission_id, option_id)

    async def close(self) -> None:
        """Mark the fake backend closed."""
        self.closed = True

    def status(self) -> SubagentStatus:
        """Return fake backend status."""
        return SubagentStatus(name=self.name, type="acp", state="idle")

    def set_workspace_root(self, workspace_root: Path) -> None:
        """Record workspace root updates."""
        self.workspace_roots.append(workspace_root)

    def set_activity_sink(self, sink: SubagentActivitySink | None) -> None:
        """Record the service-owned activity callback."""
        self.activity_sink = sink

    def emit_activity(self, update: SubagentActivityUpdate) -> None:
        """Emit activity for the fake active thread."""
        assert self.activity_sink is not None
        self.activity_sink("thread-1", update)


class _NonResumableBackend(_FakeBackend):
    """Fake non-resumable backend for report artifact tests."""

    name = "developer"
    type = "acp"
    resumable = False
    response_cache: Path | None = None
    description = "Developer agent"


class _RunningStatusBackend(_FakeBackend):
    """Fake backend that blocks prompt while reporting a running remote job."""

    def __init__(self) -> None:
        super().__init__()
        self.prompt_started = asyncio.Event()
        self.finish_prompt = asyncio.Event()
        self.status_checked = asyncio.Event()

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Block until the test releases the fake prompt."""
        self.prompts.append((thread_id, message))
        self.prompt_started.set()
        await self.finish_prompt.wait()
        return SubagentTurnResult(thread_id=thread_id, state="completed", output="done")

    async def job_status(self, thread_id: str) -> SubagentJobStatus:
        """Report that the remote job is running."""
        self.status_checked.set()
        return SubagentJobStatus.RUNNING


class _StoppableBackend(_RunningStatusBackend):
    """Fake backend that records stop requests for a running prompt."""

    def __init__(self) -> None:
        super().__init__()
        self.stopped_threads: list[str] = []

    async def stop(self, thread_id: str) -> None:
        """Record stopped thread ids."""
        self.stopped_threads.append(thread_id)


class _BackendObservedCancellationBackend(_RunningStatusBackend):
    """Report cancellation before returning the prompt's own result."""

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Return a cancellation result after the test releases the prompt."""
        self.prompts.append((thread_id, message))
        self.prompt_started.set()
        await self.finish_prompt.wait()
        return SubagentTurnResult(thread_id=thread_id, state="cancelled", output="late cancellation result")

    async def job_status(self, thread_id: str) -> SubagentJobStatus:
        """Expose terminal backend state before the prompt task completes."""
        self.status_checked.set()
        return SubagentJobStatus.CANCELLED


class _CapacityBackend(_FakeBackend):
    """Fake backend that records concurrent prompt execution."""

    def __init__(self) -> None:
        super().__init__()
        self.active_prompts = 0
        self.max_active_prompts = 0
        self.started_prompts = 0
        self.first_prompt_started = asyncio.Event()
        self.release_first_prompt = asyncio.Event()

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Block the first prompt long enough to test pool capacity."""
        self.prompts.append((thread_id, message))
        self.active_prompts += 1
        self.max_active_prompts = max(self.max_active_prompts, self.active_prompts)
        self.started_prompts += 1
        is_first_prompt = self.started_prompts == 1
        if is_first_prompt:
            self.first_prompt_started.set()
            await self.release_first_prompt.wait()
        self.active_prompts -= 1
        return SubagentTurnResult(thread_id=thread_id, state="completed", output="done")


class _RecoverableBackend(_FakeBackend):
    """Fake backend that can reconcile a durable remote job."""

    def __init__(
        self,
        *,
        remote_status: SubagentJobStatus = SubagentJobStatus.DONE,
        result: SubagentTurnResult | None = None,
    ) -> None:
        super().__init__()
        self.remote_status = remote_status
        self.result = result or SubagentTurnResult(thread_id="thread-1", state="completed", output="recovered")
        self.remote_status_requests: list[str] = []
        self.remote_result_requests: list[tuple[str, str]] = []
        self.remote_cancel_requests: list[str] = []
        self.active_remote_job: str | None = None
        self.restored_jobs: list[tuple[str, str]] = []

    def active_remote_job_id(self, thread_id: str) -> str | None:
        """Return a fake active remote job id."""
        return self.active_remote_job

    def restore_active_job(self, thread_id: str, remote_job_id: str) -> None:
        """Restore a fake runtime mapping."""
        self.restored_jobs.append((thread_id, remote_job_id))
        self.active_remote_job = remote_job_id

    async def stop(self, thread_id: str) -> None:
        """Cancel the restored remote job for this thread."""
        if self.active_remote_job is not None:
            await self.cancel_remote_job(self.active_remote_job)

    async def remote_job_status(self, remote_job_id: str) -> SubagentJobStatus:
        """Return fake remote status."""
        self.remote_status_requests.append(remote_job_id)
        return self.remote_status

    async def remote_job_result(self, thread_id: str, remote_job_id: str) -> SubagentTurnResult:
        """Return fake recovered result."""
        self.remote_result_requests.append((thread_id, remote_job_id))
        return self.result

    async def cancel_remote_job(self, remote_job_id: str) -> None:
        """Record fake remote cancellation."""
        self.remote_cancel_requests.append(remote_job_id)


class _RecoverableRemoteBackend(_RecoverableBackend):
    """Fake non-resumable backend that can reconcile a durable remote job."""

    name = "developer"
    type = "acp"
    resumable = False
    description = "Developer agent"

    async def reconcile(self, job: SubagentJob) -> SubagentReconciliation:
        """Restore and classify the fake durable job."""
        assert job.thread_id is not None
        assert job.remote_job_id is not None
        self.restore_active_job(job.thread_id, job.remote_job_id)
        status = await self.remote_job_status(job.remote_job_id)
        if status in {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING, SubagentJobStatus.WAITING}:
            return SubagentReconciliation(
                SubagentReconciliationAction.MONITOR,
                "remote job is active",
                thread_id=job.thread_id,
                remote_job_id=job.remote_job_id,
                backend_status=status.value,
            )
        result = await self.remote_job_result(job.thread_id, job.remote_job_id)
        return SubagentReconciliation(
            SubagentReconciliationAction.COMPLETE,
            "remote job is complete",
            thread_id=job.thread_id,
            remote_job_id=job.remote_job_id,
            backend_status=status.value,
            result=result,
        )


async def _wait_for_job(
    service: SubagentService,
    run_id: str,
    *,
    terminal_statuses: set[SubagentJobStatus] | None = None,
) -> None:
    """Wait until a persisted job reaches a terminal status."""
    statuses = terminal_statuses or {SubagentJobStatus.DONE, SubagentJobStatus.FAIL}
    for _ in range(100):
        if service.get_job(run_id).status in statuses:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"job did not reach terminal status: {run_id}")


def _registry(path: Path) -> Registry[SubagentJob]:
    """Build an isolated subagent registry."""
    return Registry(path, record_type=SubagentJob, key=lambda job: job.run_id)


def _save_job(
    registry: Registry[SubagentJob],
    *,
    subagent: str = "developer",
    prompt: str = "implement the plan",
    thread_id: str | None = None,
    status: SubagentJobStatus = SubagentJobStatus.PENDING,
    launch_metadata: dict[str, object] | None = None,
    remote_job_id: str | None = None,
    submission_started: bool = True,
) -> SubagentJob:
    """Save a job fixture directly through the persistence adapter."""
    job = SubagentJob(
        subagent=subagent,
        prompt=prompt,
        thread_id=thread_id,
        status=status,
        launch_metadata=launch_metadata or {},
        remote_job_id=remote_job_id,
        submission_started=submission_started,
    )
    registry.save(job)
    return job


def test_subagent_service_dispatch_records_success(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """SubagentService persists successful dispatch records."""

    async def run_dispatch() -> None:
        backend = _FakeBackend()
        service = SubagentService(
            backends={"developer": backend},
            registry=_registry(tmp_path / "jobs"),
        )

        job = await service.dispatch("developer", "implement the plan")
        assert job.status is SubagentJobStatus.PENDING
        await _wait_for_job(service, job.run_id)
        finished_job = service.get_job(job.run_id)

        assert finished_job.status is SubagentJobStatus.DONE
        assert finished_job.started_at is not None
        assert finished_job.finished_at is not None
        assert finished_job.created_at <= finished_job.started_at <= finished_job.finished_at
        assert finished_job.finished_at <= finished_job.updated_at
        assert finished_job.thread_id == "thread-1"
        assert finished_job.response == "done"
        assert service.list_jobs() == [finished_job]
        assert service.list_jobs(alive_only=True) == []
        assert finished_job.prompt == "implement the plan"
        assert backend.prompts == [("thread-1", "implement the plan")]

    with caplog.at_level(logging.INFO, logger="inventory_arena.services.subagents"):
        asyncio.run(run_dispatch())

    assert "Scheduled subagent job" in caplog.text
    assert "finished with status DONE" in caplog.text
    assert "implement the plan" not in caplog.text


def test_subagent_service_get_job_raises_for_missing_run(tmp_path: Path) -> None:
    """Missing run IDs retain the service's KeyError contract."""
    service = SubagentService(backends={}, registry=_registry(tmp_path / "jobs"))

    with pytest.raises(KeyError, match="missing-run"):
        service.get_job("missing-run")


def test_dispatch_snapshots_history_before_starting_session(tmp_path: Path) -> None:
    """Caller edits during session startup cannot change the dispatched history."""

    async def run_dispatch() -> None:
        """Replace a message and extend the caller's list while opening a session."""
        message = ConversationMessage(author="user", content="Train the first model.")
        messages = [message]

        class MutatingBackend(_FakeBackend):
            """Change the source history after dispatch has captured it."""

            async def new(self) -> str:
                """Simulate conversation edits during asynchronous startup."""
                messages[0] = message.model_copy(update={"content": "Train a different model."})
                messages.append(ConversationMessage(author="user", content="A later message."))
                return await super().new()

        service = SubagentService(
            backends={"developer": MutatingBackend()},
            registry=_registry(tmp_path / "jobs"),
        )

        job = await service.dispatch("developer", messages=messages)
        await _wait_for_job(service, job.run_id)

        saved = service.get_job(job.run_id)
        assert saved.prompt == ""
        assert len(saved.messages) == 1
        assert saved.messages[0].content == "Train the first model."
        assert saved.messages[0].id == message.id
        assert saved.status is SubagentJobStatus.DONE

    asyncio.run(run_dispatch())


def test_dispatch_accepts_empty_explicit_history(tmp_path: Path) -> None:
    """Experiment metadata can supply the task context when history is empty."""

    async def run_dispatch() -> None:
        """Dispatch an agent without inventing a synthetic user message."""
        service = SubagentService(
            backends={"developer": _FakeBackend()},
            registry=_registry(tmp_path / "jobs"),
        )

        job = await service.dispatch("developer", messages=[])
        await _wait_for_job(service, job.run_id)

        assert job.prompt == ""
        assert job.messages == []
        assert service.get_job(job.run_id).status is SubagentJobStatus.DONE

    asyncio.run(run_dispatch())


@pytest.mark.parametrize("resume_thread", [True, False])
@pytest.mark.parametrize("status", [
    SubagentJobStatus.DONE, SubagentJobStatus.CANCELLED,
    SubagentJobStatus.INTERRUPTED, SubagentJobStatus.FAIL,
])
def test_repeated_experiment_dispatch_only_omits_history_in_a_resumed_thread(
    tmp_path: Path, resume_thread: bool, status: SubagentJobStatus,
) -> None:
    """Repeat runs reuse their own thread; a fresh backend gets earlier context."""

    async def scenario() -> None:
        """Compare repeat dispatch on resumable and fresh worker sessions."""
        backend = _FakeBackend()
        backend.resumable = resume_thread
        registry = _registry(tmp_path / "jobs")
        service = SubagentService(backends={"developer": backend}, registry=registry)
        initial = ConversationMessage(author="user", content="Train the first model.")
        arguments = {"experiment_id": "experiment-1", "run_dir": Path("runs/a"), "src_dir": Path("src/a")}
        first = await service.dispatch("developer", messages=[initial], **arguments)
        await _wait_for_job(service, first.run_id)
        first = service.get_job(first.run_id)
        first.status = status
        registry.save(first)
        pending = ConversationMessage(author="user", content="A note saved during development.")
        final = ConversationMessage(
            id=f"worker:{first.run_id}", author="developer", content="First model exported.", run_id=first.run_id,
        )
        feedback = ConversationMessage(author="judge", content="Improve it.", run_id=first.run_id)
        user = ConversationMessage(author="user", content="Keep it small.")
        history = [initial, pending, final, feedback, user]
        second = await service.dispatch("developer", messages=history, **arguments)
        await _wait_for_job(service, second.run_id)

        assert backend.resumed_threads == ([first.thread_id] if resume_thread else [])
        expected = [pending, feedback, user]
        if status is not SubagentJobStatus.DONE:
            expected.insert(0, initial)
        assert second.messages == (expected if resume_thread else history)
        assert first.messages == [initial]
        await service.stop_all()

    asyncio.run(scenario())


@pytest.mark.parametrize("has_input_history", [True, False])
def test_resumed_history_uses_the_selected_thread_and_experiment(
    tmp_path: Path, has_input_history: bool,
) -> None:
    """Other workers and experiments cannot consume this thread's messages."""

    async def scenario() -> None:
        """Resume one selected thread among saved jobs with different scopes."""
        backend = _FakeBackend()
        registry = _registry(tmp_path / "jobs")
        service = SubagentService(backends={"developer": backend}, registry=registry)
        initial = ConversationMessage(author="user", content="Original request.")
        previous = SubagentJob(
            subagent="developer", thread_id="chosen-thread", status=SubagentJobStatus.INTERRUPTED,
            messages=[initial] if has_input_history else [],
            launch_metadata={"experiment_id": "experiment-1"},
        )
        registry.save(previous)
        registry.save(SubagentJob(
            subagent="reviewer", thread_id="another-thread", status=SubagentJobStatus.DONE,
            launch_metadata={"experiment_id": "experiment-1"},
        ))
        registry.save(SubagentJob(
            subagent="developer", thread_id="chosen-thread", status=SubagentJobStatus.DONE,
            launch_metadata={"experiment_id": "experiment-2"},
        ))
        # An interrupted turn may have no final reply; its last delivered
        # message still provides a safe boundary for continuation.
        follow_up = ConversationMessage(author="user", content="Continue the work.")
        job = await service.continue_interrupted_job(previous.run_id, messages=[initial, follow_up])
        await _wait_for_job(service, job.run_id)

        assert job.messages == ([initial, follow_up] if has_input_history else [follow_up])
        assert job.thread_id == "chosen-thread"
        await service.stop_all()

    asyncio.run(scenario())


def test_experiment_cannot_replace_its_resumable_worker_thread(tmp_path: Path) -> None:
    """Active work is busy, and follow-ups cannot select a different session."""

    async def scenario() -> None:
        """Keep the same session through both active and completed worker states."""
        backend = _FakeBackend()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))
        arguments = {"experiment_id": "experiment-1", "run_dir": Path("runs/a"), "src_dir": Path("src/a")}
        initial = ConversationMessage(author="user", content="Train it.")
        first = await service.dispatch("developer", messages=[initial], **arguments)

        with pytest.raises(SubagentThreadBusyError):
            await service.dispatch("developer", messages=[initial], **arguments)
        await _wait_for_job(service, first.run_id)
        with pytest.raises(ValueError, match="already uses developer thread"):
            await service.dispatch("developer", messages=[initial], thread_id="different-thread", **arguments)

        assert len(service.list_jobs()) == 1
        await service.stop_all()

    asyncio.run(scenario())


def test_cancel_and_rerun_waits_for_cleanup_and_keeps_queued_user_message(tmp_path: Path) -> None:
    """A cancelled turn reuses its session after cleanup and receives queued input."""

    async def scenario() -> None:
        """Hold cancellation cleanup while attempting to start the next turn."""
        started = asyncio.Event()
        cleanup_started = asyncio.Event()
        release_cleanup = asyncio.Event()
        cleaned_up = asyncio.Event()

        class SlowCancellationBackend(_FakeBackend):
            """Keep the first invocation in cleanup until the test releases it."""

            async def invoke(self, job: SubagentJob) -> SubagentTurnResult:
                """Block the first turn and complete the resumed turn normally."""
                if started.is_set():
                    return await super().invoke(job)
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cleanup_started.set()
                    await release_cleanup.wait()
                    cleaned_up.set()
                raise AssertionError("The first invocation should have been cancelled.")

            async def resume(self, thread_id: str) -> str:
                """Require prior cleanup to finish before reusing the session."""
                assert cleaned_up.is_set()
                return await super().resume(thread_id)

        backend = SlowCancellationBackend()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))
        initial = ConversationMessage(author="user", content="Train the first model.")
        arguments = {"experiment_id": "experiment-1", "run_dir": Path("runs/a"), "src_dir": Path("src/a")}
        first = await service.dispatch("developer", messages=[initial], **arguments)
        await asyncio.wait_for(started.wait(), timeout=2)
        assert first.thread_id is not None
        pending = ConversationMessage(author="user", content="Use the smaller model.")

        stop = asyncio.create_task(service.stop_thread("developer", first.thread_id))
        await asyncio.wait_for(cleanup_started.wait(), timeout=2)
        rerun = asyncio.create_task(service.dispatch("developer", messages=[initial, pending], **arguments))
        try:
            await asyncio.sleep(0)
            assert not rerun.done()
        finally:
            release_cleanup.set()
        await asyncio.wait_for(stop, timeout=2)
        second = await asyncio.wait_for(rerun, timeout=2)
        await _wait_for_job(service, second.run_id)

        assert second.thread_id == first.thread_id
        assert pending in second.messages
        assert backend.resumed_threads == [first.thread_id]
        await service.stop_all()

    asyncio.run(scenario())


def test_evaluator_dispatch_accepts_history_and_saves_process_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Conversation messages never replace the evaluator's exact saved request."""
    request = EvaluationRequest(
        request_id="evaluation-1",
        run_dir_path=Path("runs/model"),
        src_dir_path=Path("src/model"),
        runner=["bash", "evaluation/run.sh"],
        log_path=Path("runs/model/evaluation-1.log"),
    )
    monkeypatch.setattr(EvaluationProcessBackend, "prepare_request", lambda self, run_dir, src_dir: request)

    async def invoke(backend: EvaluationProcessBackend, job: SubagentJob) -> SubagentTurnResult:
        """Return without launching a process while checking its persisted work."""
        assert job.thread_id is not None
        assert job.prompt == request.model_dump_json()
        return SubagentTurnResult(thread_id=job.thread_id, state="completed", output="{}")

    monkeypatch.setattr(EvaluationProcessBackend, "invoke", invoke)

    async def run_dispatch() -> None:
        """Pass the same history shape used by every experiment worker."""
        service = SubagentService(
            backends={},
            registry=_registry(tmp_path / "jobs"),
            workspace_root=tmp_path,
        )
        messages = [ConversationMessage(author="judge", content="Evaluate the exported candidate.")]

        job = await service.dispatch(
            "evaluator", messages=messages, run_dir=Path("runs/model"), src_dir=Path("src/model"),
        )
        await _wait_for_job(service, job.run_id)

        assert job.messages == messages
        assert job.prompt == request.model_dump_json()
        assert job.launch_metadata["evaluation_request_id"] == request.request_id
        assert service.get_job(job.run_id).status is SubagentJobStatus.DONE

    asyncio.run(run_dispatch())


def test_subagent_service_buffers_and_publishes_job_scoped_activity(tmp_path: Path) -> None:
    """Backend updates are associated with the active run and bounded."""

    async def run_dispatch() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen("subagents.activity", events.append)
        backend = _RunningStatusBackend()
        service = SubagentService(
            backends={"developer": backend},
            registry=_registry(tmp_path / "jobs"),
            event_bus=event_bus,
        )

        job = await service.dispatch("developer", "implement the plan")
        await backend.prompt_started.wait()
        backend.emit_activity(
            SubagentActivityUpdate(
                SubagentActivityKind.PERMISSION,
                "Install dependency",
                tool_call_id="permission-tool",
                tool_status="pending",
                permission_id="permission-1",
                permission_options=(SubagentPermissionOption(option_id="once", name="Allow once", kind="allow_once"),),
            )
        )
        permission_activity = service.list_job_activity(job.run_id)[-1]
        assert permission_activity.permission_id == "permission-1"
        assert permission_activity.permission_options[0].name == "Allow once"
        assert service.list_pending_permissions(job.run_id) == [permission_activity]
        assert service.get_job(job.run_id).status is SubagentJobStatus.WAITING
        _ = service._update_lifecycle(job.run_id, BackendObserved(status=SubagentJobStatus.RUNNING))
        assert service.get_job(job.run_id).status is SubagentJobStatus.WAITING
        await service.resolve_permission(job.run_id, "permission-1", "once")
        assert backend.permission_resolution == ("thread-1", "permission-1", "once")
        backend.emit_activity(
            SubagentActivityUpdate(
                SubagentActivityKind.PERMISSION,
                "Install dependency",
                tool_call_id="permission-tool",
                tool_status="allow_once",
                permission_id="permission-1",
            )
        )
        assert service.list_pending_permissions(job.run_id) == []
        assert service.get_job(job.run_id).status is SubagentJobStatus.RUNNING
        backend.emit_activity(SubagentActivityUpdate(SubagentActivityKind.ASSISTANT, "First "))
        backend.emit_activity(SubagentActivityUpdate(SubagentActivityKind.ASSISTANT, "response"))
        assert service.list_job_activity(job.run_id)[2].message == "First response"
        for index in range(105):
            backend.emit_activity(
                SubagentActivityUpdate(SubagentActivityKind.TOOL, f"tool-{index}", tool_status="completed")
            )
        assert events == []
        service._flush_activity(job.run_id)
        await wait_for_callbacks(event_bus)

        activity = service.list_job_activity(job.run_id)
        assert len(activity) == 100
        assert activity[0].message == "tool-5"
        assert activity[-1].message == "tool-104"
        assert all(item.run_id == job.run_id for item in activity)
        assert len(events) == 1
        event_activity = events[0].payload["activity"]
        assert isinstance(event_activity, list)
        assert event_activity[0]["message"] == "tool-5"
        assert event_activity[0]["sequence"] == 9
        assert event_activity[-1]["message"] == "tool-104"

        backend.emit_activity(SubagentActivityUpdate(SubagentActivityKind.TOOL, "final-tool", tool_status="completed"))
        backend.finish_prompt.set()
        await _wait_for_job(service, job.run_id)
        await wait_for_callbacks(event_bus)
        assert len(events) == 2
        final_activity = events[-1].payload["activity"]
        assert isinstance(final_activity, list)
        assert final_activity[0]["message"] == "final-tool"

    asyncio.run(run_dispatch())


def test_subagent_service_filters_jobs_by_launch_metadata(tmp_path: Path) -> None:
    """SubagentService is the authority for experiment job relationships."""

    async def run_dispatch() -> None:
        service = SubagentService(
            backends={"developer": _FakeBackend()},
            registry=_registry(tmp_path / "jobs"),
        )
        matching = await service.dispatch(
            "developer",
            "implement experiment one",
            launch_metadata={"experiment_id": "experiment-1", "experiment_job_role": "developer"},
        )
        await service.dispatch(
            "developer",
            "implement experiment two",
            launch_metadata={"experiment_id": "experiment-2", "experiment_job_role": "developer"},
        )

        assert service.list_jobs(launch_metadata={"experiment_id": "experiment-1"}) == [
            service.get_job(matching.run_id)
        ]

    asyncio.run(run_dispatch())


def test_subagent_service_dispatches_follow_up_on_existing_thread(tmp_path: Path) -> None:
    """SubagentService resumes an existing thread before dispatching a follow-up turn."""

    async def run_dispatch() -> None:
        backend = _FakeBackend()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))

        job = await service.dispatch("developer", "review and fix the tests", thread_id="developer-thread-1")
        await _wait_for_job(service, job.run_id)

        assert backend.resumed_threads == ["developer-thread-1"]
        assert backend.prompts == [("developer-thread-1", "review and fix the tests")]
        assert service.get_job(job.run_id).thread_id == "developer-thread-1"

    asyncio.run(run_dispatch())


def test_subagent_service_rejects_second_turn_on_busy_thread(tmp_path: Path) -> None:
    """SubagentService rejects a follow-up while the target thread is busy."""

    async def run_dispatch() -> None:
        backend = _RunningStatusBackend()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))

        active_job = await service.dispatch("developer", "first task", thread_id="thread-1")
        await backend.prompt_started.wait()

        with pytest.raises(SubagentThreadBusyError) as exc_info:
            await service.dispatch("developer", "second task", thread_id="thread-1")

        assert exc_info.value.active_run_ids == (active_job.run_id,)
        assert "Cancel the current work with stop_subagent" in str(exc_info.value)
        assert service.list_jobs() == [service.get_job(active_job.run_id)]
        assert service.list_jobs(alive_only=True) == [service.get_job(active_job.run_id)]

        backend.finish_prompt.set()
        await _wait_for_job(service, active_job.run_id)

    asyncio.run(run_dispatch())


def test_subagent_service_starts_new_session_for_non_resumable_follow_up(tmp_path: Path) -> None:
    """SubagentService starts a new session when the backend is not resumable."""

    async def run_dispatch() -> None:
        service = SubagentService(
            backends={"developer": _NonResumableBackend()},
            registry=_registry(tmp_path / "jobs"),
        )

        job = await service.dispatch("developer", "follow up", thread_id="developer-thread-1")
        await _wait_for_job(service, job.run_id)

        assert job.thread_id == "thread-1"
        assert job.thread_id != "developer-thread-1"
        assert service.get_job(job.run_id).status is SubagentJobStatus.DONE

    asyncio.run(run_dispatch())


def test_subagent_service_continues_interrupted_job_as_linked_run(tmp_path: Path) -> None:
    """Interrupted jobs continue on their saved thread while retaining history."""

    async def run_continue() -> None:
        registry = _registry(tmp_path / "jobs")
        interrupted = _save_job(
            registry,
            thread_id="developer-thread-1",
            status=SubagentJobStatus.INTERRUPTED,
            launch_metadata={"experiment_id": "experiment-1"},
        )
        backend = _FakeBackend()
        service = SubagentService(backends={"developer": backend}, registry=registry)

        messages = [ConversationMessage(author="user", content="Inspect the changes and continue.")]
        continued = await service.continue_interrupted_job(interrupted.run_id, messages=messages)
        await _wait_for_job(service, continued.run_id)

        original = service.get_job(interrupted.run_id)
        assert original.status is SubagentJobStatus.INTERRUPTED
        assert original.resolution_run_id == continued.run_id
        assert continued.parent_run_id == interrupted.run_id
        assert continued.thread_id == "developer-thread-1"
        assert continued.launch_metadata == {"experiment_id": "experiment-1"}
        assert continued.messages == messages
        assert continued.prompt == ""
        assert backend.resumed_threads == ["developer-thread-1"]

    asyncio.run(run_continue())


def test_subagent_service_rejects_continuing_failed_job(tmp_path: Path) -> None:
    """Only interrupted jobs can be continued."""
    registry = _registry(tmp_path / "jobs")
    failed = _save_job(
        registry,
        thread_id="developer-thread-1",
        status=SubagentJobStatus.FAIL,
    )
    service = SubagentService(backends={"developer": _FakeBackend()}, registry=registry)

    with pytest.raises(
        ValueError,
        match=rf"Only interrupted jobs can be continued\. Job {failed.run_id} has status FAIL\.",
    ):
        asyncio.run(service.continue_interrupted_job(failed.run_id, "retry"))


@pytest.mark.parametrize(
    ("backend_name", "launch_metadata"),
    [
        ("evaluator", {}),
        ("evaluator", {"experiment_job_role": "evaluator"}),
        ("developer", {"experiment_job_role": "evaluator"}),
    ],
)
def test_subagent_service_rejects_evaluation_continuation(
    tmp_path: Path,
    backend_name: str,
    launch_metadata: dict[str, object],
) -> None:
    """Neither process jobs nor legacy evaluator agents accept continuation."""
    registry = _registry(tmp_path / "jobs")
    interrupted = _save_job(
        registry,
        subagent=backend_name,
        thread_id="evaluation-thread-1",
        status=SubagentJobStatus.INTERRUPTED,
        launch_metadata=launch_metadata,
    )
    developer = _FakeBackend()
    service = SubagentService(backends={"developer": developer}, registry=registry)

    with pytest.raises(ValueError, match="dispatch a new evaluation attempt"):
        asyncio.run(service.continue_interrupted_job(interrupted.run_id, "Retry evaluation."))

    assert developer.prompts == []
    assert developer.resumed_threads == []
    assert len(service.list_jobs()) == 1
    assert service.get_job(interrupted.run_id).resolution_run_id is None


def test_subagent_service_passes_workspace_root_to_backend(tmp_path: Path) -> None:
    """SubagentService gives backends its configured workspace root."""

    async def run_dispatch() -> None:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        backend = _FakeBackend()
        service = SubagentService(
            backends={"developer": backend},
            registry=_registry(tmp_path / "jobs"),
            workspace_root=workspace,
        )

        job = await service.dispatch("developer", "implement the plan")
        await _wait_for_job(service, job.run_id)

        assert backend.workspace_roots == [workspace.resolve()]

    asyncio.run(run_dispatch())


@pytest.mark.parametrize("absolute", [False, True])
def test_subagent_service_rejects_external_response_cache(tmp_path: Path, absolute: bool) -> None:
    """A configured cache cannot write outside the project workspace."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    backend = _FakeBackend()
    backend.response_cache = tmp_path / "outside" if absolute else Path("../outside")

    with pytest.raises(ValueError, match="outside the project root"):
        SubagentService(
            backends={"developer": backend}, registry=_registry(tmp_path / "jobs"), workspace_root=workspace,
        )
    assert not (tmp_path / "outside").exists()


def test_subagent_service_caches_configured_response(tmp_path: Path) -> None:
    """SubagentService caches completed results for any configured backend."""

    async def run_dispatch() -> None:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        backend = _FakeBackend()
        backend.response_cache = Path("responses")
        service = SubagentService(
            backends={"developer": backend},
            registry=_registry(tmp_path / "jobs"),
            workspace_root=workspace,
        )

        job = await service.dispatch("developer", "Cool Report: cactus juice research")
        await _wait_for_job(service, job.run_id)
        finished_job = service.get_job(job.run_id)

        assert finished_job.status is SubagentJobStatus.DONE
        assert finished_job.response_path is not None
        assert finished_job.response_path.startswith("responses/cool-report-cactus-juice-research")
        assert (workspace / finished_job.response_path).read_text(encoding="utf-8") == "done"
        assert finished_job.response == "done"

    asyncio.run(run_dispatch())


def test_cached_report_uses_configured_directory_and_h1_slug(tmp_path: Path) -> None:
    """A cached report uses the configured directory and its H1 title."""

    class ReportBackend(_NonResumableBackend):
        response_cache = Path("responses")

        async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
            return SubagentTurnResult(
                thread_id=thread_id,
                state="completed",
                output="# Inventory Policy Findings\n\nShared research result.",
            )

    async def run_dispatch() -> None:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        service = SubagentService(
            backends={"developer": ReportBackend()},
            registry=_registry(tmp_path / "jobs"),
            workspace_root=workspace,
        )

        job = await service.dispatch("developer", "Research inventory policies.")
        await _wait_for_job(service, job.run_id)
        finished_job = service.get_job(job.run_id)

        assert finished_job.response_path is not None
        assert finished_job.response_path.startswith("responses/inventory-policy-findings-")
        assert (workspace / finished_job.response_path).read_text(encoding="utf-8") == (
            "# Inventory Policy Findings\n\nShared research result."
        )
        assert finished_job.response == "# Inventory Policy Findings\n\nShared research result."

    asyncio.run(run_dispatch())


def test_subagent_service_publishes_lifecycle_events(tmp_path: Path) -> None:
    """SubagentService publishes job lifecycle events to the bus."""

    async def run_dispatch() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen("subagents.*", events.append)
        service = SubagentService(
            backends={"developer": _FakeBackend()},
            registry=_registry(tmp_path / "jobs"),
            event_bus=event_bus,
        )

        launch_metadata = {"experiment_id": "experiment-1"}
        job = await service.dispatch("developer", "implement the plan", launch_metadata=launch_metadata)
        await _wait_for_job(service, job.run_id)
        await wait_for_callbacks(event_bus)

        assert [event.topic for event in events] == ["subagents.job-scheduled", "subagents.job-end"]
        assert [event.payload["run_id"] for event in events] == [job.run_id, job.run_id]
        assert [event.payload["launch_metadata"] for event in events] == [launch_metadata, launch_metadata]
        assert events[-1].payload["response"] == "done"

    asyncio.run(run_dispatch())


def test_subagent_service_publishes_stop_events(tmp_path: Path) -> None:
    """SubagentService publishes stop events."""

    async def run_stop() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen("subagents.*", events.append)
        service = SubagentService(
            backends={"developer": _FakeBackend()},
            registry=_registry(tmp_path / "jobs"),
            event_bus=event_bus,
        )

        await service.stop_thread("developer", "thread-1")
        await wait_for_callbacks(event_bus)

        assert len(events) == 1
        assert events[0].topic == "subagents.job-stop"
        assert events[0].payload == {
            "subagent": "developer",
            "status": "CANCELLED",
            "thread_id": "thread-1",
            "run_ids": [],
        }

    asyncio.run(run_stop())


def test_subagent_service_stop_marks_running_thread_jobs_cancelled(tmp_path: Path) -> None:
    """SubagentService stop persists cancellation for matching nonterminal jobs."""

    async def run_stop() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen("subagents.*", events.append)
        registry = _registry(tmp_path / "jobs")
        backend = _StoppableBackend()
        service = SubagentService(
            backends={"developer": backend},
            registry=registry,
            event_bus=event_bus,
        )

        job = await service.dispatch("developer", "implement the plan")
        await backend.prompt_started.wait()
        await backend.status_checked.wait()

        await service.stop_thread("developer", "thread-1")
        cancelled_job = service.get_job(job.run_id)

        assert cancelled_job.status is SubagentJobStatus.CANCELLED
        assert cancelled_job.response == "cancelled by stop_subagent for thread-1"
        assert backend.stopped_threads == ["thread-1"]

        backend.finish_prompt.set()
        await asyncio.sleep(0)
        await wait_for_callbacks(event_bus)

        assert service.get_job(job.run_id).status is SubagentJobStatus.CANCELLED
        assert events[-1].topic == "subagents.job-stop"
        assert events[-1].payload["run_ids"] == [job.run_id]
        terminal_events = [event for event in events if isinstance(event, (JobEnd, JobCancelled))]
        assert len(terminal_events) == 1
        assert isinstance(terminal_events[0], JobCancelled)
        assert terminal_events[0].payload["run_id"] == job.run_id

    asyncio.run(run_stop())


def test_subagent_service_stop_cancels_reconciled_remote_job(tmp_path: Path) -> None:
    """SubagentService stop uses the runtime mapping restored during reconciliation."""

    async def run_stop() -> None:
        registry = _registry(tmp_path / "jobs")
        job = _save_job(
            registry,
            thread_id="thread-1",
            status=SubagentJobStatus.RUNNING,
            remote_job_id="remote-1",
        )
        backend = _RecoverableRemoteBackend(remote_status=SubagentJobStatus.RUNNING)
        service = SubagentService(
            backends={"developer": backend},
            registry=registry,
        )

        await service.reconcile()
        await service.stop_thread("developer", "thread-1")

        assert backend.restored_jobs == [("thread-1", "remote-1")]
        assert backend.remote_cancel_requests == ["remote-1"]
        assert service.get_job(job.run_id).status is SubagentJobStatus.CANCELLED

    asyncio.run(run_stop())


def test_subagent_service_start_reconciles_finished_remote_jobs(tmp_path: Path) -> None:
    """SubagentService.start reconciles persisted nonterminal remote jobs."""

    async def run_start() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen("subagents.*", events.append)
        registry = _registry(tmp_path / "jobs")
        job = _save_job(
            registry,
            thread_id="thread-1",
            status=SubagentJobStatus.RUNNING,
            remote_job_id="remote-1",
        )
        backend = _RecoverableRemoteBackend()
        service = SubagentService(
            backends={"developer": backend},
            registry=registry,
            event_bus=event_bus,
        )

        await service.start()
        await wait_for_callbacks(event_bus)

        finished_job = service.get_job(job.run_id)
        assert finished_job.status is SubagentJobStatus.DONE
        assert finished_job.response == "recovered"
        assert backend.remote_status_requests == ["remote-1"]
        assert backend.restored_jobs == [("thread-1", "remote-1")]
        assert backend.remote_result_requests == [("thread-1", "remote-1")]
        assert [event.topic for event in events] == ["subagents.job-end"]
        assert events[0].payload["run_id"] == job.run_id
        assert events[0].payload["remote_job_id"] == "remote-1"
        assert await service.reconcile() is None

    asyncio.run(run_start())


def test_subagent_service_interrupts_running_acp_jobs_on_restart(tmp_path: Path) -> None:
    """Reconciliation interrupts local ACP jobs that can resume."""

    async def run_reconcile() -> None:
        registry = _registry(tmp_path / "jobs")
        job = _save_job(
            registry,
            thread_id="developer-thread-1",
            status=SubagentJobStatus.RUNNING,
        )
        backend = _RecoverableBackend(remote_status=SubagentJobStatus.RUNNING)
        service = SubagentService(backends={"developer": backend}, registry=registry)

        await service.reconcile()

        assert service.get_job(job.run_id).status is SubagentJobStatus.INTERRUPTED
        assert backend.remote_status_requests == []

    asyncio.run(run_reconcile())


@pytest.mark.parametrize("subagent", ["developer", "evaluator"])
def test_recovery_interrupts_unsubmitted_experiment_jobs(tmp_path: Path, subagent: str) -> None:
    """A restart cannot replay work whose experiment update may be incomplete."""

    async def run_test() -> None:
        """Publish the interrupted job for judge recovery without invoking it."""
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen(JobEnd.topic, events.append)
        registry = _registry(tmp_path / "jobs")
        job = _save_job(
            registry,
            subagent=subagent,
            thread_id="unsubmitted-thread",
            launch_metadata={"experiment_id": "experiment-1", "experiment_job_role": subagent},
            submission_started=False,
        )
        backend = _FakeBackend()
        service = SubagentService(backends={subagent: backend}, registry=registry, event_bus=event_bus)

        await service.reconcile()
        await wait_for_callbacks(event_bus)

        interrupted = service.get_job(job.run_id)
        assert interrupted.status is SubagentJobStatus.INTERRUPTED
        assert "board state" in (interrupted.response or "")
        assert "judge" in (interrupted.response or "")
        assert backend.prompts == []
        assert len(events) == 1
        assert events[0].payload["run_id"] == job.run_id
        assert events[0].payload["status"] == "INTERRUPTED"

    asyncio.run(run_test())


def test_recovery_redispatches_unsubmitted_standalone_job(tmp_path: Path) -> None:
    """Standalone work keeps its backend's normal pending-job recovery."""

    async def run_test() -> None:
        """Recover a saved task that has no experiment board state to update."""
        registry = _registry(tmp_path / "jobs")
        job = _save_job(registry, thread_id="standalone-thread", submission_started=False)
        backend = _FakeBackend()
        service = SubagentService(backends={"developer": backend}, registry=registry)

        await service.reconcile()
        await _wait_for_job(service, job.run_id)

        assert service.get_job(job.run_id).status is SubagentJobStatus.DONE
        assert backend.prompts == [("standalone-thread", job.prompt)]

    asyncio.run(run_test())


def test_recovery_preserves_owned_pending_experiment_job(tmp_path: Path) -> None:
    """Reconciliation leaves a newly scheduled experiment task with its owner."""

    async def run_test() -> None:
        """Reconcile before the live runner has submitted its accepted task."""
        backend = _FakeBackend()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))
        job = await service.dispatch(
            "developer", "Implement the plan.", launch_metadata={"experiment_id": "experiment-1"},
        )
        assert not job.submission_started

        await service.reconcile()
        await _wait_for_job(service, job.run_id)

        assert service.get_job(job.run_id).status is SubagentJobStatus.DONE
        assert backend.prompts == [("thread-1", "Implement the plan.")]

    asyncio.run(run_test())


def test_recovery_delegates_submitted_experiment_job_to_backend(tmp_path: Path) -> None:
    """Submission history keeps ACP's existing restart classification intact."""

    async def run_test() -> None:
        """A pending status does not erase the durable submission boundary."""
        registry = _registry(tmp_path / "jobs")
        job = _save_job(
            registry,
            thread_id="submitted-thread",
            launch_metadata={"experiment_id": "experiment-1"},
            submission_started=True,
        )
        backend = ACPSubagentBackend(
            name="developer",
            config=ACPSubagentConfig(type="acp", command="agent", resumable=True),
            description="Developer",
        )
        service = SubagentService(backends={"developer": backend}, registry=registry)

        await service.reconcile()

        interrupted = service.get_job(job.run_id)
        assert interrupted.status is SubagentJobStatus.INTERRUPTED
        assert "ACP process stopped during the turn" in (interrupted.response or "")

    asyncio.run(run_test())


def test_recovery_preserves_remote_experiment_job_identity(tmp_path: Path) -> None:
    """A saved remote job is recovered rather than interrupted before inspection."""

    async def run_test() -> None:
        """Use the backend's persisted remote identity even for pending work."""
        registry = _registry(tmp_path / "jobs")
        job = _save_job(
            registry,
            thread_id="remote-thread",
            launch_metadata={"experiment_id": "experiment-1"},
            remote_job_id="remote-1",
            submission_started=False,
        )
        backend = _RecoverableRemoteBackend()
        service = SubagentService(backends={"developer": backend}, registry=registry)

        await service.reconcile()

        assert service.get_job(job.run_id).status is SubagentJobStatus.DONE
        assert backend.restored_jobs == [("remote-thread", "remote-1")]
        assert backend.remote_result_requests == [("remote-thread", "remote-1")]
        assert backend.prompts == []

    asyncio.run(run_test())


def test_subagent_service_start_schedules_running_remote_jobs(tmp_path: Path) -> None:
    """SubagentService.start schedules monitors for persisted running remote jobs."""

    async def run_start() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen("subagents.*", events.append)
        registry = _registry(tmp_path / "jobs")
        job = _save_job(
            registry,
            thread_id="thread-1",
            remote_job_id="remote-1",
        )
        backend = _RecoverableRemoteBackend(remote_status=SubagentJobStatus.RUNNING)
        service = SubagentService(
            backends={"developer": backend},
            registry=registry,
            event_bus=event_bus,
        )

        await service.start()
        await _wait_for_job(service, job.run_id)
        await wait_for_callbacks(event_bus)

        assert service.get_job(job.run_id).status is SubagentJobStatus.DONE
        assert [event.topic for event in events] == [
            "subagents.job-start",
            "subagents.job-end",
        ]

    asyncio.run(run_start())


def test_subagent_service_does_not_start_pending_remote_jobs(tmp_path: Path) -> None:
    """Reconciliation does not publish a start event without a running observation."""

    async def run_start() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen("subagents.*", events.append)
        registry = _registry(tmp_path / "jobs")
        job = _save_job(
            registry,
            subagent="developer",
            prompt="research the plan",
            thread_id="thread-1",
            remote_job_id="remote-1",
        )
        service = SubagentService(
            backends={"developer": _RecoverableRemoteBackend(remote_status=SubagentJobStatus.PENDING)},
            registry=registry,
            event_bus=event_bus,
        )

        await service.start()
        await _wait_for_job(service, job.run_id)
        await wait_for_callbacks(event_bus)

        assert [event.topic for event in events] == ["subagents.job-end"]

    asyncio.run(run_start())


def test_subagent_service_fails_job_with_missing_backend(tmp_path: Path) -> None:
    """Reconciliation terminally records jobs whose backend was removed."""

    async def run_reconcile() -> None:
        registry = _registry(tmp_path / "jobs")
        job = _save_job(
            registry,
            subagent="removed",
            thread_id="thread-1",
        )
        service = SubagentService(backends={}, registry=registry)

        await service.reconcile()

        recovered = service.get_job(job.run_id)
        assert recovered.status is SubagentJobStatus.FAIL
        assert "no longer exists" in (recovered.response or "")

    asyncio.run(run_reconcile())


def test_subagent_service_publishes_when_remote_job_was_finalized_elsewhere(tmp_path: Path) -> None:
    """SubagentService publishes local events when another process persisted the result first."""

    async def run_start() -> None:
        event_bus = EventBus()
        registry = _registry(tmp_path / "jobs")
        job = _save_job(
            registry,
            thread_id="thread-1",
            status=SubagentJobStatus.RUNNING,
            launch_metadata={"experiment_id": "experiment-1"},
            remote_job_id="remote-1",
        )

        class ExternallyFinalizedBackend(_RecoverableRemoteBackend):
            async def remote_job_result(self, thread_id: str, remote_job_id: str) -> SubagentTurnResult:
                """Simulate another Arena process winning the registry write race."""
                job.status = SubagentJobStatus.DONE
                job.response = "external result"
                registry.save(job)
                return await super().remote_job_result(thread_id, remote_job_id)

        service = SubagentService(
            backends={"developer": ExternallyFinalizedBackend(remote_status=SubagentJobStatus.RUNNING)},
            registry=registry,
            event_bus=event_bus,
        )

        job_end = event_bus.wait_for(JobEnd)
        await service.start()
        event = await job_end

        finished_job = service.get_job(job.run_id)
        assert finished_job.status is SubagentJobStatus.DONE
        assert finished_job.response == "external result"
        assert event.payload["run_id"] == job.run_id
        assert event.payload["status"] == "DONE"
        assert event.payload["launch_metadata"] == {"experiment_id": "experiment-1"}

    asyncio.run(run_start())


def test_subagent_service_dispatch_keeps_job_pending_until_result(tmp_path: Path) -> None:
    """SubagentService keeps a blocking dispatch job pending while the prompt runs."""
    observed_statuses: list[SubagentJobStatus] = []
    registry = _registry(tmp_path / "jobs")
    backend = _FakeBackend(on_prompt=lambda: observed_statuses.append(registry.list_all()[0].status))
    service = SubagentService(
        backends={"developer": backend},
        registry=registry,
    )

    async def run_dispatch() -> SubagentJobStatus:
        job = await service.dispatch("developer", "implement the plan")
        await _wait_for_job(service, job.run_id)
        return service.get_job(job.run_id).status

    assert asyncio.run(run_dispatch()) is SubagentJobStatus.DONE
    assert observed_statuses == [SubagentJobStatus.PENDING]


def test_resumed_acp_job_does_not_inherit_previous_cancelled_result(tmp_path: Path) -> None:
    """A new ACP turn cannot be terminalized by the previous turn's cached result."""

    class BlockingConnection:
        """Hold the resumed prompt open so its persisted running state is observable."""

        def __init__(self) -> None:
            self.prompt_started = asyncio.Event()
            self.release_prompt = asyncio.Event()

        async def prompt(self, **kwargs: object) -> object:
            """Block one prompt until the test has inspected its Arena job."""
            self.prompt_started.set()
            await self.release_prompt.wait()
            return SimpleNamespace(stop_reason="end_turn")

    async def run_test() -> None:
        thread_id = "cancelled-thread"
        backend = ACPSubagentBackend(
            name="developer",
            config=ACPSubagentConfig(type="acp", command="codex-acp"),
            description="Developer agent",
        )
        connection = BlockingConnection()
        backend._conn = connection  # type: ignore[assignment]
        backend._known_threads.add(thread_id)
        backend._results[thread_id] = SubagentTurnResult(
            thread_id=thread_id,
            state="cancelled",
            output="previous turn cancelled",
        )
        service = SubagentService(
            backends={"developer": backend},
            registry=_registry(tmp_path / "jobs"),
        )

        job = await service.dispatch(
            "developer",
            "continue implementation",
            thread_id=thread_id,
            launch_metadata={"experiment_id": "experiment-1"},
        )
        await connection.prompt_started.wait()
        try:
            assert service.get_job(job.run_id).status is SubagentJobStatus.RUNNING
        finally:
            connection.release_prompt.set()
            await asyncio.sleep(0)
            await service.close()

    asyncio.run(run_test())


@pytest.mark.parametrize("status", [SubagentJobStatus.CANCELLED, SubagentJobStatus.INTERRUPTED])
def test_backend_observed_terminal_job_publishes_one_terminal_event(
    tmp_path: Path,
    status: SubagentJobStatus,
) -> None:
    """Backend-observed terminal jobs emit the appropriate event once despite a late result."""

    async def run_test() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen(JobEnd.topic, events.append)
        event_bus.listen(JobCancelled.topic, events.append)
        registry = _registry(tmp_path / status.value.lower())
        job = _save_job(
            registry,
            thread_id="thread-1",
            launch_metadata={"experiment_id": "experiment-1"},
        )
        service = SubagentService(
            backends={"developer": _FakeBackend()},
            registry=registry,
            event_bus=event_bus,
        )

        _ = service._update_lifecycle(job.run_id, SubmissionStarted())
        _ = service._update_lifecycle(job.run_id, BackendObserved(status=status))
        await wait_for_callbacks(event_bus)

        assert len(events) == 1
        assert events[0].payload["run_id"] == job.run_id
        assert events[0].payload["status"] == status.value
        expected_type = JobCancelled if status is SubagentJobStatus.CANCELLED else JobEnd
        assert isinstance(events[0], expected_type)

        # A prompt completion racing behind the observation may enrich the job,
        # but must not publish another terminal event.
        result_state = "cancelled" if status is SubagentJobStatus.CANCELLED else "failed"
        _ = service._update_lifecycle(
            job.run_id,
            JobFinished(
                result=SubagentTurnResult(thread_id="thread-1", state=result_state, output="late result"),
                response="late result",
            ),
        )
        await wait_for_callbacks(event_bus)

        assert len(events) == 1
        assert service.get_job(job.run_id).response == "late result"

    asyncio.run(run_test())


def test_runner_preserves_result_after_backend_observed_cancellation(tmp_path: Path) -> None:
    """A completed prompt enriches its terminal job without duplicating JobCancelled."""

    async def run_test() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen(JobEnd.topic, events.append)
        event_bus.listen(JobCancelled.topic, events.append)
        backend = _BackendObservedCancellationBackend()
        service = SubagentService(
            backends={"developer": backend},
            registry=_registry(tmp_path / "jobs"),
            event_bus=event_bus,
        )

        job = await service.dispatch(
            "developer",
            "continue implementation",
            launch_metadata={"experiment_id": "experiment-1"},
        )
        await backend.status_checked.wait()
        await _wait_for_job(service, job.run_id, terminal_statuses={SubagentJobStatus.CANCELLED})
        backend.finish_prompt.set()

        for _ in range(100):
            if service.get_job(job.run_id).response == "late cancellation result":
                break
            await asyncio.sleep(0.01)
        await wait_for_callbacks(event_bus)

        finished = service.get_job(job.run_id)
        assert finished.status is SubagentJobStatus.CANCELLED
        assert finished.response == "late cancellation result"
        assert isinstance(events[0], JobCancelled)
        assert len(events) == 1
        await service.close()

    asyncio.run(run_test())


def test_subagent_service_dispatch_watches_remote_start(tmp_path: Path) -> None:
    """SubagentService promotes pending jobs when the backend reports running."""

    async def run_dispatch() -> None:
        registry = _registry(tmp_path / "jobs")
        backend = _RunningStatusBackend()
        service = SubagentService(
            backends={"developer": backend},
            registry=registry,
        )

        job = await service.dispatch("developer", "implement the plan")
        await backend.prompt_started.wait()
        await backend.status_checked.wait()

        running_job = service.get_job(job.run_id)
        assert running_job.status is SubagentJobStatus.RUNNING
        assert running_job.thread_id == "thread-1"

        backend.finish_prompt.set()
        await _wait_for_job(service, job.run_id)
        finished_job = service.get_job(job.run_id)
        assert finished_job.status is SubagentJobStatus.DONE

    asyncio.run(run_dispatch())


def test_subagent_service_limits_active_jobs(tmp_path: Path) -> None:
    """SubagentService keeps jobs pending until pool capacity is available."""

    async def run_dispatch() -> None:
        registry = _registry(tmp_path / "jobs")
        backend = _CapacityBackend()
        service = SubagentService(
            backends={"developer": backend},
            registry=registry,
            max_concurrent=1,
        )

        first_job = await service.dispatch("developer", "first task")
        await backend.first_prompt_started.wait()
        second_job = await service.dispatch("developer", "second task")
        await asyncio.sleep(0)

        assert service.get_job(first_job.run_id).status is SubagentJobStatus.PENDING
        assert service.get_job(second_job.run_id).status is SubagentJobStatus.PENDING
        assert len(backend.prompts) == 1

        backend.release_first_prompt.set()
        await _wait_for_job(service, first_job.run_id)
        await _wait_for_job(service, second_job.run_id)

        assert service.get_job(first_job.run_id).status is SubagentJobStatus.DONE
        assert service.get_job(second_job.run_id).status is SubagentJobStatus.DONE
        assert backend.max_active_prompts == 1

    asyncio.run(run_dispatch())


def test_subagent_service_passes_evaluation_request_without_agent_instructions(tmp_path: Path) -> None:
    """The runner forwards structured evaluation input without a prompt wrapper."""

    async def run_dispatch() -> None:
        """Capture exactly what reaches the evaluator backend."""
        developer = _FakeBackend()
        evaluator = _FakeBackend()
        service = SubagentService(
            backends={"developer": developer, "evaluator": evaluator},
            registry=_registry(tmp_path / "jobs"),
        )
        task = EvaluationRequest(
            request_id="evaluation-1",
            run_dir_path=Path("runs/model"),
            src_dir_path=Path("src/model"),
            runner=["bash", "evaluation/run.sh"],
            log_path=Path("runs/evaluation-1.log"),
        ).model_dump_json()

        job = await service.dispatch(
            "evaluator",
            task,
            launch_metadata={"experiment_job_role": "evaluator"},
        )
        await _wait_for_job(service, job.run_id)

        assert evaluator.prompts == [("thread-1", task)]
        assert developer.prompts == []
        assert service.get_job(job.run_id).prompt == task
        assert service.get_job(job.run_id).status is SubagentJobStatus.DONE

    asyncio.run(run_dispatch())


def test_subagent_service_dispatch_records_failure(tmp_path: Path) -> None:
    """SubagentService persists failed dispatch records before re-raising."""
    registry = _registry(tmp_path / "jobs")

    async def run_dispatch() -> None:
        service = SubagentService(
            backends={"developer": _FakeBackend(fail=True)},
            registry=registry,
        )

        await service.dispatch("developer", "implement the plan")
        records = registry.list_all()
        await _wait_for_job(service, records[0].run_id)

    asyncio.run(run_dispatch())

    records = registry.list_all()
    assert len(records) == 1
    assert records[0].status is SubagentJobStatus.FAIL
    assert records[0].response == "developer failed"


def test_subagent_service_lists_status_and_closes(tmp_path: Path) -> None:
    """SubagentService exposes configured backend specs, status, and close."""
    backend = _FakeBackend()
    service = SubagentService(
        backends={"developer": backend},
        registry=_registry(tmp_path / "jobs"),
    )

    assert service.list_subagents() == [
        {"name": "developer", "type": "acp", "resumable": True, "description": "Developer agent"},
        {
            "name": "evaluator",
            "type": "process",
            "resumable": False,
            "description": "Run the configured evaluation runner as a managed process.",
        },
    ]
    assert service.subagent_status("developer").name == "developer"
    evaluator_status = service.subagent_status("evaluator")
    assert evaluator_status.name == "evaluator"
    assert evaluator_status.type == "process"

    asyncio.run(service.close())

    assert backend.closed


def test_subagent_service_from_config_uses_default_store() -> None:
    """SubagentService.from_config uses the configured default registry store."""
    service = SubagentService.from_config(
        SubagentsConfig(
            developer=ACPSubagentConfig(
                type="acp",
                command="npx",
                args=["@zed-industries/codex-acp"],
                env=["OPENAI_API_KEY"],
            ),
        )
    )

    assert service.list_subagents() == [
        {
            "name": "developer",
            "type": "acp",
            "resumable": True,
            "description": "ACP-compatible coding agent for implementation, debugging, tests, and repository changes.",
        },
        {
            "name": "evaluator",
            "type": "process",
            "resumable": False,
            "description": "Run the configured evaluation runner as a managed process.",
        },
    ]


def test_subagent_service_from_config_uses_configured_descriptions(tmp_path: Path) -> None:
    """SubagentService.from_config uses descriptions from SubagentsConfig."""
    service = SubagentService.from_config(
        SubagentsConfig(
            developer_description="Custom developer description.",
            developer=ACPSubagentConfig(type="acp", command="npx"),
        ),
        registry_path=tmp_path / "jobs",
    )

    assert service.list_subagents() == [
        {
            "name": "developer",
            "type": "acp",
            "resumable": True,
            "description": "Custom developer description.",
        },
        {
            "name": "evaluator",
            "type": "process",
            "resumable": False,
            "description": "Run the configured evaluation runner as a managed process.",
        },
    ]
