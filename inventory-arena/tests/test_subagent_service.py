# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for subagent registry and service behavior."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from acp.schema import AgentMessageChunk, AgentThoughtChunk, TextContentBlock, ToolCallStart

import inventory_arena.services.subagents.service as subagent_service_module
from eventbus_test_utils import wait_for_callbacks
from inventory_arena import config as arena_config
from inventory_arena.config import ACPSubagentConfig, SubagentsConfig
from inventory_arena.services.eventbus import AssistantEvent, EventBus
from inventory_arena.services.experiments.conversation import ConversationMessage
from inventory_arena.services.registry import AppendLog, Registry
from inventory_arena.services.subagents import (
    JUDGE_TOKEN_HEADER,
    ACPSubagentBackend,
    SteeringDelivery,
    SubagentActivity,
    SubagentActivityKind,
    SubagentActivitySink,
    SubagentActivityUpdate,
    SubagentJob,
    SubagentJobStatus,
    SubagentPermissionOption,
    SubagentRunStoppedError,
    SubagentService,
    SubagentServiceClosingError,
    SubagentSessionContext,
    SubagentStatus,
    SubagentSteeringCapability,
    SubagentSteeringError,
    SubagentSteeringResult,
    SubagentThreadBusyError,
    SubagentTurnResult,
)
from inventory_arena.services.subagents.backends import SubagentReconciliation, SubagentReconciliationAction
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessBackend
from inventory_arena.services.subagents.backends.evaluation.contract import EvaluationRequest
from inventory_arena.services.subagents.events import JobCancelled, JobEnd, Stop
from inventory_arena.services.subagents.operations import SubagentOperations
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
        self.released_threads: list[str] = []
        self.steering_requests: list[tuple[str, str]] = []
        self.workspace_roots: list[Path] = []
        self.activity_sink: SubagentActivitySink | None = None
        self.permission_resolution: tuple[str, str, str] | None = None

    async def new(self, context: SubagentSessionContext | None = None) -> str:
        """Return a stable fake thread id."""
        return "thread-1"

    async def resume(self, thread_id: str) -> str:
        """Return the provided thread id."""
        self.resumed_threads.append(thread_id)
        return thread_id

    async def release(self, thread_id: str) -> None:
        """Record released sessions."""
        self.released_threads.append(thread_id)

    def steering_capability(self, thread_id: str) -> SubagentSteeringCapability:
        """Report a connection without steering by default."""
        return SubagentSteeringCapability(
            supported=False, connection_generation=1, reason="The agent connection does not advertise steering.",
        )

    async def steer(self, thread_id: str, text: str) -> SubagentSteeringResult:
        """Record a steering request that the fake never delivers."""
        self.steering_requests.append((thread_id, text))
        return SubagentSteeringResult("failed", "Not sent: steering is unsupported.", 1)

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


def _permission_update(permission_id: str, status: str = "pending") -> SubagentActivityUpdate:
    """Build a permission request, or its resolution when given another status."""
    options = (SubagentPermissionOption(option_id="once", name="Allow once", kind="allow_once"),)
    return SubagentActivityUpdate(
        SubagentActivityKind.PERMISSION,
        "Install dependency",
        tool_call_id=f"{permission_id}-tool",
        tool_status=status,
        permission_id=permission_id,
        permission_options=options if status == "pending" else (),
    )


def _read_activity_log(registry_path: Path, run_id: str) -> list[SubagentActivity]:
    """Read every saved line of one job's activity log beside its job records."""
    return AppendLog(registry_path / "activity", record_type=SubagentActivity).read(run_id)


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


def test_subagent_service_creates_activity_log_beside_job_records(tmp_path: Path) -> None:
    """Run activity is stored with job records, kept out of Git, and not loaded as a job record."""
    SubagentService(backends={}, registry=_registry(tmp_path / "jobs"))

    assert (tmp_path / "jobs" / "activity").is_dir()
    assert (tmp_path / "jobs" / "activity" / ".gitignore").read_text(encoding="utf-8") == "*\n!.gitignore\n"
    assert _registry(tmp_path / "jobs").list_all() == []

    # A project's own ignore rule is left alone.
    (tmp_path / "jobs" / "activity" / ".gitignore").write_text("*.jsonl\n", encoding="utf-8")
    SubagentService(backends={}, registry=_registry(tmp_path / "jobs"))
    assert (tmp_path / "jobs" / "activity" / ".gitignore").read_text(encoding="utf-8") == "*.jsonl\n"


def test_subagent_status_reports_the_active_runs_latest_activity(tmp_path: Path) -> None:
    """Managers see the active run's public activity instead of a separate raw capture."""

    async def run_dispatch() -> None:
        backend = _RunningStatusBackend()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))
        operations = SubagentOperations(service)
        idle = json.loads(await operations.get_subagent_status("developer"))
        assert idle["active_run_id"] is None
        assert idle["recent_activity"] == []

        job = await service.dispatch("developer", "implement the plan")
        await backend.prompt_started.wait()
        backend.status = lambda: SubagentStatus(  # type: ignore[method-assign]
            name="developer", type="acp", state="running", active_thread_id="thread-1",
        )
        for index in range(25):
            backend.emit_activity(
                SubagentActivityUpdate(SubagentActivityKind.TOOL, f"tool-{index}", tool_status="completed")
            )
        status = json.loads(await operations.get_subagent_status("developer"))
        assert status["active_run_id"] == job.run_id
        assert [item["message"] for item in status["recent_activity"]] == [f"tool-{index}" for index in range(5, 25)]
        assert "active_turn_reasoning" not in status

        backend.finish_prompt.set()
        await _wait_for_job(service, job.run_id)

    asyncio.run(run_dispatch())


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

            async def new(self, context: SubagentSessionContext | None = None) -> str:
                """Simulate conversation edits during asynchronous startup."""
                messages[0] = message.model_copy(update={"content": "Train a different model."})
                messages.append(ConversationMessage(author="user", content="A later message."))
                return await super().new(context)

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
    """Backend updates are associated with the active run, bounded in memory, and saved without drops."""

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
        # The 100th unsaved entry flushes a full batch instead of dropping the oldest entries.
        await wait_for_callbacks(event_bus)
        assert len(events) == 1
        full_batch = events[0].payload["activity"]
        assert isinstance(full_batch, list)
        assert [item["sequence"] for item in full_batch] == list(range(1, 101))
        assert full_batch[-1]["message"] == "tool-96"
        service._flush_activity(job.run_id)
        await wait_for_callbacks(event_bus)

        activity = service.list_job_activity(job.run_id)
        assert len(activity) == 100
        assert activity[0].message == "tool-5"
        assert activity[-1].message == "tool-104"
        assert all(item.run_id == job.run_id for item in activity)
        assert len(events) == 2
        event_activity = events[1].payload["activity"]
        assert isinstance(event_activity, list)
        assert event_activity[0]["message"] == "tool-97"
        assert event_activity[0]["sequence"] == 101
        assert event_activity[-1]["message"] == "tool-104"

        backend.emit_activity(SubagentActivityUpdate(SubagentActivityKind.TOOL, "final-tool", tool_status="completed"))
        backend.finish_prompt.set()
        await _wait_for_job(service, job.run_id)
        await wait_for_callbacks(event_bus)
        assert len(events) == 3
        final_activity = events[-1].payload["activity"]
        assert isinstance(final_activity, list)
        assert final_activity[0]["message"] == "final-tool"

        logged = AppendLog(tmp_path / "jobs" / "activity", record_type=SubagentActivity).read(job.run_id)
        assert [item.sequence for item in logged] == list(range(1, 110))
        assert logged[2].message == "First response"

    asyncio.run(run_dispatch())


def test_subagent_service_saves_growing_assistant_text_without_an_event_bus(tmp_path: Path) -> None:
    """Streamed text is saved again under its sequence, so the last saved line is current."""

    async def run_dispatch() -> None:
        backend = _RunningStatusBackend()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))

        job = await service.dispatch("developer", "implement the plan")
        await backend.prompt_started.wait()
        backend.emit_activity(SubagentActivityUpdate(SubagentActivityKind.ASSISTANT, "First "))
        service._flush_activity(job.run_id)
        backend.emit_activity(SubagentActivityUpdate(SubagentActivityKind.ASSISTANT, "response"))
        backend.emit_activity(SubagentActivityUpdate(SubagentActivityKind.TOOL, "Run tests", tool_status="completed"))
        backend.finish_prompt.set()
        await _wait_for_job(service, job.run_id)

        logged = AppendLog(tmp_path / "jobs" / "activity", record_type=SubagentActivity).read(job.run_id)
        assert [(item.sequence, item.message) for item in logged] == [
            (1, "First "),
            (1, "First response"),
            (2, "Run tests"),
        ]
        assert service.list_job_activity(job.run_id, limit=1)[0].message == "Run tests"

        # A restarted service reads the current state of each sequence from the log.
        restarted = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))
        assert [(item.sequence, item.message) for item in restarted.list_job_activity(job.run_id)] == [
            (1, "First response"),
            (2, "Run tests"),
        ]
        assert [item.sequence for item in restarted.list_job_activity(job.run_id, before=2)] == [1]
        with pytest.raises(ValueError, match="limit"):
            restarted.list_job_activity(job.run_id, limit=0)

    asyncio.run(run_dispatch())


def test_subagent_service_reads_damaged_activity_logs_without_failing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A damaged line costs only itself; an unreadable log is reported and read as empty."""
    job = SubagentJob(subagent="developer", prompt="implement the plan")
    _registry(tmp_path / "jobs").save(job)
    service = SubagentService(backends={}, registry=_registry(tmp_path / "jobs"))
    first, third = (
        SubagentActivity(
            run_id=job.run_id, thread_id="thread-1", sequence=sequence,
            kind=SubagentActivityKind.TOOL, message=f"step-{sequence}",
        )
        for sequence in (1, 3)
    )
    (tmp_path / "jobs" / "activity" / f"{job.run_id}.jsonl").write_text(
        f"{first.model_dump_json()}\n{{\n{third.model_dump_json()}\n", encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING):
        assert service.list_job_activity(job.run_id) == [first, third]
        assert "Skipped 1 unreadable line(s)" in caplog.text

        with patch.object(AppendLog, "read", side_effect=OSError("permission denied")):
            assert service.list_job_activity(job.run_id) == []
    assert "Unable to read saved activity" in caplog.text


def test_subagent_service_publishes_activity_when_saving_fails(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A failed activity write is logged and does not block events or job completion."""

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
        update = SubagentActivityUpdate(SubagentActivityKind.TOOL, "Run tests", tool_status="completed")
        with patch.object(AppendLog, "append", side_effect=OSError("disk full")):
            backend.emit_activity(update)
            backend.finish_prompt.set()
            await _wait_for_job(service, job.run_id)
        await wait_for_callbacks(event_bus)

        assert service.get_job(job.run_id).status is SubagentJobStatus.DONE
        batch = events[0].payload["activity"]
        assert isinstance(batch, list)
        assert [item["message"] for item in batch] == ["Run tests"]
        assert "Unable to save activity" in caplog.text

    asyncio.run(run_dispatch())


def test_restarted_service_pages_every_saved_entry_once(tmp_path: Path) -> None:
    """After a restart, paging back from the newest entries yields every saved entry once, in order."""

    async def run_dispatch() -> None:
        backend = _RunningStatusBackend()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))
        job = await service.dispatch("developer", "implement the plan")
        await backend.prompt_started.wait()
        backend.emit_activity(_permission_update("permission-1"))
        for chunk in ("Reading ", "the ", "plan."):
            backend.emit_activity(SubagentActivityUpdate(SubagentActivityKind.ASSISTANT, chunk))
            # Save each partial state, as timed flushes do while text streams.
            service._flush_activity(job.run_id)
        for index in range(250):
            backend.emit_activity(
                SubagentActivityUpdate(SubagentActivityKind.TOOL, f"tool-{index}", tool_status="completed")
            )
        for chunk in ("All ", "tests ", "pass."):
            backend.emit_activity(SubagentActivityUpdate(SubagentActivityKind.ASSISTANT, chunk))
        # Shut down as Arena does while the job still waits for its request.
        await service.stop_all()
        assert service.get_job(job.run_id).status is SubagentJobStatus.WAITING
        saved = _read_activity_log(tmp_path / "jobs", job.run_id)
        # Each partial state of the streamed entry was saved under the same sequence.
        assert [item.message for item in saved if item.sequence == 2] == [
            "Reading ", "Reading the ", "Reading the plan.",
        ]

        restarted = SubagentService(backends={"developer": _FakeBackend()}, registry=_registry(tmp_path / "jobs"))
        pages = [restarted.list_job_activity(job.run_id)]
        assert [item.sequence for item in pages[0]] == list(range(154, 254))
        while pages[-1]:
            pages.append(restarted.list_job_activity(job.run_id, before=pages[-1][0].sequence))
        entries = [item for page in reversed(pages) for item in page]

        assert [item.sequence for item in entries] == list(range(1, 254))
        assert entries[1].message == "Reading the plan."
        assert entries[-1].message == "All tests pass."
        # The unanswered request stays in history, but no process can answer it after a restart.
        assert (entries[0].permission_id, entries[0].tool_status) == ("permission-1", "pending")
        assert restarted.list_pending_permissions() == []
        assert restarted.list_pending_permissions(job.run_id) == []

    asyncio.run(run_dispatch())


def test_streamed_whitespace_extends_text_but_never_starts_an_entry(tmp_path: Path) -> None:
    """Whitespace between streamed chunks is saved exactly; whitespace alone adds no row."""

    async def run_dispatch() -> None:
        backend = _RunningStatusBackend()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))
        job = await service.dispatch("developer", "implement the plan")
        await backend.prompt_started.wait()

        for chunk in ("\n", "Plan:", "\n\n", "- run tests"):
            backend.emit_activity(SubagentActivityUpdate(SubagentActivityKind.ASSISTANT, chunk))
        backend.emit_activity(SubagentActivityUpdate(SubagentActivityKind.TOOL, "Run tests", tool_status="completed"))
        backend.emit_activity(SubagentActivityUpdate(SubagentActivityKind.ASSISTANT, "  "))
        backend.emit_activity(SubagentActivityUpdate(SubagentActivityKind.TOOL, "   "))
        backend.finish_prompt.set()
        await _wait_for_job(service, job.run_id)

        assert [(item.kind, item.message) for item in service.list_job_activity(job.run_id)] == [
            (SubagentActivityKind.ASSISTANT, "Plan:\n\n- run tests"),
            (SubagentActivityKind.TOOL, "Run tests"),
        ]

    asyncio.run(run_dispatch())


def test_long_activity_is_split_without_losing_text(tmp_path: Path) -> None:
    """Long streamed text continues in new entries; other long updates keep their end after a marker."""

    async def run_dispatch() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen("subagents.activity", events.append)
        backend = _RunningStatusBackend()
        service = SubagentService(
            backends={"developer": backend}, registry=_registry(tmp_path / "jobs"), event_bus=event_bus,
        )
        job = await service.dispatch("developer", "implement the plan")
        await backend.prompt_started.wait()

        text = " ".join(f"word-{index}" for index in range(2_000))[:9_000]
        # The second chunk crosses the limit and is longer than one entry by itself.
        for chunk in (text[:3_000], text[3_000:8_500], text[8_500:]):
            backend.emit_activity(SubagentActivityUpdate(SubagentActivityKind.ASSISTANT, chunk))
        title = "Run " + "x" * 5_000 + " final-step"
        backend.emit_activity(SubagentActivityUpdate(SubagentActivityKind.TOOL, title, tool_status="completed"))
        backend.finish_prompt.set()
        await _wait_for_job(service, job.run_id)
        await wait_for_callbacks(event_bus)

        activity = service.list_job_activity(job.run_id)
        assert [(item.sequence, item.kind) for item in activity] == [
            (1, SubagentActivityKind.ASSISTANT),
            (2, SubagentActivityKind.ASSISTANT),
            (3, SubagentActivityKind.ASSISTANT),
            (4, SubagentActivityKind.TOOL),
        ]
        assert [len(item.message) for item in activity[:3]] == [4_000, 4_000, 1_000]
        assert "".join(item.message for item in activity[:3]) == text
        tool_message = activity[3].message
        marker, tail = tool_message.split("] ", 1)
        assert len(tool_message) <= 4_000
        assert marker == f"[{len(title) - len(tail)} earlier characters omitted"
        assert title.endswith(tail)

        # The log and the published events carry the current state of every entry.
        saved = {item.sequence: item for item in _read_activity_log(tmp_path / "jobs", job.run_id)}
        published: dict[int, SubagentActivity] = {}
        for event in events:
            batch = event.payload["activity"]
            assert isinstance(batch, list)
            published.update((item["sequence"], SubagentActivity.model_validate(item)) for item in batch)
        assert [saved[item.sequence] for item in activity] == activity
        assert [published[item.sequence] for item in activity] == activity

    asyncio.run(run_dispatch())


def test_redispatched_run_continues_after_saved_activity(tmp_path: Path) -> None:
    """A run started again by recovery adds entries after its saved ones instead of replacing them."""

    async def run_test() -> None:
        registry = _registry(tmp_path / "jobs")
        job = _save_job(registry, thread_id="thread-1", submission_started=False)
        earlier = [
            SubagentActivity(
                run_id=job.run_id, thread_id="thread-1", sequence=sequence,
                kind=SubagentActivityKind.TOOL, message=f"earlier-{sequence}",
            )
            for sequence in (1, 2, 3)
        ]
        # The last saved line is sequence 2, so numbering must follow the highest sequence.
        updated = earlier[1].model_copy(update={"message": "earlier-2, updated"})
        AppendLog(tmp_path / "jobs" / "activity", record_type=SubagentActivity).append(job.run_id, [*earlier, updated])
        backend = _FakeBackend()
        backend.on_prompt = lambda: backend.emit_activity(
            SubagentActivityUpdate(SubagentActivityKind.TOOL, "later", tool_status="completed")
        )
        service = SubagentService(backends={"developer": backend}, registry=registry)

        await service.reconcile()
        await _wait_for_job(service, job.run_id)

        assert [(item.sequence, item.message) for item in service.list_job_activity(job.run_id)] == [
            (1, "earlier-1"), (2, "earlier-2, updated"), (3, "earlier-3"), (4, "later"),
        ]
        assert [item.sequence for item in _read_activity_log(tmp_path / "jobs", job.run_id)] == [1, 2, 3, 2, 4]

    asyncio.run(run_test())


def test_pending_permission_outlives_activity_eviction(tmp_path: Path) -> None:
    """A request stays pending, and its job waiting, after newer entries evict it from the live buffer."""

    async def run_dispatch() -> None:
        backend = _RunningStatusBackend()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))
        job = await service.dispatch("developer", "implement the plan")
        await backend.prompt_started.wait()
        backend.emit_activity(_permission_update("permission-1"))
        for index in range(150):
            backend.emit_activity(
                SubagentActivityUpdate(SubagentActivityKind.TOOL, f"tool-{index}", tool_status="completed")
            )
        # Resolving a later request recomputes the waiting state while the first remains open.
        backend.emit_activity(_permission_update("permission-2"))
        backend.emit_activity(_permission_update("permission-2", "allow_once"))

        assert all(item.permission_id != "permission-1" for item in service._activity_by_run[job.run_id])
        assert [item.permission_id for item in service.list_pending_permissions(job.run_id)] == ["permission-1"]
        assert [item.permission_id for item in service.list_pending_permissions()] == ["permission-1"]
        assert service.get_job(job.run_id).status is SubagentJobStatus.WAITING

        backend.emit_activity(_permission_update("permission-1", "allow_once"))
        assert service.list_pending_permissions() == []
        assert service.get_job(job.run_id).status is SubagentJobStatus.RUNNING
        backend.finish_prompt.set()
        await _wait_for_job(service, job.run_id)

    asyncio.run(run_dispatch())


@pytest.mark.parametrize(
    ("ending", "status"),
    [
        ("stop", SubagentJobStatus.CANCELLED),
        ("finish", SubagentJobStatus.DONE),
        ("backend_failure", SubagentJobStatus.FAIL),
    ],
)
def test_ending_a_job_clears_its_pending_permissions(
    tmp_path: Path, ending: str, status: SubagentJobStatus,
) -> None:
    """An ended job no longer reports an unanswered request as awaiting approval."""

    async def run_test() -> None:
        backend = _StoppableBackend()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))
        job = await service.dispatch("developer", "implement the plan")
        await backend.prompt_started.wait()
        backend.emit_activity(_permission_update("permission-1"))
        assert [item.run_id for item in service.list_pending_permissions()] == [job.run_id]

        if ending == "stop":
            await service.stop_thread("developer", "thread-1")
        elif ending == "finish":
            backend.finish_prompt.set()
            await _wait_for_job(service, job.run_id)
        else:
            _ = service._update_lifecycle(
                job.run_id, BackendObserved(status=SubagentJobStatus.FAIL, response="remote job failed"),
            )

        assert service.get_job(job.run_id).status is status
        # Experiment summaries derive awaiting approval from the unfiltered listing.
        assert service.list_pending_permissions() == []
        assert service.list_pending_permissions(job.run_id) == []
        # The unanswered request remains in the job's history.
        assert service.list_job_activity(job.run_id)[-1].tool_status == "pending"
        await service.stop_all()

    asyncio.run(run_test())


def test_stop_publishes_cancellation_when_saving_activity_fails(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A failed activity write while stopping still publishes the activity and the cancellation."""

    async def run_stop() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen("subagents.*", events.append)
        backend = _StoppableBackend()
        service = SubagentService(
            backends={"developer": backend}, registry=_registry(tmp_path / "jobs"), event_bus=event_bus,
        )
        job = await service.dispatch("developer", "implement the plan")
        await backend.prompt_started.wait()
        backend.emit_activity(SubagentActivityUpdate(SubagentActivityKind.TOOL, "Run tests", tool_status="in_progress"))

        with patch.object(AppendLog, "append", side_effect=OSError("disk full")):
            await service.stop_thread("developer", "thread-1")
        await wait_for_callbacks(event_bus)

        assert service.get_job(job.run_id).status is SubagentJobStatus.CANCELLED
        topics = [event.topic for event in events]
        assert (
            topics.index("subagents.activity")
            < topics.index("subagents.job-cancelled")
            < topics.index("subagents.job-stop")
        )
        assert [event.payload["run_id"] for event in events if isinstance(event, JobCancelled)] == [job.run_id]
        assert _read_activity_log(tmp_path / "jobs", job.run_id) == []

    with caplog.at_level(logging.WARNING):
        asyncio.run(run_stop())
    assert "Unable to save activity" in caplog.text


def test_stop_all_saves_activity_reported_while_backends_close(tmp_path: Path) -> None:
    """Shutdown saves pending activity and activity that arrives while backends close."""

    class ClosingBackend(_RunningStatusBackend):
        """Report a last update while closing, as an ACP agent can during shutdown."""

        async def close(self) -> None:
            """Emit cancellation activity before closing."""
            self.emit_activity(SubagentActivityUpdate(SubagentActivityKind.TOOL, "Run tests", tool_status="cancelled"))
            await super().close()

    async def run_stop() -> None:
        backend = ClosingBackend()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))
        job = await service.dispatch("developer", "implement the plan")
        await backend.prompt_started.wait()
        backend.emit_activity(SubagentActivityUpdate(SubagentActivityKind.TOOL, "Run tests", tool_status="in_progress"))

        await service.stop_all()

        saved = _read_activity_log(tmp_path / "jobs", job.run_id)
        assert [(item.sequence, item.tool_status) for item in saved] == [(1, "in_progress"), (2, "cancelled")]

    asyncio.run(run_stop())


def test_raw_agent_thoughts_stay_out_of_saved_activity(tmp_path: Path) -> None:
    """ACP thought text becomes one progress entry and never reaches the log or activity pages."""

    class StreamingConnection:
        """Stream session updates to the ACP client during a prompt, as an agent process does."""

        def __init__(self, backend: ACPSubagentBackend) -> None:
            self.backend = backend

        async def new_session(self, *, cwd: str) -> object:
            """Return a synthetic ACP session."""
            return SimpleNamespace(session_id="session-1")

        async def prompt(self, *, session_id: str, prompt: list[TextContentBlock]) -> object:
            """Send thoughts around a tool call and a reply, then end the turn."""
            for update in (
                AgentThoughtChunk(session_update="agent_thought_chunk", content=TextContentBlock(text="SECRET plan")),
                ToolCallStart(
                    session_update="tool_call",
                    tool_call_id="call-1",
                    title="Run focused tests",
                    kind="execute",
                    status="in_progress",
                ),
                AgentThoughtChunk(
                    session_update="agent_thought_chunk", content=TextContentBlock(text="More SECRET reasoning"),
                ),
                AgentMessageChunk(session_update="agent_message_chunk", content=TextContentBlock(text="Tests pass.")),
            ):
                await self.backend._client.session_update(session_id, update)
            return SimpleNamespace(stop_reason="end_turn")

    async def run_dispatch() -> None:
        backend = ACPSubagentBackend(
            name="developer",
            config=ACPSubagentConfig(type="acp", command="agent"),
            description="Developer agent",
        )
        backend._conn = StreamingConnection(backend)  # type: ignore[assignment]
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))

        job = await service.dispatch("developer", "Implement the plan.")
        await _wait_for_job(service, job.run_id)
        await service.close()

        log_bytes = (tmp_path / "jobs" / "activity" / f"{job.run_id}.jsonl").read_bytes()
        assert b"SECRET" not in log_bytes
        restarted = SubagentService(backends={}, registry=_registry(tmp_path / "jobs"))
        for activity in (service.list_job_activity(job.run_id), restarted.list_job_activity(job.run_id)):
            assert all("SECRET" not in item.message for item in activity)
            assert [(item.kind, item.message) for item in activity] == [
                (SubagentActivityKind.PROGRESS, "Agent is working"),
                (SubagentActivityKind.TOOL, "Run focused tests"),
                (SubagentActivityKind.ASSISTANT, "Tests pass."),
            ]
        assert service.get_job(job.run_id).response == "Tests pass."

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
        assert "Retry this work from the experiment." in (interrupted.response or "")
        assert "judge" not in (interrupted.response or "")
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


_JUDGE_SUBAGENT_ROW = {
    "name": "judge",
    "type": "acp",
    "resumable": False,
    "description": "Read-only ACP agent that reviews evaluated experiments for integrity.",
}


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
        _JUDGE_SUBAGENT_ROW,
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
        _JUDGE_SUBAGENT_ROW,
    ]


_JUDGE_URL = "http://127.0.0.1:57341/mcp-judge/"


class _JudgeBackend(_RunningStatusBackend):
    """Judge-like backend that opens a fresh session for every run."""

    name = "judge"
    resumable = False
    description = "Judge agent"

    def __init__(self) -> None:
        super().__init__()
        self.contexts: list[SubagentSessionContext | None] = []
        self.on_new: Callable[[SubagentSessionContext | None], None] | None = None
        self.new_gate: asyncio.Event | None = None
        self.new_error: BaseException | None = None
        self.prompt_error: BaseException | None = None
        self.stopped_threads: list[str] = []

    async def new(self, context: SubagentSessionContext | None = None) -> str:
        """Record the session context and open a new fake session."""
        self.contexts.append(context)
        if self.on_new is not None:
            self.on_new(context)
        if self.new_gate is not None:
            await self.new_gate.wait()
        if self.new_error is not None:
            raise self.new_error
        return f"judge-session-{len(self.contexts)}"

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Run until the test ends the review, then complete or fail it."""
        self.prompts.append((thread_id, message))
        self.prompt_started.set()
        await self.finish_prompt.wait()
        if self.prompt_error is not None:
            raise self.prompt_error
        return SubagentTurnResult(thread_id=thread_id, state="completed", output="Finished the review.")

    async def stop(self, thread_id: str) -> None:
        """Record stopped sessions."""
        self.stopped_threads.append(thread_id)


class _SteerableBackend(_RunningStatusBackend):
    """Fake ACP backend whose connection advertises steering."""

    def __init__(self, registry: Registry[SubagentJob] | None = None) -> None:
        super().__init__()
        self.registry = registry
        self.results: list[SubagentSteeringResult] = []
        self.steer_gate: asyncio.Event | None = None
        self.steer_started = asyncio.Event()
        self.saved_before_sending: list[list[tuple[str, str]]] = []

    def steering_capability(self, thread_id: str) -> SubagentSteeringCapability:
        """Advertise steering on connection generation 7."""
        return SubagentSteeringCapability(supported=True, connection_generation=7)

    async def steer(self, thread_id: str, text: str) -> SubagentSteeringResult:
        """Record what was saved before sending, then answer from the script."""
        self.steering_requests.append((thread_id, text))
        if self.registry is not None:
            self.saved_before_sending.append([
                (delivery.message_id, delivery.outcome)
                for job in self.registry.list_all()
                for delivery in job.steering
            ])
        self.steer_started.set()
        if self.steer_gate is not None:
            await self.steer_gate.wait()
        return self.results.pop(0) if self.results else SubagentSteeringResult("injected", None, 7)


@pytest.fixture
def session_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create isolated session directories under the test's own AGENT_ROOT."""
    agent_root = tmp_path / "agent-root"
    monkeypatch.setattr(arena_config, "AGENT_ROOT", agent_root)
    root = agent_root / "judge-sessions"
    root.mkdir(parents=True)
    return Path(os.path.realpath(root))


def _judge_service(
    tmp_path: Path,
    backend: _JudgeBackend,
    *,
    event_bus: EventBus | None = None,
    judge_mcp_url: str | None = _JUDGE_URL,
    extra_backends: dict[str, _FakeBackend] | None = None,
) -> SubagentService:
    """Build a service whose judge reaches a fixed judge endpoint."""
    return SubagentService(
        backends={"judge": backend, **(extra_backends or {})},
        registry=_registry(tmp_path / "jobs"),
        event_bus=event_bus,
        workspace_root=tmp_path,
        judge_mcp_url=judge_mcp_url,
    )


async def _dispatch_judge(service: SubagentService, **overrides: object) -> SubagentJob:
    """Dispatch a judge review the way the experiment service does."""
    return await service.dispatch(  # type: ignore[arg-type]
        "judge",
        "Review the evaluated policy.",
        messages=[ConversationMessage(author="user", content="Train a base-stock policy.")],
        experiment_id="experiment-1",
        run_dir=Path("runs/a"),
        src_dir=Path("src/a"),
        launch_metadata={"evaluation_run_id": "evaluation-run-1"},
        **overrides,
    )


def _token(context: SubagentSessionContext | None) -> str:
    """Return the judge credential that a session context carries."""
    assert context is not None
    (server,) = context.mcp_servers
    ((header, token),) = server.headers
    assert header == JUDGE_TOKEN_HEADER
    return token


async def _wait_until(predicate: Callable[[], bool]) -> None:
    """Wait for background work to reach an observable state."""
    for _ in range(200):
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition was not reached")


def test_judge_dispatch_saves_its_job_and_credential_before_the_session(
    tmp_path: Path, session_root: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """The job exists and the credential resolves while the session starts; the secret is never saved."""
    tokens: list[str] = []

    async def scenario() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen("subagents.*", events.append)
        backend = _JudgeBackend()
        service = _judge_service(tmp_path, backend, event_bus=event_bus)
        observed: dict[str, object] = {}

        def inspect_dispatch(context: SubagentSessionContext | None) -> None:
            (saved,) = service.list_jobs()
            observed.update(saved=saved, resolved=service.resolve_judge_token(_token(context)))

        backend.on_new = inspect_dispatch
        job = await _dispatch_judge(service)
        (context,) = backend.contexts
        token = _token(context)
        tokens.append(token)
        assert context is not None and context.cwd is not None

        saved = observed["saved"]
        assert isinstance(saved, SubagentJob)
        assert (saved.run_id, saved.status, saved.thread_id) == (job.run_id, SubagentJobStatus.PENDING, None)
        assert saved.session_cwd == str(context.cwd)
        assert observed["resolved"] == job.run_id
        assert context.cwd.is_dir()
        assert context.cwd.parent == session_root
        assert context.cwd.name.startswith("arena-judge-")
        (server,) = context.mcp_servers
        assert (server.name, server.url) == ("arena_judge", _JUDGE_URL)
        assert context.title is not None and job.run_id in context.title
        assert job.thread_id == "judge-session-1"
        assert job.launch_metadata["experiment_job_role"] == "judge"
        assert service.resolve_judge_token(token) == job.run_id
        assert service.resolve_judge_token("not-a-credential") is None
        assert service.resolve_judge_token(None) is None

        await backend.prompt_started.wait()
        backend.finish_prompt.set()
        await _wait_for_job(service, job.run_id)
        await _wait_until(lambda: not context.cwd.exists())
        await wait_for_callbacks(event_bus)

        assert service.resolve_judge_token(token) is None
        assert backend.released_threads == ["judge-session-1"]
        assert [event.topic for event in events if event.topic != "subagents.activity"] == [
            "subagents.job-scheduled", "subagents.job-start", "subagents.job-end",
        ]
        stored = "".join(path.read_text(encoding="utf-8") for path in (tmp_path / "jobs").glob("*.json"))
        assert token not in stored
        assert all(token not in json.dumps(event.payload, default=str) for event in events)
        assert token not in service.get_job(job.run_id).model_dump_json()
        await service.stop_all()

    with caplog.at_level(logging.DEBUG):
        asyncio.run(scenario())
    assert "Scheduled subagent job" in caplog.text
    assert tokens and tokens[0] not in caplog.text


def test_judge_runs_never_resume_or_reuse_a_session(tmp_path: Path, session_root: Path) -> None:
    """Every review gets its own session, directory, and credential."""

    async def scenario() -> None:
        backend = _JudgeBackend()
        service = _judge_service(tmp_path, backend)
        first = await _dispatch_judge(service)
        backend.finish_prompt.set()
        await _wait_for_job(service, first.run_id)
        second = await _dispatch_judge(service)
        await _wait_for_job(service, second.run_id)

        assert backend.resumed_threads == []
        assert (first.thread_id, second.thread_id) == ("judge-session-1", "judge-session-2")
        first_context, second_context = backend.contexts
        assert first_context is not None and second_context is not None
        assert first_context.cwd != second_context.cwd
        assert _token(first_context) != _token(second_context)
        with pytest.raises(ValueError, match="does not accept a thread_id"):
            await _dispatch_judge(service, thread_id=first.thread_id)
        interrupted = SubagentJob(
            subagent="judge",
            thread_id="judge-session-9",
            status=SubagentJobStatus.INTERRUPTED,
            launch_metadata={"experiment_id": "experiment-1"},
        )
        service._registry.save(interrupted)
        with pytest.raises(ValueError, match="cannot be continued"):
            await service.continue_interrupted_job(interrupted.run_id)
        assert len(backend.contexts) == 2
        await service.stop_all()

    asyncio.run(scenario())


def test_judge_dispatch_requires_the_judge_endpoint(tmp_path: Path, session_root: Path) -> None:
    """Without the endpoint URL, no job, directory, or session is created."""
    backend = _JudgeBackend()
    service = _judge_service(tmp_path, backend, judge_mcp_url=None)

    with pytest.raises(RuntimeError, match="judge_mcp_url"):
        asyncio.run(_dispatch_judge(service))

    assert service.list_jobs() == []
    assert backend.contexts == []
    assert list(session_root.iterdir()) == []


@pytest.mark.parametrize("leaks_token", [False, True])
def test_judge_session_failure_fails_the_job_and_releases_everything(
    tmp_path: Path, session_root: Path, leaks_token: bool,
) -> None:
    """A session that cannot start fails its saved job, publishes the end, and never keeps the secret."""

    async def scenario() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen("subagents.*", events.append)
        backend = _JudgeBackend()
        service = _judge_service(tmp_path, backend, event_bus=event_bus)
        tokens: list[str] = []

        def fail_session(context: SubagentSessionContext | None) -> None:
            tokens.append(_token(context))
            detail = f"rejected header {tokens[0]}" if leaks_token else "adapter exited"
            backend.new_error = RuntimeError(detail)

        backend.on_new = fail_session
        with pytest.raises(RuntimeError) as raised:
            await _dispatch_judge(service)
        await wait_for_callbacks(event_bus)

        (job,) = service.list_jobs()
        assert job.status is SubagentJobStatus.FAIL
        assert job.response is not None and "session could not start" in job.response
        assert tokens[0] not in job.response
        assert tokens[0] not in str(raised.value)
        assert ("[redacted]" in job.response) is leaks_token
        assert service.resolve_judge_token(tokens[0]) is None
        assert list(session_root.iterdir()) == []
        assert backend.prompts == []
        assert [(event.topic, event.payload["status"]) for event in events] == [("subagents.job-end", "FAIL")]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("ending", "status", "superseded"),
    [
        ("finish", SubagentJobStatus.DONE, False),
        ("fail", SubagentJobStatus.FAIL, False),
        ("stop", SubagentJobStatus.CANCELLED, False),
        ("supersede", SubagentJobStatus.CANCELLED, True),
        ("stop_run", SubagentJobStatus.CANCELLED, True),
    ],
)
def test_judge_run_resources_end_with_the_run(
    tmp_path: Path, session_root: Path, ending: str, status: SubagentJobStatus, superseded: bool,
) -> None:
    """Every terminal path revokes the credential, releases the session, and deletes the directory."""

    async def scenario() -> None:
        event_bus = EventBus()
        backend = _JudgeBackend()
        service = _judge_service(tmp_path, backend, event_bus=event_bus)
        flags_at_cancellation: list[bool] = []
        event_bus.listen(
            JobCancelled.topic,
            lambda event: flags_at_cancellation.append(service.get_job(str(event.payload["run_id"])).superseded),
        )
        job = await _dispatch_judge(service)
        assert job.thread_id is not None
        (context,) = backend.contexts
        assert context is not None and context.cwd is not None
        token = _token(context)
        await backend.prompt_started.wait()

        if ending == "finish":
            backend.finish_prompt.set()
            await _wait_for_job(service, job.run_id)
        elif ending == "fail":
            backend.prompt_error = RuntimeError("model unavailable")
            backend.finish_prompt.set()
            await _wait_for_job(service, job.run_id)
        elif ending == "stop_run":
            await service.stop_run(job.run_id, superseded=True)
        else:
            await service.stop_thread("judge", job.thread_id, superseded=ending == "supersede")
        await _wait_until(lambda: not context.cwd.exists())
        await wait_for_callbacks(event_bus)

        ended = service.get_job(job.run_id)
        assert ended.status is status
        assert ended.superseded is superseded
        assert service.resolve_judge_token(token) is None
        assert backend.released_threads == [job.thread_id]
        if status is SubagentJobStatus.CANCELLED:
            assert backend.stopped_threads == [job.thread_id]
            assert flags_at_cancellation == [superseded]
            assert (ended.response or "").startswith("superseded" if superseded else "cancelled by stop_subagent")
        await service.stop_all()

    asyncio.run(scenario())


def test_stop_run_cancels_a_judge_whose_session_is_still_starting(tmp_path: Path, session_root: Path) -> None:
    """A run stopped during session creation never runs; its session is released once created."""

    async def scenario() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen("subagents.*", events.append)
        backend = _JudgeBackend()
        backend.new_gate = asyncio.Event()
        service = _judge_service(tmp_path, backend, event_bus=event_bus)
        flags_at_cancellation: list[bool] = []
        event_bus.listen(
            JobCancelled.topic,
            lambda event: flags_at_cancellation.append(service.get_job(str(event.payload["run_id"])).superseded),
        )

        dispatch = asyncio.create_task(_dispatch_judge(service))
        await _wait_until(lambda: bool(backend.contexts))
        (context,) = backend.contexts
        assert context is not None and context.cwd is not None
        token = _token(context)
        (pending,) = service.list_jobs()
        assert pending.thread_id is None

        await service.stop_run(pending.run_id, superseded=True)
        stopped = service.get_job(pending.run_id)
        assert (stopped.status, stopped.superseded) == (SubagentJobStatus.CANCELLED, True)
        assert service.resolve_judge_token(token) is None
        assert not context.cwd.exists()

        backend.new_gate.set()
        with pytest.raises(SubagentRunStoppedError):
            await dispatch
        await wait_for_callbacks(event_bus)

        assert backend.released_threads == ["judge-session-1"]
        assert backend.prompts == []
        assert service.get_job(pending.run_id).status is SubagentJobStatus.CANCELLED
        assert flags_at_cancellation == [True]
        assert [event.topic for event in events] == ["subagents.job-cancelled", "subagents.job-stop"]
        # Stopping a run that already ended changes nothing.
        await service.stop_run(pending.run_id)
        await service.stop_all()

    asyncio.run(scenario())


def test_stop_all_releases_live_judge_runs_and_refuses_new_work(tmp_path: Path, session_root: Path) -> None:
    """Shutdown revokes credentials and deletes directories, then rejects dispatch and steering."""

    async def scenario() -> None:
        backend = _JudgeBackend()
        developer = _FakeBackend()
        service = _judge_service(tmp_path, backend, extra_backends={"developer": developer})
        job = await _dispatch_judge(service)
        await backend.status_checked.wait()
        (context,) = backend.contexts
        assert context is not None and context.cwd is not None
        token = _token(context)

        await service.stop_all()

        assert not context.cwd.exists()
        assert service.resolve_judge_token(token) is None
        assert backend.released_threads == [job.thread_id]
        assert backend.closed and developer.closed
        # The run is left for the next reconciliation to interrupt.
        assert service.get_job(job.run_id).status is SubagentJobStatus.RUNNING
        with pytest.raises(SubagentServiceClosingError):
            await service.dispatch("developer", "More work.")
        with pytest.raises(SubagentServiceClosingError):
            await _dispatch_judge(service)
        with pytest.raises(SubagentServiceClosingError):
            await service.steer(job.run_id, message_id="message-1", content="Hello")
        assert service.steering_status(job.run_id).reason == "Arena is shutting down."
        assert len(backend.contexts) == 1
        assert developer.prompts == []

    asyncio.run(scenario())


def test_judge_dispatch_interrupted_by_shutdown_releases_its_new_session(tmp_path: Path, session_root: Path) -> None:
    """A session created after shutdown began is released and its backend closed again."""

    async def scenario() -> None:
        backend = _JudgeBackend()
        backend.new_gate = asyncio.Event()
        service = _judge_service(tmp_path, backend)
        dispatch = asyncio.create_task(_dispatch_judge(service))
        await _wait_until(lambda: bool(backend.contexts))
        (context,) = backend.contexts
        assert context is not None and context.cwd is not None

        await service.stop_all()
        backend.closed = False
        backend.new_gate.set()
        with pytest.raises(SubagentServiceClosingError):
            await dispatch

        (job,) = service.list_jobs()
        assert job.status is SubagentJobStatus.FAIL
        assert "shutting down" in (job.response or "")
        assert backend.released_threads == ["judge-session-1"]
        assert backend.closed
        assert not context.cwd.exists()
        assert backend.prompts == []

    asyncio.run(scenario())


def test_reconcile_interrupts_judge_runs_and_removes_their_directories(tmp_path: Path, session_root: Path) -> None:
    """Restarted judge runs are interrupted, never redispatched, and only Arena's directories are deleted."""

    def leftover_dir() -> Path:
        return Path(os.path.realpath(tempfile.mkdtemp(prefix="arena-judge-", dir=session_root)))

    async def scenario() -> None:
        registry = _registry(tmp_path / "jobs")
        running_dir, unsubmitted_dir, finished_dir = leftover_dir(), leftover_dir(), leftover_dir()
        unrelated_dir = tmp_path / "arena-judge-unrelated"
        unrelated_dir.mkdir()
        metadata: dict[str, object] = {"experiment_id": "experiment-1", "experiment_job_role": "judge"}
        running = SubagentJob(
            subagent="judge", thread_id="judge-session-1", status=SubagentJobStatus.RUNNING,
            launch_metadata=metadata, session_cwd=str(running_dir),
        )
        # Without an experiment, an unsubmitted judge job still must not start a session again.
        unsubmitted = SubagentJob(
            subagent="judge", submission_started=False, session_cwd=str(unsubmitted_dir),
        )
        finished = SubagentJob(
            subagent="judge", thread_id="judge-session-2", status=SubagentJobStatus.DONE,
            launch_metadata=metadata, session_cwd=str(finished_dir),
        )
        edited = SubagentJob(
            subagent="judge", thread_id="judge-session-3", status=SubagentJobStatus.DONE,
            launch_metadata=metadata, session_cwd=str(unrelated_dir),
        )
        for job in (running, unsubmitted, finished, edited):
            registry.save(job)
        backend = _JudgeBackend()
        service = _judge_service(tmp_path, backend)

        await service.reconcile()
        await service._wait_for_cleanup()

        for job in (running, unsubmitted):
            interrupted = service.get_job(job.run_id)
            assert interrupted.status is SubagentJobStatus.INTERRUPTED
            assert "Retry this work from the experiment." in (interrupted.response or "")
        assert service.get_job(finished.run_id).status is SubagentJobStatus.DONE
        assert backend.contexts == []
        assert backend.prompts == []
        assert not running_dir.exists() and not unsubmitted_dir.exists() and not finished_dir.exists()
        assert unrelated_dir.is_dir()

    asyncio.run(scenario())


def test_reconcile_marks_pending_steering_unconfirmed(tmp_path: Path) -> None:
    """A delivery left pending by a previous process is unconfirmed, never resent."""
    registry = _registry(tmp_path / "jobs")
    job = SubagentJob(
        subagent="developer",
        thread_id="thread-1",
        status=SubagentJobStatus.DONE,
        steering=[
            SteeringDelivery(message_id="message-1", content="Use fewer seeds."),
            SteeringDelivery(message_id="message-2", content="Log costs.", outcome="injected"),
        ],
    )
    registry.save(job)
    service = SubagentService(backends={"developer": _FakeBackend()}, registry=registry)

    asyncio.run(service.reconcile())

    pending, injected = service.get_job(job.run_id).steering
    assert pending.outcome == "unconfirmed"
    assert pending.reason is not None and "restarted" in pending.reason
    assert injected == job.steering[1]


@pytest.mark.parametrize("superseded", [False, True])
def test_stop_thread_records_superseded_before_publishing(tmp_path: Path, superseded: bool) -> None:
    """Superseded stops are marked on the job that subscribers read when the cancellation arrives."""

    async def scenario() -> None:
        event_bus = EventBus()
        backend = _StoppableBackend()
        service = SubagentService(
            backends={"developer": backend}, registry=_registry(tmp_path / "jobs"), event_bus=event_bus,
        )
        flags: list[bool] = []
        event_bus.listen(
            JobCancelled.topic, lambda event: flags.append(service.get_job(str(event.payload["run_id"])).superseded),
        )
        job = await service.dispatch("developer", "Implement the plan.")
        await backend.prompt_started.wait()

        await service.stop_thread("developer", "thread-1", superseded=superseded)
        await wait_for_callbacks(event_bus)

        assert service.get_job(job.run_id).superseded is superseded
        assert flags == [superseded]

    asyncio.run(scenario())


def test_steering_status_explains_unavailable_runs(tmp_path: Path) -> None:
    """Only running ACP runs on a steering connection are steerable."""

    async def scenario() -> None:
        registry = _registry(tmp_path / "jobs")
        backend = _SteerableBackend()
        plain = _RunningStatusBackend()
        service = SubagentService(backends={"developer": backend, "reviewer": plain}, registry=registry)
        evaluation = _save_job(
            registry, subagent="evaluator", thread_id="evaluation-1", status=SubagentJobStatus.RUNNING,
        )
        job = await service.dispatch("developer", "Implement the plan.")
        assert service.steering_status(job.run_id) == SubagentSteeringCapability(
            supported=False, reason="The run is not running.",
        )
        await backend.status_checked.wait()
        assert service.steering_status(job.run_id) == SubagentSteeringCapability(
            supported=True, connection_generation=7,
        )
        other = await service.dispatch("reviewer", "Review the plan.")
        await plain.status_checked.wait()
        assert service.steering_status(other.run_id).reason == "The agent connection does not advertise steering."
        evaluator_status = service.steering_status(evaluation.run_id)
        assert evaluator_status.supported is False
        assert "process evaluator" in (evaluator_status.reason or "")
        backend.finish_prompt.set()
        await _wait_for_job(service, job.run_id)
        assert service.steering_status(job.run_id).reason == "The run is not running."
        plain.finish_prompt.set()
        await _wait_for_job(service, other.run_id)

    asyncio.run(scenario())


def test_steer_saves_the_delivery_before_sending_and_is_idempotent(tmp_path: Path) -> None:
    """The pending record precedes the send, the outcome replaces it, and a repeat sends nothing."""

    async def scenario() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen("subagents.job-steering", events.append)
        registry = _registry(tmp_path / "jobs")
        backend = _SteerableBackend(registry)
        service = SubagentService(backends={"developer": backend}, registry=registry, event_bus=event_bus)
        job = await service.dispatch(
            "developer", "Implement the plan.", launch_metadata={"experiment_id": "experiment-1"},
        )
        await backend.status_checked.wait()

        delivery = await service.steer(job.run_id, message_id="message-1", content="Keep the public API.")
        repeated = await service.steer(job.run_id, message_id="message-1", content="Keep the public API.")

        assert backend.saved_before_sending == [[("message-1", "pending")]]
        assert (delivery.outcome, delivery.reason, delivery.connection_generation) == ("injected", None, 7)
        assert repeated == delivery
        assert backend.steering_requests == [("thread-1", "Keep the public API.")]
        assert service.get_job(job.run_id).steering == [delivery]
        await wait_for_callbacks(event_bus)
        assert [event.payload["delivery"]["outcome"] for event in events] == ["pending", "injected"]  # type: ignore[index]
        assert {event.payload["experiment_id"] for event in events} == {"experiment-1"}
        with pytest.raises(ValueError, match="nonblank"):
            await service.steer(job.run_id, message_id="message-2", content="   ")

        backend.finish_prompt.set()
        await _wait_for_job(service, job.run_id)
        with pytest.raises(SubagentSteeringError, match="not running"):
            await service.steer(job.run_id, message_id="message-3", content="Too late.")
        assert service.get_job(job.run_id).steering == [delivery]

    asyncio.run(scenario())


def test_steering_keeps_message_order_per_session(tmp_path: Path) -> None:
    """A second message waits until the first one's delivery has an outcome."""

    async def scenario() -> None:
        backend = _SteerableBackend()
        backend.steer_gate = asyncio.Event()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))
        job = await service.dispatch("developer", "Implement the plan.")
        await backend.status_checked.wait()

        first = asyncio.create_task(service.steer(job.run_id, message_id="message-1", content="First"))
        await backend.steer_started.wait()
        second = asyncio.create_task(service.steer(job.run_id, message_id="message-2", content="Second"))
        await asyncio.sleep(0.05)
        assert backend.steering_requests == [("thread-1", "First")]
        backend.steer_gate.set()
        await asyncio.gather(first, second)

        assert backend.steering_requests == [("thread-1", "First"), ("thread-1", "Second")]
        assert [delivery.message_id for delivery in service.get_job(job.run_id).steering] == ["message-1", "message-2"]
        backend.finish_prompt.set()
        await _wait_for_job(service, job.run_id)

    asyncio.run(scenario())


def test_stopping_is_never_blocked_by_a_delivery_in_progress(tmp_path: Path) -> None:
    """A stop proceeds while steering waits; the original run keeps its outcome and later messages fail."""

    async def scenario() -> None:
        backend = _SteerableBackend()
        backend.steer_gate = asyncio.Event()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))
        job = await service.dispatch("developer", "Implement the plan.")
        await backend.status_checked.wait()
        first = asyncio.create_task(service.steer(job.run_id, message_id="message-1", content="First"))
        await backend.steer_started.wait()
        second = asyncio.create_task(service.steer(job.run_id, message_id="message-2", content="Second"))
        await asyncio.sleep(0)

        await asyncio.wait_for(service.stop_thread("developer", "thread-1"), timeout=1)
        assert service.get_job(job.run_id).status is SubagentJobStatus.CANCELLED
        backend.steer_gate.set()

        assert (await first).outcome == "injected"
        with pytest.raises(SubagentSteeringError, match="not running"):
            await second
        assert [delivery.message_id for delivery in service.get_job(job.run_id).steering] == ["message-1"]
        assert backend.steering_requests == [("thread-1", "First")]

    asyncio.run(scenario())


def test_unconfirmed_steering_records_the_late_outcome(tmp_path: Path) -> None:
    """An answer that arrives after the bounded wait replaces the unconfirmed record."""

    async def scenario() -> None:
        backend = _SteerableBackend()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))
        job = await service.dispatch("developer", "Implement the plan.")
        await backend.status_checked.wait()
        late: asyncio.Future[SubagentSteeringResult] = asyncio.get_running_loop().create_future()
        backend.results = [
            SubagentSteeringResult("unconfirmed", "No answer within 30 seconds.", 7, late_result=late),
        ]

        delivery = await service.steer(job.run_id, message_id="message-1", content="Log costs.")
        assert (delivery.outcome, delivery.reason) == ("unconfirmed", "No answer within 30 seconds.")
        late.set_result(SubagentSteeringResult("injected", None, 7))
        await _wait_until(lambda: service.get_job(job.run_id).steering[0].outcome == "injected")

        backend.finish_prompt.set()
        await _wait_for_job(service, job.run_id)

    asyncio.run(scenario())


def test_cancelled_steering_request_still_records_its_outcome(tmp_path: Path) -> None:
    """A caller that gives up does not leave the delivery pending."""

    async def scenario() -> None:
        backend = _SteerableBackend()
        backend.steer_gate = asyncio.Event()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))
        job = await service.dispatch("developer", "Implement the plan.")
        await backend.status_checked.wait()

        caller = asyncio.create_task(service.steer(job.run_id, message_id="message-1", content="Log costs."))
        await backend.steer_started.wait()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        assert service.get_job(job.run_id).steering[0].outcome == "pending"
        backend.steer_gate.set()
        await _wait_until(lambda: service.get_job(job.run_id).steering[0].outcome == "injected")

        backend.finish_prompt.set()
        await _wait_for_job(service, job.run_id)

    asyncio.run(scenario())


def test_resumed_dispatch_omits_messages_injected_by_steering(tmp_path: Path) -> None:
    """A resumed session is not sent again what live steering already injected into it."""

    async def scenario() -> None:
        backend = _SteerableBackend()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))
        arguments = {"experiment_id": "experiment-1", "run_dir": Path("runs/a"), "src_dir": Path("src/a")}
        initial = ConversationMessage(author="user", content="Train it.")
        first = await service.dispatch("developer", messages=[initial], **arguments)
        await backend.status_checked.wait()
        steered = ConversationMessage(author="user", content="Use the smaller model.")
        unconfirmed = ConversationMessage(author="user", content="Also log costs.")
        assert (await service.steer(first.run_id, message_id=steered.id, content=steered.content)).outcome == "injected"
        backend.results = [SubagentSteeringResult("unconfirmed", "No answer within 30 seconds.", 7)]
        await service.steer(first.run_id, message_id=unconfirmed.id, content=unconfirmed.content)
        backend.finish_prompt.set()
        await _wait_for_job(service, first.run_id)

        final = ConversationMessage(
            id=f"worker:{first.run_id}", author="developer", content="Done.", run_id=first.run_id,
        )
        follow_up = ConversationMessage(author="user", content="Now tune it.")
        history = [initial, steered, unconfirmed, final, follow_up]
        second = await service.dispatch("developer", messages=history, **arguments)
        await _wait_for_job(service, second.run_id)

        assert second.thread_id == first.thread_id
        assert second.messages == [unconfirmed, follow_up]
        await service.stop_all()

    asyncio.run(scenario())


@pytest.mark.parametrize("late", [False, True])
def test_a_turn_the_agent_started_for_steering_keeps_its_thread_busy_until_stopped(tmp_path: Path, late: bool) -> None:
    """Arena never prompts a session that may still run a turn it does not own, and never replays that message."""

    async def scenario() -> None:
        backend = _SteerableBackend()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))
        arguments = {"experiment_id": "experiment-1", "run_dir": Path("runs/a"), "src_dir": Path("src/a")}
        initial = ConversationMessage(author="user", content="Train it.")
        first = await service.dispatch("developer", messages=[initial], **arguments)
        await backend.status_checked.wait()
        steered = ConversationMessage(author="user", content="Also log costs.")
        if late:
            answer: asyncio.Future[SubagentSteeringResult] = asyncio.get_running_loop().create_future()
            backend.results = [SubagentSteeringResult("unconfirmed", "No answer yet.", 7, late_result=answer)]
        else:
            backend.results = [SubagentSteeringResult("startedNewTurn", None, 7)]
        await service.steer(first.run_id, message_id=steered.id, content=steered.content)
        backend.finish_prompt.set()
        await _wait_for_job(service, first.run_id)
        assert first.thread_id is not None
        if late:
            assert not service.has_unowned_turn("developer", first.thread_id)
            answer.set_result(SubagentSteeringResult("startedNewTurn", None, 7))
            await _wait_until(lambda: service.get_job(first.run_id).steering[0].outcome == "startedNewTurn")
        assert service.has_unowned_turn("developer", first.thread_id)

        follow_up = ConversationMessage(author="user", content="Now tune it.")
        history = [initial, steered, follow_up]
        with pytest.raises(SubagentThreadBusyError, match="stop_subagent") as busy:
            await service.dispatch("developer", messages=history, **arguments)
        assert busy.value.unowned_turn

        await service.stop_thread("developer", first.thread_id)
        assert not service.has_unowned_turn("developer", first.thread_id)
        second = await service.dispatch("developer", messages=history, **arguments)
        await _wait_for_job(service, second.run_id)

        assert second.thread_id == first.thread_id
        assert second.messages == [follow_up]
        await service.stop_all()

    asyncio.run(scenario())


def test_judge_activity_during_session_setup_reaches_its_run(tmp_path: Path, session_root: Path) -> None:
    """Updates that the agent sends while Arena configures the session, such as MCP startup failures, are kept."""

    async def scenario() -> None:
        backend = _JudgeBackend()

        def setup_activity(context: SubagentSessionContext | None) -> None:
            assert context is not None and context.on_created is not None and backend.activity_sink is not None
            session_id = f"judge-session-{len(backend.contexts)}"
            context.on_created(session_id)
            backend.activity_sink(
                session_id,
                SubagentActivityUpdate(
                    SubagentActivityKind.TOOL, "mcp__arena_judge__startup failed", tool_status="failed",
                ),
            )

        backend.on_new = setup_activity
        service = _judge_service(tmp_path, backend)

        started = await _dispatch_judge(service)
        assert [item.message for item in service.list_job_activity(started.run_id)] == [
            "mcp__arena_judge__startup failed",
        ]
        backend.finish_prompt.set()
        await _wait_for_job(service, started.run_id)

        backend.new_error = RuntimeError("ACP session creation failed")
        with pytest.raises(RuntimeError, match="ACP session creation failed"):
            await _dispatch_judge(service)
        (failed,) = [job for job in service.list_jobs() if job.status is SubagentJobStatus.FAIL]
        assert [item.message for item in service.list_job_activity(failed.run_id)] == [
            "mcp__arena_judge__startup failed",
        ]
        assert ("judge", "judge-session-2") not in service._active_runs_by_thread
        await service.stop_all()

    asyncio.run(scenario())


def test_judge_sessions_live_in_a_private_directory_under_the_agent_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """Judge working directories are created where sandboxed agents cannot usually write, with a warning otherwise."""
    agent_root = tmp_path / "home" / ".inventory-agent"
    monkeypatch.setattr(arena_config, "AGENT_ROOT", agent_root)
    monkeypatch.delenv("TMPDIR", raising=False)
    project = Path("/nonexistent-project")

    root = subagent_service_module._temporary_root()

    assert root == Path(os.path.realpath(agent_root / "judge-sessions"))
    assert root.stat().st_mode & 0o777 == 0o700
    with caplog.at_level(logging.WARNING):
        subagent_service_module._warn_if_session_root_is_shared(project)
        assert not any("the project root" in record.getMessage() for record in caplog.records)
        subagent_service_module._warn_if_session_root_is_shared(tmp_path)
    assert any("inside the project root" in record.getMessage() for record in caplog.records)
