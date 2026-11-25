# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for subagent registry and service behavior."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from acp.schema import AgentMessageChunk, AgentThoughtChunk, TextContentBlock, ToolCallStart

from eventbus_test_utils import wait_for_callbacks
from inventory_arena import config as inventory_config
from inventory_arena.config import SUBAGENT_DESCRIPTIONS, ACPSubagentConfig, SubagentsConfig
from inventory_arena.services.eventbus import AssistantEvent, EventBus
from inventory_arena.services.experiments.conversation import ConversationMessage
from inventory_arena.services.registry import AppendLog, Registry
from inventory_arena.services.subagents import (
    ARENA_TOKEN_HEADER,
    ACPSubagentBackend,
    SubagentActivity,
    SubagentActivityKind,
    SubagentActivitySink,
    SubagentActivityUpdate,
    SubagentJob,
    SubagentJobStatus,
    SubagentNotConnectedError,
    SubagentPermissionOption,
    SubagentService,
    SubagentSessionContext,
    SubagentStatus,
    SubagentThreadBusyError,
    SubagentTurnResult,
)
from inventory_arena.services.subagents.backends import SubagentReconciliation, SubagentReconciliationAction
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessBackend
from inventory_arena.services.subagents.backends.evaluation.contract import EvaluationRequest
from inventory_arena.services.subagents.backends.protocol import SubagentTurnState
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
    isolated = False
    arena_mcp: str | None = None
    response_cache: Path | None = None
    description = "Developer agent"

    def __init__(self, *, fail: bool = False, on_prompt: Callable[[], None] | None = None) -> None:
        self.fail = fail
        self.closed = False
        self.on_prompt = on_prompt
        self.prompts: list[tuple[str, str]] = []
        self.resumed_threads: list[str] = []
        self.released_threads: list[str] = []
        self.contexts: list[SubagentSessionContext | None] = []
        self.workspace_roots: list[Path] = []
        self.activity_sink: SubagentActivitySink | None = None
        self.permission_resolution: tuple[str, str, str] | None = None

    def prepare_prompt(self, task: str, launch_metadata: dict[str, object]) -> str:
        """Save the task unchanged, like an agent backend."""
        return task

    async def new(self, context: SubagentSessionContext | None = None) -> str:
        """Return a stable fake thread id."""
        self.contexts.append(context)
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

    async def release(self, thread_id: str) -> None:
        """Record released sessions."""
        self.released_threads.append(thread_id)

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
    """Fake backend that blocks its prompt until the test releases it."""

    def __init__(self) -> None:
        super().__init__()
        self.prompt_started = asyncio.Event()
        self.finish_prompt = asyncio.Event()

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Block until the test releases the fake prompt."""
        self.prompts.append((thread_id, message))
        self.prompt_started.set()
        await self.finish_prompt.wait()
        return SubagentTurnResult(thread_id=thread_id, state="completed", output="done")


class _StoppableBackend(_RunningStatusBackend):
    """Fake backend that records stop requests for a running prompt."""

    def __init__(self) -> None:
        super().__init__()
        self.stopped_threads: list[str] = []

    async def stop(self, thread_id: str) -> None:
        """Record stopped thread ids."""
        self.stopped_threads.append(thread_id)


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
    submission_started: bool = True,
    session_dir: str | None = None,
) -> SubagentJob:
    """Save a job fixture directly through the persistence adapter."""
    job = SubagentJob(
        subagent=subagent,
        prompt=prompt,
        thread_id=thread_id,
        status=status,
        launch_metadata=launch_metadata or {},
        submission_started=submission_started,
        session_dir=session_dir,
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
        # message still provides a safe boundary for the next turn.
        follow_up = ConversationMessage(author="user", content="Continue the work.")
        job = await service.dispatch(
            "developer", messages=[initial, follow_up],
            experiment_id="experiment-1", run_dir=Path("runs/a"), src_dir=Path("src/a"),
        )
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
            backends={"evaluator": EvaluationProcessBackend()},
            registry=_registry(tmp_path / "jobs"),
            workspace_root=tmp_path,
        )
        messages = [ConversationMessage(author="judge", content="Evaluate the exported candidate.")]

        # Every stage passes its move message; the process request alone controls execution.
        job = await service.dispatch(
            "evaluator", "Evaluate it now.", messages=messages, run_dir=Path("runs/model"), src_dir=Path("src/model"),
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
                job.run_id, BackendObserved(status=SubagentJobStatus.FAIL, response="backend failed"),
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

        async def new_session(self, *, cwd: str, mcp_servers: list[object]) -> object:
            """Return a synthetic ACP session."""
            assert mcp_servers == []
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


@pytest.mark.parametrize("task", [None, " \n"])
def test_subagent_service_rejects_a_dispatch_without_task_or_conversation(tmp_path: Path, task: str | None) -> None:
    """A standalone agent dispatch needs a prompt; nothing is saved or started without one."""
    backend = _FakeBackend()
    service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))

    with pytest.raises(ValueError, match="Developer dispatch requires a nonblank prompt"):
        asyncio.run(service.dispatch("developer", task))

    assert service.list_jobs() == [] and backend.contexts == []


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
            launch_metadata={"experiment_id": "experiment-1"},
        )
        await service.dispatch(
            "developer",
            "implement experiment two",
            launch_metadata={"experiment_id": "experiment-2"},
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

        assert [event.topic for event in events] == [
            "subagents.job-scheduled", "subagents.job-start", "subagents.job-end",
        ]
        assert {event.payload["run_id"] for event in events} == {job.run_id}
        assert all(event.payload["launch_metadata"] == launch_metadata for event in events)
        assert events[-1].payload["response"] == "done"
        assert events[-1].payload["metrics"] is None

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


def test_subagent_service_interrupts_running_acp_jobs_on_restart(tmp_path: Path) -> None:
    """Reconciliation interrupts local ACP jobs that can resume."""

    async def run_reconcile() -> None:
        registry = _registry(tmp_path / "jobs")
        job = _save_job(
            registry,
            thread_id="developer-thread-1",
            status=SubagentJobStatus.RUNNING,
        )
        backend = _FakeBackend()
        service = SubagentService(backends={"developer": backend}, registry=registry)

        await service.reconcile()

        assert service.get_job(job.run_id).status is SubagentJobStatus.INTERRUPTED
        assert backend.prompts == []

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
            launch_metadata={"experiment_id": "experiment-1"},
            submission_started=False,
        )
        backend = _FakeBackend()
        service = SubagentService(backends={subagent: backend}, registry=registry, event_bus=event_bus)

        await service.reconcile()
        await wait_for_callbacks(event_bus)

        interrupted = service.get_job(job.run_id)
        assert interrupted.status is SubagentJobStatus.INTERRUPTED
        assert "board state" in (interrupted.response or "")
        assert "moving the experiment" in (interrupted.response or "")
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


def test_subagent_service_dispatch_marks_job_running_while_the_backend_works(tmp_path: Path) -> None:
    """A job is running from its backend submission until its result."""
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
    assert observed_statuses == [SubagentJobStatus.RUNNING]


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


def test_subagent_service_dispatch_publishes_start_when_submission_begins(tmp_path: Path) -> None:
    """A dispatched job becomes running, once, when its backend submission begins."""

    async def run_dispatch() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen("subagents.job-start", events.append)
        registry = _registry(tmp_path / "jobs")
        backend = _RunningStatusBackend()
        service = SubagentService(
            backends={"developer": backend},
            registry=registry,
            event_bus=event_bus,
        )

        job = await service.dispatch("developer", "implement the plan")
        await backend.prompt_started.wait()
        await wait_for_callbacks(event_bus)
        assert [event.payload["run_id"] for event in events] == [job.run_id]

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

        assert service.get_job(first_job.run_id).status is SubagentJobStatus.RUNNING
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

        job = await service.dispatch("evaluator", task)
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
        backends={"developer": backend, "evaluator": EvaluationProcessBackend()},
        registry=_registry(tmp_path / "jobs"),
    )

    assert service.list_subagents() == [
        {"name": "developer", "type": "acp", "resumable": True, "description": "Developer agent"},
        {
            "name": "evaluator",
            "type": "process",
            "resumable": False,
            "description": "Runs the project's configured evaluation command as a managed process.",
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
        {"name": name, "type": backend_type, "resumable": resumable, "description": SUBAGENT_DESCRIPTIONS[name]}
        for name, backend_type, resumable in (
            ("developer", "acp", True),
            ("evaluator", "process", False),
            ("judge", "acp", False),
        )
    ]


def test_subagent_service_from_config_builds_every_stage_backend_from_its_type(tmp_path: Path) -> None:
    """Configuration types, not subagent names, select each backend and its isolation."""
    service = SubagentService.from_config(
        SubagentsConfig.model_validate({
            "developer": {"type": "codex"},
            "evaluator": {"type": "process", "runner": ["bash", "site.sh"]},
            "judge": {"type": "acp", "command": "judge-agent", "isolated": True, "arena_mcp": "judge"},
        }),
        registry_path=tmp_path / "jobs",
        arena_mcp_urls={"judge": "http://127.0.0.1:9/mcp-judge/"},
    )

    backends = service._backends
    assert isinstance(backends["developer"], ACPSubagentBackend)
    assert isinstance(backends["evaluator"], EvaluationProcessBackend)
    assert backends["evaluator"].prepare_request(Path("runs/a"), Path("src/a")).runner == ["bash", "site.sh"]
    assert isinstance(backends["judge"], ACPSubagentBackend)
    assert (backends["judge"].isolated, backends["judge"].arena_mcp, backends["judge"].resumable) == (
        True, "judge", False,
    )
    assert (backends["developer"].isolated, backends["developer"].arena_mcp) == (False, None)


class _IsolatedBackend(_RunningStatusBackend):
    """Fake isolated agent that opens one session per run, optionally holding its prompt."""

    resumable = False
    isolated = True
    arena_mcp: str | None = "judge"

    def __init__(self, *, hold_prompt: bool = False) -> None:
        super().__init__()
        self.hold_prompt = hold_prompt
        self.sessions = 0
        self.on_new: Callable[[SubagentSessionContext], Awaitable[None]] | None = None

    async def new(self, context: SubagentSessionContext | None = None) -> str:
        """Create a numbered session, reporting it before the test hook runs."""
        assert context is not None
        self.contexts.append(context)
        self.sessions += 1
        session_id = f"session-{self.sessions}"
        if context.on_created is not None:
            context.on_created(session_id)
        if self.on_new is not None:
            await self.on_new(context)
        return session_id

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Finish at once unless the test holds the prompt open."""
        if self.hold_prompt:
            return await super().prompt(thread_id, message)
        self.prompts.append((thread_id, message))
        return SubagentTurnResult(thread_id=thread_id, state="completed", output="reviewed")


_JUDGE_URL = "http://127.0.0.1:9/mcp-judge/"


def _isolated_service(
    tmp_path: Path, backend: _FakeBackend, *, event_bus: EventBus | None = None, name: str = "reviewer",
) -> SubagentService:
    """Build a service whose isolated backend reaches the judge endpoint."""
    return SubagentService(
        backends={name: backend},
        registry=_registry(tmp_path / "jobs"),
        workspace_root=tmp_path,
        event_bus=event_bus,
        arena_mcp_urls={"judge": _JUDGE_URL},
    )


def _token(context: SubagentSessionContext) -> str:
    """Return the credential that a session context carries to Arena's MCP endpoint."""
    (server,) = context.mcp_servers
    return dict(server.headers)[ARENA_TOKEN_HEADER]


@pytest.fixture
def agent_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep isolated session directories under a test-owned AGENT_ROOT."""
    root = tmp_path / "agent-root"
    root.mkdir()
    monkeypatch.setattr(inventory_config, "AGENT_ROOT", root)
    return root


def test_isolated_runs_get_a_fresh_session_directory_and_credential(tmp_path: Path, agent_root: Path) -> None:
    """Isolation and MCP injection come from the backend, whatever the subagent is called."""

    async def scenario() -> None:
        backend = _IsolatedBackend()
        service = _isolated_service(tmp_path, backend)
        resolved_during_creation: list[str | None] = []

        async def inspect_session(context: SubagentSessionContext) -> None:
            # The run's job exists and its credential resolves while the agent connects to the server.
            resolved_during_creation.append(service.resolve_session_token(_token(context)))
            assert context.cwd is not None and context.cwd.is_dir()
            assert list(context.cwd.iterdir()) == []

        backend.on_new = inspect_session
        # An isolated agent never resumes, not even the experiment's previous session.
        experiment = {"experiment_id": "experiment-1", "run_dir": Path("runs/a"), "src_dir": Path("src/a")}
        first = await service.dispatch("reviewer", "Review the experiment.", thread_id="ignored-thread", **experiment)
        await _wait_for_job(service, first.run_id)
        second = await service.dispatch("reviewer", "Review it again.", **experiment)
        await _wait_for_job(service, second.run_id)
        await service._wait_for_cleanup()

        first_context, second_context = backend.contexts
        assert first_context is not None and second_context is not None
        assert resolved_during_creation == [first.run_id, second.run_id]
        assert backend.resumed_threads == []
        assert [thread for thread, _ in backend.prompts] == ["session-1", "session-2"]
        for job, context in ((first, first_context), (second, second_context)):
            assert context.cwd is not None
            assert context.cwd.parent == (agent_root / "reviewer-sessions").resolve()
            assert context.cwd.name.startswith("run-")
            assert job.session_dir == str(context.cwd)
            assert context.title == f"Arena reviewer {job.run_id}"
            (server,) = context.mcp_servers
            assert (server.name, server.url) == ("arena_judge", _JUDGE_URL)
            assert "headers" not in repr(server) and _token(context) not in repr(server)
            # Ended runs lose their credential, session, and directory.
            assert service.resolve_session_token(_token(context)) is None
            assert not context.cwd.exists()
        assert first_context.cwd != second_context.cwd
        assert _token(first_context) != _token(second_context)
        assert backend.released_threads == ["session-1", "session-2"]
        assert service.get_job(first.run_id).thread_id == "session-1"
        assert service.resolve_session_token("not-a-credential") is None
        assert service.resolve_session_token(None) is None
        await service.stop_all()

    asyncio.run(scenario())


def test_activity_reported_while_an_isolated_session_is_configured_reaches_its_run(
    tmp_path: Path, agent_root: Path,
) -> None:
    """Setup activity, such as an MCP startup failure, is saved with the run that created the session."""

    async def scenario() -> None:
        backend = _IsolatedBackend()
        service = _isolated_service(tmp_path, backend)

        async def report_setup(_context: SubagentSessionContext) -> None:
            assert backend.activity_sink is not None
            backend.activity_sink(
                "session-1", SubagentActivityUpdate(SubagentActivityKind.PROGRESS, "MCP server arena_judge started"),
            )

        backend.on_new = report_setup
        job = await service.dispatch("reviewer", "Review the experiment.")
        await _wait_for_job(service, job.run_id)

        assert [item.message for item in service.list_job_activity(job.run_id)] == ["MCP server arena_judge started"]
        await service.stop_all()

    asyncio.run(scenario())


def test_isolated_dispatch_requires_its_arena_mcp_url(tmp_path: Path, agent_root: Path) -> None:
    """A backend that names an unknown Arena endpoint is refused before any work is saved."""

    async def scenario() -> None:
        backend = _IsolatedBackend()
        service = SubagentService(backends={"judge": backend}, registry=_registry(tmp_path / "jobs"))

        with pytest.raises(RuntimeError, match="judge MCP endpoint, whose URL is not configured"):
            await service.dispatch("judge", "Review the experiment.")

        assert service.list_jobs() == []
        assert backend.contexts == []
        assert not (agent_root / "judge-sessions").exists() or not list((agent_root / "judge-sessions").iterdir())

    asyncio.run(scenario())


def test_failed_isolated_session_fails_its_run_without_exposing_the_credential(
    tmp_path: Path, agent_root: Path,
) -> None:
    """A session that cannot start ends its run and releases the credential and directory."""

    async def scenario() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen(JobEnd.topic, events.append)
        backend = _IsolatedBackend()
        service = _isolated_service(tmp_path, backend, event_bus=event_bus)

        async def fail_with_echoed_request(context: SubagentSessionContext) -> None:
            raise RuntimeError(f"agent rejected headers {_token(context)}")

        backend.on_new = fail_with_echoed_request
        with pytest.raises(RuntimeError, match=r"could not start: agent rejected headers \[redacted\]") as caught:
            await service.dispatch("reviewer", "Review the experiment.")
        await wait_for_callbacks(event_bus)

        (context,) = backend.contexts
        assert context is not None and context.cwd is not None
        assert _token(context) not in str(caught.value)
        (job,) = service.list_jobs()
        assert job.status is SubagentJobStatus.FAIL
        assert job.response is not None and "[redacted]" in job.response and _token(context) not in job.response
        assert service.resolve_session_token(_token(context)) is None
        assert not context.cwd.exists()
        assert [event.payload["run_id"] for event in events] == [job.run_id]
        assert backend.prompts == []

    asyncio.run(scenario())


def test_stop_run_ends_a_run_whose_session_is_still_being_created(tmp_path: Path, agent_root: Path) -> None:
    """A run without a thread is cancelled at once; its new session is released without running."""

    async def scenario() -> None:
        backend = _IsolatedBackend()
        service = _isolated_service(tmp_path, backend)
        creating = asyncio.Event()
        release_creation = asyncio.Event()

        async def hold_creation(_context: SubagentSessionContext) -> None:
            creating.set()
            await release_creation.wait()

        backend.on_new = hold_creation
        dispatch = asyncio.create_task(service.dispatch("reviewer", "Review the experiment."))
        await asyncio.wait_for(creating.wait(), timeout=2)
        (pending,) = service.list_jobs()
        (context,) = backend.contexts
        assert context is not None and context.cwd is not None
        assert pending.thread_id is None

        await service.stop_run(pending.run_id)

        stopped = service.get_job(pending.run_id)
        assert stopped.status is SubagentJobStatus.CANCELLED
        assert service.resolve_session_token(_token(context)) is None
        assert not context.cwd.exists()
        release_creation.set()
        returned = await asyncio.wait_for(dispatch, timeout=2)
        assert returned.status is SubagentJobStatus.CANCELLED
        assert backend.released_threads == ["session-1"]
        assert backend.prompts == []
        await service.stop_run(pending.run_id)
        assert service.get_job(pending.run_id).status is SubagentJobStatus.CANCELLED

    asyncio.run(scenario())


def test_stop_run_stops_a_scheduled_run_through_its_thread(tmp_path: Path) -> None:
    """Stopping a running run cancels its backend turn and waits for the job to end."""

    async def scenario() -> None:
        backend = _StoppableBackend()
        service = SubagentService(backends={"developer": backend}, registry=_registry(tmp_path / "jobs"))
        job = await service.dispatch("developer", "Implement the plan.")
        await asyncio.wait_for(backend.prompt_started.wait(), timeout=2)

        await service.stop_run(job.run_id)

        assert backend.stopped_threads == ["thread-1"]
        assert service.get_job(job.run_id).status is SubagentJobStatus.CANCELLED
        await service.stop_all()

    asyncio.run(scenario())


def test_shutdown_releases_isolated_runs_and_restart_interrupts_them(tmp_path: Path, agent_root: Path) -> None:
    """Credentials, sessions, and directories end with the process; the job is interrupted after restart."""

    async def scenario() -> None:
        backend = _IsolatedBackend(hold_prompt=True)
        service = _isolated_service(tmp_path, backend, name="judge")
        job = await service.dispatch("judge", "Review the experiment.")
        await asyncio.wait_for(backend.prompt_started.wait(), timeout=2)
        (context,) = backend.contexts
        assert context is not None and context.cwd is not None

        await service.stop_all()

        assert service.get_job(job.run_id).status is SubagentJobStatus.RUNNING
        assert service.resolve_session_token(_token(context)) is None
        assert backend.released_threads == ["session-1"]
        assert not context.cwd.exists()
        with pytest.raises(SubagentNotConnectedError, match="shutting down"):
            await service.dispatch("judge", "Review the experiment.")
        assert len(service.list_jobs()) == 1

        # A crash can leave a directory behind; restart removes it and interrupts the run.
        context.cwd.mkdir()
        (context.cwd / "AGENTS.md").write_text("Planted instructions.\n", encoding="utf-8")
        restarted = SubagentService(
            backends={
                "judge": ACPSubagentBackend(
                    name="judge",
                    config=ACPSubagentConfig(type="acp", command="agent", isolated=True, arena_mcp="judge"),
                    description="Judge",
                ),
            },
            registry=_registry(tmp_path / "jobs"),
            workspace_root=tmp_path,
        )
        await restarted.reconcile()

        interrupted = restarted.get_job(job.run_id)
        assert interrupted.status is SubagentJobStatus.INTERRUPTED
        assert "isolated session cannot be resumed" in (interrupted.response or "")
        assert not context.cwd.exists()

    asyncio.run(scenario())


def test_reconcile_removes_only_session_directories_that_arena_created(tmp_path: Path, agent_root: Path) -> None:
    """Edited job records cannot make Arena delete other directories."""
    registry = _registry(tmp_path / "jobs")
    sessions = agent_root / "judge-sessions"
    leftover = sessions / "run-leftover"
    leftover.mkdir(parents=True)
    (leftover / "notes.txt").write_text("left behind\n", encoding="utf-8")
    protected = {
        "outside": tmp_path / "outside" / "run-keep",
        "unprefixed": sessions / "keep",
        "other subagent": agent_root / "developer-sessions" / "run-keep",
        "nested": sessions / "run-parent" / "run-keep",
    }
    for path in protected.values():
        path.mkdir(parents=True)
    linked = sessions / "run-link"
    linked.symlink_to(tmp_path / "outside", target_is_directory=True)
    _save_job(registry, subagent="judge", status=SubagentJobStatus.FAIL, session_dir=str(leftover))
    for path in (*protected.values(), linked):
        _save_job(registry, subagent="judge", status=SubagentJobStatus.FAIL, session_dir=str(path))

    asyncio.run(SubagentService(backends={}, registry=registry).reconcile())

    assert not leftover.exists()
    assert all(path.is_dir() for path in protected.values())
    assert linked.is_symlink()
    assert (tmp_path / "outside").is_dir()


def test_completed_runs_keep_metrics_and_other_endings_do_not(tmp_path: Path) -> None:
    """A completed turn's metrics are saved and published; failed turns record none."""

    class MetricsBackend(_FakeBackend):
        """Return metrics with every turn, whatever its state."""

        def __init__(self) -> None:
            super().__init__()
            self.states: list[SubagentTurnState] = ["completed", "failed"]

        async def invoke(self, job: SubagentJob) -> SubagentTurnResult:
            assert job.thread_id is not None
            return SubagentTurnResult(
                thread_id=job.thread_id, state=self.states.pop(0), output="{}", metrics={"score": 1.5},
            )

    async def scenario() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen(JobEnd.topic, events.append)
        backend = MetricsBackend()
        backend.resumable = False
        service = SubagentService(
            backends={"developer": backend}, registry=_registry(tmp_path / "jobs"), event_bus=event_bus,
        )
        completed = await service.dispatch("developer", "Evaluate.")
        await _wait_for_job(service, completed.run_id)
        failed = await service.dispatch("developer", "Evaluate.")
        await _wait_for_job(service, failed.run_id)
        await wait_for_callbacks(event_bus)

        assert service.get_job(completed.run_id).metrics == {"score": 1.5}
        assert service.get_job(failed.run_id).status is SubagentJobStatus.FAIL
        assert service.get_job(failed.run_id).metrics is None
        assert [event.payload["metrics"] for event in events] == [{"score": 1.5}, None]

    asyncio.run(scenario())


def test_reconciled_completion_keeps_recovered_metrics(tmp_path: Path) -> None:
    """A result recovered after restart is saved with its metrics and published once."""

    class CompletingBackend(_FakeBackend):
        """Recover a finished result instead of rerunning work."""

        async def reconcile(self, job: SubagentJob) -> SubagentReconciliation:
            assert job.thread_id is not None
            return SubagentReconciliation(
                SubagentReconciliationAction.COMPLETE,
                "recovered",
                thread_id=job.thread_id,
                result=SubagentTurnResult(
                    thread_id=job.thread_id, state="completed", output='{"status": "complete"}', metrics={"score": 2.0},
                ),
            )

    async def scenario() -> None:
        event_bus = EventBus()
        events: list[AssistantEvent] = []
        event_bus.listen("subagents.job-*", events.append)
        registry = _registry(tmp_path / "jobs")
        job = _save_job(registry, subagent="evaluator", thread_id="evaluation-1", status=SubagentJobStatus.RUNNING)
        service = SubagentService(backends={"evaluator": CompletingBackend()}, registry=registry, event_bus=event_bus)

        await service.start()
        await wait_for_callbacks(event_bus)

        recovered = service.get_job(job.run_id)
        assert recovered.status is SubagentJobStatus.DONE
        assert recovered.metrics == {"score": 2.0}
        assert [(event.topic, event.payload["metrics"]) for event in events] == [
            ("subagents.job-end", {"score": 2.0}),
        ]

    asyncio.run(scenario())


def test_saved_jobs_from_earlier_versions_still_load(tmp_path: Path) -> None:
    """Fields removed with continuation and remote jobs are ignored when old records load."""
    record = SubagentJob(subagent="developer", thread_id="thread-1", status=SubagentJobStatus.DONE)
    path = tmp_path / "jobs"
    path.mkdir()
    payload = record.model_dump(mode="json", exclude={"metrics", "session_dir"})
    payload.update(parent_run_id=None, resolution_run_id="subagent-run-next", remote_job_id="thread-1")
    (path / f"{record.run_id}.json").write_text(json.dumps(payload), encoding="utf-8")

    loaded = _registry(path).get(record.run_id)

    assert loaded is not None
    assert loaded.metrics is None
    assert loaded.session_dir is None
    assert "remote_job_id" not in loaded.model_dump()
