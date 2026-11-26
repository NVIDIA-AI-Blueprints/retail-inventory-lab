# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Subagent service for dispatching work and recording job state."""

from __future__ import annotations

import asyncio
import logging
import secrets
from collections import deque
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import ClassVar

from typing_extensions import override

from ...config import REPO_ROOT, SUBAGENT_STORE, SubagentsConfig
from ...helpers import resolve_project_path
from ..eventbus import ApplicationService, EventBus
from ..experiments.conversation import ConversationMessage
from ..registry import AppendLog, Registry
from .backends import SubagentActivityUpdate, SubagentBackend, SubagentStatus, build_subagent_backends
from .backends.protocol import SubagentTurnState
from .errors import SubagentNotConnectedError, SubagentPermissionError
from .events import JobActivity, JobCancelled, JobEnd, JobScheduled, JobStart
from .models import (
    TERMINAL_SUBAGENT_JOB_STATUSES,
    SubagentActivity,
    SubagentActivityKind,
    SubagentJob,
    SubagentJobStatus,
)
from .reconciler import SubagentServiceReconciler
from .runner import (
    BackendObserved,
    JobFinished,
    PermissionStateChanged,
    SessionOpened,
    SubagentJobRunner,
    SubagentLifecycleUpdate,
    SubmissionStarted,
    job_event_payload,
    remove_session_dir,
)
from .task_manager import RunTaskManager

_LOGGER = logging.getLogger(__name__)
_MAX_ACTIVITY_ITEMS = 100
_MAX_ACTIVITY_MESSAGE_CHARS = 4_000
_ACTIVITY_FLUSH_INTERVAL_SECONDS = 1.0
_ACTIVITY_LOG_DIR = "activity"
# Run logs are bulky local diagnostics; keep them out of Git while the rest of
# .arena/ can be committed. The file keeps itself tracked so the rule travels.
_ACTIVITY_LOG_GITIGNORE = "*\n!.gitignore\n"
_CLOSING_MESSAGE = "Arena is shutting down; the subagent service accepts no new work."


class SubagentService(ApplicationService):
    """Manage configured subagents and their persisted job records.

    Every subagent is dispatched the same way: the service saves the job and
    schedules its run, and the runner opens the run's session, invokes its
    backend, and releases the session. Configuration decides how a session
    opens.
    """

    service_name: ClassVar[str] = "subagents"

    ## PROTOCOL BOILERPLATE

    def __init__(
        self,
        *,
        backends: dict[str, SubagentBackend],
        registry: Registry[SubagentJob],
        max_concurrent: int = 4,
        event_bus: EventBus | None = None,
        workspace_root: Path | str = REPO_ROOT,
        arena_mcp_urls: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(event_bus=event_bus)
        root = Path(workspace_root).expanduser().resolve()
        self._workspace_root = root
        self._backends: dict[str, SubagentBackend] = dict(backends)
        self._registry: Registry[SubagentJob] = registry
        # Keep run activity beside job records; the registry loads only top-level *.json files.
        activity_dir = registry.path / _ACTIVITY_LOG_DIR
        self._activity_log: AppendLog[SubagentActivity] = AppendLog(activity_dir, record_type=SubagentActivity)
        gitignore = activity_dir / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text(_ACTIVITY_LOG_GITIGNORE, encoding="utf-8")
        self._task_manager: RunTaskManager = RunTaskManager()
        self._active_runs_by_thread: dict[tuple[str, str], str] = {}
        self._activity_by_run: dict[str, deque[SubagentActivity]] = {}
        self._activity_sequences: dict[str, int] = {}
        self._pending_activity_by_run: dict[str, dict[int, SubagentActivity]] = {}
        # Unresolved permission requests by run and permission ID. They live only
        # in this process, which is the only one that can deliver a choice.
        self._pending_permissions_by_run: dict[str, dict[str, SubagentActivity]] = {}
        self._activity_flush_handles: dict[str, asyncio.TimerHandle] = {}
        # Set first by shutdown; afterwards no dispatch may start backend work.
        self._closing: bool = False
        # Reject external cache destinations before starting any backend.
        for backend in self._backends.values():
            if backend.response_cache is not None:
                resolve_project_path(root, backend.response_cache)
        for subagent_name, backend in self._backends.items():
            backend.set_workspace_root(root)
            backend.set_activity_sink(partial(self._record_activity, subagent_name))
        self._runner: SubagentJobRunner = SubagentJobRunner(
            get_job=self.get_job,
            experiment_jobs=lambda experiment_id: self.list_jobs(launch_metadata={"experiment_id": experiment_id}),
            update_lifecycle=self._update_lifecycle,
            max_concurrent=max_concurrent,
            workspace_root=root,
            arena_mcp_urls=arena_mcp_urls,
        )
        self._reconciler: SubagentServiceReconciler = SubagentServiceReconciler(
            backends=self._backends,
            list_jobs=self.list_jobs,
            update_lifecycle=self._update_lifecycle,
            runner=self._runner,
        )

    @classmethod
    @override
    def from_config(
        cls,
        config: SubagentsConfig,
        *,
        registry_path: Path | str | None = None,
        max_concurrent: int | None = None,
        event_bus: EventBus | None = None,
        arena_mcp_urls: Mapping[str, str] | None = None,
    ) -> SubagentService:
        """Build a service from subagent config and a registry path.

        ``arena_mcp_urls`` maps each Arena MCP endpoint name that a subagent
        may name in ``arena_mcp`` to its URL; a run that needs a missing
        endpoint fails clearly.
        """
        return cls(
            backends=build_subagent_backends(config.backend_configs(), config.backend_descriptions()),
            registry=Registry(
                SUBAGENT_STORE if registry_path is None else registry_path,
                record_type=SubagentJob,
                key=lambda job: job.run_id,
            ),
            max_concurrent=config.max_concurrent if max_concurrent is None else max_concurrent,
            event_bus=event_bus,
            arena_mcp_urls=arena_mcp_urls,
        )

    @override
    async def reconcile(self) -> None:
        """End the jobs that were alive when the previous process stopped.

        A run releases its session before its end is recorded, so only these
        runs can have left a session directory behind, after a crash.
        """
        alive = self.list_jobs(alive_only=True)
        stats = await self._reconciler.reconcile()
        for job in alive:
            remove_session_dir(job.subagent, job.run_id)
        _LOGGER.info("Reconciled subagent jobs: %s.", stats)

    @override
    async def stop_all(self) -> None:
        """Refuse new work, cancel running tasks, and close all backends.

        Jobs keep their nonterminal status for the next reconciliation; each
        cancelled run releases its isolated session as it ends.
        """
        self._closing = True
        _LOGGER.info("Stopping subagent tasks and %d backends.", len(self._backends))
        for run_id in tuple(self._pending_activity_by_run):
            self._flush_activity(run_id)
        try:
            await self._task_manager.cancel_all()
            for backend in self._backends.values():
                await backend.close()
        finally:
            # Backends can still report activity while their turns and processes shut down.
            for run_id in tuple(self._pending_activity_by_run):
                self._flush_activity(run_id)

    ## SUBAGENT/BACKEND INTERACTIONS

    def _get_backend(self, subagent_name: str) -> SubagentBackend:
        """Return a configured backend or raise a clear error."""
        try:
            return self._backends[subagent_name]
        except KeyError as exc:
            raise KeyError(f"unknown subagent: {subagent_name}") from exc

    def list_subagents(self) -> list[dict[str, str | bool]]:
        """Return configured subagent runtime specs."""
        return [
            {
                "name": name,
                "type": self._backends[name].type,
                "resumable": self._backends[name].resumable,
                "description": self._backends[name].description,
            }
            for name in sorted(self._backends)
        ]

    def subagent_status(self, subagent_name: str) -> SubagentStatus:
        """Return current status for a configured subagent."""
        return self._get_backend(subagent_name).status()

    ## JOB INTERACTIONS

    def list_jobs(
        self,
        alive_only: bool = False,
        *,
        launch_metadata: Mapping[str, object] | None = None,
    ) -> list[SubagentJob]:
        """Return persisted jobs, optionally filtered by state and launch metadata."""
        jobs = self._registry.list_all()
        if alive_only:
            jobs = [job for job in jobs if job.status not in TERMINAL_SUBAGENT_JOB_STATUSES]
        if launch_metadata is None:
            return jobs
        return [
            job for job in jobs if all(job.launch_metadata.get(key) == value for key, value in launch_metadata.items())
        ]

    def get_job(self, run_id: str) -> SubagentJob:
        """Return a persisted subagent job by run ID."""
        job = self._registry.get(run_id)
        if job is None:
            raise KeyError(run_id)
        return job

    def list_job_activity(
        self,
        run_id: str,
        *,
        before: int | None = None,
        limit: int = _MAX_ACTIVITY_ITEMS,
    ) -> list[SubagentActivity]:
        """Return one page of a job's activity in sequence order.

        The page holds the latest ``limit`` entries, or the latest entries with
        a sequence below ``before``. Saved entries are combined with this
        process's newer in-memory copies; a job without a log has none saved.
        """
        if limit < 1:
            raise ValueError("limit must be at least 1.")
        self.get_job(run_id)
        try:
            saved = self._activity_log.read(run_id)
        except Exception:
            # A damaged log must not hide the job or its live activity.
            _LOGGER.warning("Unable to read saved activity for subagent job %s.", run_id, exc_info=True)
            saved = []
        # Later lines and in-memory copies hold the current state of each sequence.
        latest = {item.sequence: item for item in saved}
        latest.update((item.sequence, item) for item in self._activity_by_run.get(run_id, ()))
        sequences = sorted(sequence for sequence in latest if before is None or sequence < before)
        return [latest[sequence] for sequence in sequences[-limit:]]

    def list_pending_permissions(self, run_id: str | None = None) -> list[SubagentActivity]:
        """Return unresolved permission requests, oldest first, optionally for one job.

        Requests are tracked as they arrive in this process and dropped when
        their job ends. A request saved by an earlier process is never pending.
        """
        if run_id is not None:
            self.get_job(run_id)
            requests = list(self._pending_permissions_by_run.get(run_id, {}).values())
        else:
            requests = [
                request for pending in self._pending_permissions_by_run.values() for request in pending.values()
            ]
        return sorted(requests, key=lambda activity: activity.created_at)

    async def resolve_permission(self, run_id: str, permission_id: str, option_id: str) -> None:
        """Send a user's permission choice to the backend running the job."""
        job = self.get_job(run_id)
        if job.status not in {
            SubagentJobStatus.PENDING,
            SubagentJobStatus.RUNNING,
            SubagentJobStatus.WAITING,
        } or job.thread_id is None:
            raise SubagentPermissionError("Subagent job is not awaiting a permission decision.")
        backend = self._get_backend(job.subagent)
        await backend.resolve_permission(job.thread_id, permission_id, option_id)

    def resolve_session_token(self, token: str | None) -> str | None:
        """Return the live run that an Arena MCP credential belongs to, if any.

        A credential is valid in this process only, from just before its run's
        session is created until the run ends, when it is revoked; any other
        value resolves to ``None``. Resolution takes no lock, so it never waits
        on dispatch.
        """
        return self._runner.credential_owner(token)

    def dispatch(
        self,
        subagent_name: str,
        *,
        messages: Sequence[ConversationMessage],
        experiment_id: str,
        run_dir: Path,
        src_dir: Path,
        report_path: Path | None = None,
        plan_path: Path | None = None,
        launch_metadata: dict[str, object] | None = None,
    ) -> SubagentJob:
        """Save a job with an experiment's inputs and conversation, and schedule its run.

        Every subagent receives the same inputs, and its backend prepares the
        saved prompt from them. The run opens its session once it starts, so
        dispatch never waits on a backend and returns before the run begins.
        Raises ``SubagentNotConnectedError`` once shutdown has begun.
        """
        if self._closing:
            raise SubagentNotConnectedError(_CLOSING_MESSAGE)
        backend = self._get_backend(subagent_name)
        metadata = {**(launch_metadata or {}), "experiment_id": experiment_id}
        paths = {"run_dir": run_dir, "src_dir": src_dir, "report_path": report_path, "plan_path": plan_path}
        for name, path in paths.items():
            if path is not None:
                # Validate metadata paths before scheduling external work.
                resolve_project_path(self._workspace_root, path)
                metadata[name] = Path(path).as_posix()
        if backend.arena_mcp is not None:
            # A server name of the run's own, which no server from the agent's configuration can take.
            metadata["arena_mcp_server"] = f"arena_{backend.arena_mcp}_{secrets.token_hex(4)}"
        prompt = backend.prepare_prompt(metadata)
        job = SubagentJob(
            subagent=subagent_name,
            prompt=prompt,
            messages=[message.model_copy(deep=True) for message in messages],
            launch_metadata=metadata,
            submission_started=False,
        )
        self._registry.save(job)
        if self._event_bus is not None:
            JobScheduled(job_event_payload(job)).publish(self._event_bus)
        self._task_manager.schedule(job.run_id, self._runner.run_job(job.run_id, backend))
        _LOGGER.info("Scheduled subagent job %s for %s.", job.run_id, subagent_name)
        return job

    async def stop_run(self, run_id: str) -> None:
        """Stop a live run and wait until its turn and session have ended; an ended run is left unchanged.

        The backend stops a submitted turn before the run's task is cancelled,
        and the run is recorded as cancelled only once that task has ended, so
        a run that has ended no longer uses its thread.
        """
        job = self.get_job(run_id)
        if job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
            return
        if job.submission_started and job.thread_id is not None:
            await self._get_backend(job.subagent).stop(job.thread_id)
        if self._task_manager.owns(run_id):
            task = self._task_manager[run_id]
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        job = self.get_job(run_id)
        if job.status not in TERMINAL_SUBAGENT_JOB_STATUSES:
            self._finish(job, SubagentJobStatus.CANCELLED, f"cancelled by stop_run for {run_id}")
            self._publish_job_terminal(job)
        _LOGGER.info("Stopped subagent job %s.", run_id)

    ## JOB STATE UPDATE CALLBACK FOR THE JOB RUNNER

    def _update_lifecycle(self, run_id: str, update: SubagentLifecycleUpdate) -> SubagentJob:
        """Persist one lifecycle update and publish its resulting event.

        The first ending wins: a run that already ended ignores later updates,
        and whoever ended it published its end.
        """
        job = self.get_job(run_id)
        if job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
            return job
        if isinstance(update, SessionOpened):
            job.thread_id = update.thread_id
            if update.messages is not None:
                job.messages = update.messages
            job.updated_at = datetime.now(UTC)
            self._registry.save(job)
            # The session's activity now belongs to this run.
            self._active_runs_by_thread[(job.subagent, update.thread_id)] = run_id
            return job
        if isinstance(update, JobFinished):
            status = _job_status_from_turn_state(update.result.state)
            root = self._workspace_root
            response_path = (
                None
                if update.response_path is None
                else resolve_project_path(root, update.response_path).relative_to(root).as_posix()
            )
            # Only a completed turn's metrics are kept.
            metrics = update.result.metrics if status is SubagentJobStatus.DONE else None
            self._finish(job, status, update.response, response_path=response_path, metrics=metrics)
        elif isinstance(update, BackendObserved):
            # A backend failure or a restart ends the job outside a finished turn.
            self._finish(job, update.status, update.response)
        else:
            previous_status = job.status
            if isinstance(update, SubmissionStarted):
                job.submission_started = True
                waiting = previous_status is SubagentJobStatus.WAITING
            else:
                waiting = update.waiting
            job.status = SubagentJobStatus.WAITING if waiting else SubagentJobStatus.RUNNING
            now = datetime.now(UTC)
            job.started_at = job.started_at or now
            job.updated_at = now
            self._registry.save(job)
            if previous_status is SubagentJobStatus.PENDING and self._event_bus is not None:
                JobStart(job_event_payload(job)).publish(self._event_bus)
            if job.status is not previous_status:
                _LOGGER.info("Subagent job %s is %s.", run_id, job.status.value)
            return job
        self._publish_job_terminal(job)
        _LOGGER.info("Subagent job %s ended with status %s.", run_id, job.status.value)
        return job

    def _finish(
        self,
        job: SubagentJob,
        status: SubagentJobStatus,
        response: str | None,
        *,
        response_path: str | None = None,
        metrics: dict[str, float] | None = None,
    ) -> None:
        """Save a job's terminal state and end its live state; callers publish the end."""
        now = datetime.now(UTC)
        job.status = status
        job.response = response
        job.response_path = response_path
        job.metrics = metrics
        job.updated_at = now
        job.finished_at = now
        self._registry.save(job)
        if job.thread_id is not None:
            self._active_runs_by_thread.pop((job.subagent, job.thread_id), None)
        self._close_run_activity(job.run_id)

    def _publish_job_terminal(self, job: SubagentJob) -> None:
        """Publish a job's end; only the code that ended the job publishes it."""
        if self._event_bus is None:
            return
        event_type = JobCancelled if job.status is SubagentJobStatus.CANCELLED else JobEnd
        event_type(job_event_payload(job)).publish(self._event_bus)

    ## RUN ACTIVITY

    def _record_activity(
        self,
        subagent_name: str,
        thread_id: str,
        update: SubagentActivityUpdate,
    ) -> None:
        """Associate backend activity with its active job and publish it."""
        run_id = self._active_runs_by_thread.get((subagent_name, thread_id))
        if run_id is None:
            # Nothing runs on this thread, for example while a resumed session replays its history.
            return

        if update.kind is SubagentActivityKind.ASSISTANT:
            # Whitespace between streamed chunks is part of the text, but alone it
            # cannot start a new entry.
            items = self._activity_by_run.get(run_id)
            continues_text = bool(items) and items is not None and items[-1].kind is SubagentActivityKind.ASSISTANT
            if not update.message or (not update.message.strip() and not continues_text):
                return
            message = update.message
        else:
            if not update.message.strip():
                return
            message = update.message.strip()
        changed = self._append_activity(run_id, thread_id, update, message)
        if update.kind is SubagentActivityKind.PERMISSION:
            self._track_permission(run_id, changed[-1])
            waiting = update.tool_status == "pending" or run_id in self._pending_permissions_by_run
            _ = self._update_lifecycle(run_id, PermissionStateChanged(waiting=waiting))
        # Every created or extended entry is saved and published; none is dropped.
        for activity in changed:
            pending = self._pending_activity_by_run.setdefault(run_id, {})
            pending[activity.sequence] = activity
            if len(pending) >= _MAX_ACTIVITY_ITEMS:
                # Save and publish a full batch now instead of dropping unsaved entries.
                self._flush_activity(run_id)
        if run_id in self._pending_activity_by_run and run_id not in self._activity_flush_handles:
            # flush cached events periodically.
            loop = asyncio.get_running_loop()
            self._activity_flush_handles[run_id] = loop.call_later(
                _ACTIVITY_FLUSH_INTERVAL_SECONDS,
                self._flush_activity,
                run_id,
            )

    def _track_permission(self, run_id: str, activity: SubagentActivity) -> None:
        """Record a live permission request, or resolve it with a later entry for the same ID."""
        if activity.permission_id is None:
            return
        requests = self._pending_permissions_by_run.setdefault(run_id, {})
        if activity.tool_status == "pending" and activity.permission_options:
            requests[activity.permission_id] = activity
        else:
            requests.pop(activity.permission_id, None)
        if not requests:
            del self._pending_permissions_by_run[run_id]

    def _close_run_activity(self, run_id: str) -> None:
        """Save an ended job's remaining activity and drop its live state; its log keeps the activity."""
        self._pending_permissions_by_run.pop(run_id, None)
        self._flush_activity(run_id)
        self._activity_by_run.pop(run_id, None)
        self._activity_sequences.pop(run_id, None)

    def _flush_activity(self, run_id: str) -> None:
        """Save, then publish, one batch of changed activity entries for a job.

        Streamed assistant text is saved again under the same sequence as it
        grows, so the last saved line for a sequence is its current state.
        """
        handle = self._activity_flush_handles.pop(run_id, None)
        if handle is not None:
            handle.cancel()
        pending = self._pending_activity_by_run.pop(run_id, {})
        if not pending:
            return
        batch = [pending[sequence] for sequence in sorted(pending)]
        try:
            self._activity_log.append(run_id, batch)
        except Exception:
            # Lifecycle changes flush before publishing job events; a failed write must not block them.
            _LOGGER.warning("Unable to save activity for subagent job %s.", run_id, exc_info=True)
        if self._event_bus is not None:
            activity = [item.model_dump(mode="json") for item in batch]
            JobActivity({"run_id": run_id, "activity": activity}).publish(self._event_bus)

    def _append_activity(
        self,
        run_id: str,
        thread_id: str,
        update: SubagentActivityUpdate,
        message: str,
    ) -> list[SubagentActivity]:
        """Append an update and return each activity item it created or changed.

        Streamed assistant text extends the latest assistant item only while
        that item stays within the message limit, then continues in new items,
        so the items concatenate to the exact text. Other updates are bounded.
        """
        items = self._activity_by_run.setdefault(run_id, deque(maxlen=_MAX_ACTIVITY_ITEMS))
        changed: list[SubagentActivity] = []
        if update.kind is not SubagentActivityKind.ASSISTANT:
            messages = [_bounded_activity_message(message)]
        else:
            if items and items[-1].kind is update.kind and len(items[-1].message) < _MAX_ACTIVITY_MESSAGE_CHARS:
                previous = items[-1]
                room = _MAX_ACTIVITY_MESSAGE_CHARS - len(previous.message)
                items[-1] = previous.model_copy(
                    update={"message": previous.message + message[:room], "created_at": datetime.now(UTC)}
                )
                changed.append(items[-1])
                message = message[room:]
            messages = [
                message[start : start + _MAX_ACTIVITY_MESSAGE_CHARS]
                for start in range(0, len(message), _MAX_ACTIVITY_MESSAGE_CHARS)
            ]

        for part in messages:
            # A run reports activity in one process only, so the counter lives in memory.
            sequence = self._activity_sequences[run_id] = self._activity_sequences.get(run_id, 0) + 1
            activity = SubagentActivity(
                run_id=run_id,
                thread_id=thread_id,
                sequence=sequence,
                kind=update.kind,
                message=part,
                tool_call_id=update.tool_call_id,
                tool_status=update.tool_status,
                permission_id=update.permission_id,
                permission_options=list(update.permission_options),
            )
            items.append(activity)
            changed.append(activity)
        return changed


def _job_status_from_turn_state(state: SubagentTurnState) -> SubagentJobStatus:
    """Map a backend turn state to a persisted job status."""
    if state == "completed":
        return SubagentJobStatus.DONE
    if state == "cancelled":
        return SubagentJobStatus.CANCELLED
    return SubagentJobStatus.FAIL


def _bounded_activity_message(message: str) -> str:
    """Keep the end of an oversized update after a marker counting the omitted characters."""
    if len(message) <= _MAX_ACTIVITY_MESSAGE_CHARS:
        return message
    # Reserve room for the longest marker this message could need, then report the exact count.
    kept = _MAX_ACTIVITY_MESSAGE_CHARS - len(f"[{len(message)} earlier characters omitted] ")
    return f"[{len(message) - kept} earlier characters omitted] {message[-kept:]}"
