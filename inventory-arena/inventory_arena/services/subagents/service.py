# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Subagent service for dispatching work and recording job state."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import suppress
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
from .backends import (
    SubagentActivityUpdate,
    SubagentBackend,
    SubagentSessionContext,
    SubagentStatus,
    build_subagent_backends,
)
from .backends.protocol import SubagentTurnState
from .errors import SubagentNotConnectedError, SubagentPermissionError, SubagentThreadBusyError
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
    SubagentJobRunner,
    SubagentLifecycleUpdate,
    SubmissionStarted,
    job_event_payload,
)
from .sessions import IsolatedSessions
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
_REDACTED = "[redacted]"


class SubagentService(ApplicationService):
    """Manage configured subagents and their persisted job records.

    Every subagent is dispatched the same way; its configuration decides how
    it runs. Runs of an isolated backend get a fresh session, whose directory
    and Arena MCP credential ``IsolatedSessions`` owns.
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
        self._sessions: IsolatedSessions = IsolatedSessions(arena_mcp_urls)
        self._registry: Registry[SubagentJob] = registry
        # Keep run activity beside job records; the registry loads only top-level *.json files.
        activity_dir = registry.path / _ACTIVITY_LOG_DIR
        self._activity_log: AppendLog[SubagentActivity] = AppendLog(activity_dir, record_type=SubagentActivity)
        gitignore = activity_dir / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text(_ACTIVITY_LOG_GITIGNORE, encoding="utf-8")
        self._task_manager: RunTaskManager = RunTaskManager()
        self._thread_dispatch_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._active_runs_by_thread: dict[tuple[str, str], str] = {}
        self._activity_by_run: dict[str, deque[SubagentActivity]] = {}
        self._activity_sequences: dict[str, int] = {}
        self._pending_activity_by_run: dict[str, dict[int, SubagentActivity]] = {}
        # Unresolved permission requests by run and permission ID. They live only
        # in this process, which is the only one that can deliver a choice.
        self._pending_permissions_by_run: dict[str, dict[str, SubagentActivity]] = {}
        self._activity_flush_handles: dict[str, asyncio.TimerHandle] = {}
        self._published_job_terminal_run_ids: set[str] = set()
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
            update_lifecycle=self._update_lifecycle,
            max_concurrent=max_concurrent,
            workspace_root=root,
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
        may name in ``arena_mcp`` to its URL; a dispatch that needs a missing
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

        Every session directory that an ended run recorded is deleted,
        including those a crash left behind.
        """
        if self._started:
            return
        stats = await self._reconciler.reconcile()
        await self._sessions.wait()
        self._sessions.remove_leftovers(self._registry.list_all())
        _LOGGER.info("Reconciled subagent jobs: %s.", stats)

    @override
    async def stop_all(self) -> None:
        """Refuse new work, cancel running tasks, release isolated runs, and close all backends.

        Jobs keep their nonterminal status for the next reconciliation, but
        isolated runs lose their credentials, sessions, and directories here.
        """
        self._closing = True
        _LOGGER.info("Stopping subagent tasks and %d backends.", len(self._backends))
        for run_id in tuple(self._pending_activity_by_run):
            self._flush_activity(run_id)
        try:
            await self._task_manager.cancel_all()
            for job in self.list_jobs(alive_only=True):
                self._sessions.release(self._backends.get(job.subagent), job)
            await self._sessions.wait()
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
        session is created until the run ends; any other value resolves to
        ``None``. Resolution takes no lock, so it never waits on dispatch.
        """
        run_id = self._sessions.resolve(token)
        if run_id is None:
            return None
        job = self._registry.get(run_id)
        if job is None or job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
            return None
        return run_id

    async def dispatch(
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
        """Snapshot an experiment's conversation and dispatch it with the experiment's inputs.

        Every subagent receives the same inputs, and its backend prepares the
        saved prompt from them. A resumable agent reuses the experiment's
        latest thread, omitting confirmed prior context and its own previous
        final response; a new thread gets the whole history. An isolated
        agent starts a fresh session for every run.

        After scheduling, return without yielding so the caller can persist
        its own state before the backend invokes the job. Raises
        ``SubagentNotConnectedError`` once shutdown has begun.
        """
        self._raise_if_closing()
        backend = self._get_backend(subagent_name)
        saved_messages = [message.model_copy(deep=True) for message in messages]
        metadata = {**(launch_metadata or {}), "experiment_id": experiment_id}
        paths = {"run_dir": run_dir, "src_dir": src_dir, "report_path": report_path, "plan_path": plan_path}
        for name, path in paths.items():
            if path is not None:
                # Validate metadata paths before scheduling external work.
                resolve_project_path(self._workspace_root, path)
                metadata[name] = Path(path).as_posix()
        prompt = backend.prepare_prompt(metadata)
        if backend.isolated:
            return await self._dispatch_isolated(subagent_name, backend, prompt, saved_messages, metadata)
        # One experiment keeps one session per resumable worker. Stopping a turn
        # does not replace that session; an active session hits the busy guard.
        earlier_runs = [
            job for job in self.list_jobs(launch_metadata={"experiment_id": experiment_id})
            if backend.resumable and job.subagent == subagent_name and job.thread_id is not None
        ]
        previous = max(earlier_runs, key=lambda job: job.created_at, default=None)
        if previous is None:
            thread_id = await backend.new()
            await self._abort_if_closing(backend)
            job = self._create_job(subagent_name, prompt, saved_messages, thread_id=thread_id, launch_metadata=metadata)
            return self._schedule(job, backend)
        assert previous.thread_id is not None
        lock = self._thread_dispatch_locks.setdefault((subagent_name, previous.thread_id), asyncio.Lock())
        async with lock:
            active_run_ids = tuple(
                job.run_id
                for job in self._registry.list_all()
                if job.subagent == subagent_name
                if job.thread_id == previous.thread_id and job.status not in TERMINAL_SUBAGENT_JOB_STATUSES
            )
            if active_run_ids:
                raise SubagentThreadBusyError(subagent_name, previous.thread_id, active_run_ids)
            thread_id = await backend.resume(previous.thread_id)
            await self._abort_if_closing(backend)
            # A resumed thread holds the earlier conversation; a session that replaced it gets the whole history.
            if thread_id == previous.thread_id:
                saved_messages = _new_messages_since(previous, saved_messages)
            job = self._create_job(subagent_name, prompt, saved_messages, thread_id=thread_id, launch_metadata=metadata)
        return self._schedule(job, backend)

    async def _dispatch_isolated(
        self,
        subagent_name: str,
        backend: SubagentBackend,
        prompt: str,
        messages: list[ConversationMessage],
        metadata: dict[str, object],
    ) -> SubagentJob:
        """Dispatch a run in a fresh session with its own directory and, if configured, Arena MCP credential.

        The job is saved, and its credential granted, before its session
        exists, so the credential already resolves while the agent connects to
        the injected MCP server. A failure before scheduling fails the job and
        releases its credential, session, and directory before the error is raised.
        """
        session = self._sessions.open(subagent_name, backend, metadata)
        try:
            job = self._create_job(
                subagent_name, prompt, messages, launch_metadata=metadata, session_dir=str(session.directory),
            )
        except BaseException:
            await self._sessions.release_session(None, subagent_name, None, session.directory)
            raise
        run_id = job.run_id
        self._sessions.grant(session, run_id)
        created: list[str] = []

        def session_created(session_id: str) -> None:
            # Route activity that the agent reports while Arena configures the session to this run.
            created.append(session_id)
            self._active_runs_by_thread[(subagent_name, session_id)] = run_id

        context = SubagentSessionContext(
            cwd=session.directory, mcp_servers=session.mcp_servers, title=f"Arena {subagent_name} {run_id}",
            on_created=session_created,
        )
        thread_id: str | None = None
        try:
            thread_id = await backend.new(context)
            self._raise_if_closing()
            job.thread_id = thread_id
            job.updated_at = datetime.now(UTC)
            self._registry.save(job)
        except BaseException as exc:
            for session_id in created:
                self._active_runs_by_thread.pop((subagent_name, session_id), None)
            detail = _CLOSING_MESSAGE if self._closing else str(exc) or type(exc).__name__
            reason = f"The {subagent_name} session could not start: {detail}"
            if session.token is not None:
                reason = reason.replace(session.token, _REDACTED)
            # Release everything first: saving the failed job can fail too.
            self._sessions.revoke(run_id)
            await self._sessions.release_session(backend, subagent_name, thread_id, session.directory)
            with suppress(Exception):
                await self._end_unscheduled(run_id, SubagentJobStatus.FAIL, reason)
            if self._closing:
                # Shutdown may have closed the backend while it created this session.
                await backend.close()
            if session.token is not None and session.token in str(exc):
                raise RuntimeError(reason) from None
            raise
        return self._schedule(job, backend)

    def _schedule(self, job: SubagentJob, backend: SubagentBackend) -> SubagentJob:
        """Publish and schedule an accepted job, returning without yielding to the event loop."""
        assert job.thread_id is not None
        self._active_runs_by_thread[(job.subagent, job.thread_id)] = job.run_id
        if self._event_bus is not None:
            JobScheduled(job_event_payload(job)).publish(self._event_bus)
        self._task_manager.schedule(job.run_id, self._runner.run_job(job.run_id, backend))
        _LOGGER.info("Scheduled subagent job %s for %s on thread %s.", job.run_id, job.subagent, job.thread_id)
        return self.get_job(job.run_id)

    async def _end_unscheduled(self, run_id: str, status: SubagentJobStatus, reason: str) -> None:
        """End a run that was never scheduled and wait until its resources are released."""
        job = self.get_job(run_id)
        if job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
            return
        cleanup = self._finish(job, status, reason)
        if cleanup is not None:
            await asyncio.gather(cleanup, return_exceptions=True)
        self._publish_job_terminal(job)

    async def _abort_if_closing(self, backend: SubagentBackend) -> None:
        """Stop work that a backend began while shutdown closed it, then refuse the dispatch."""
        if self._closing:
            # Shutdown may have closed this backend while it was starting a process.
            await backend.close()
            raise SubagentNotConnectedError(_CLOSING_MESSAGE)

    def _raise_if_closing(self) -> None:
        """Refuse new work once shutdown has begun."""
        if self._closing:
            raise SubagentNotConnectedError(_CLOSING_MESSAGE)

    async def stop_run(self, run_id: str) -> None:
        """Stop a live run and wait until its work and resources are released; an ended run is left unchanged.

        A live run without a thread never reached its backend: its failed
        dispatch could not save its end, so it only ends as cancelled. Callers
        that stop an experiment's runs hold the experiment's lock, so no
        dispatch is still creating the run's session.
        """
        job = self.get_job(run_id)
        if job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
            return
        reason = f"cancelled by stop_run for {run_id}"
        if job.thread_id is None:
            await self._end_unscheduled(run_id, SubagentJobStatus.CANCELLED, reason)
            return
        backend = self._get_backend(job.subagent)
        key = (job.subagent, job.thread_id)
        cleanup: asyncio.Task[None] | None = None
        # Serialize stopping with dispatches that resume the same thread.
        async with self._thread_dispatch_locks.setdefault(key, asyncio.Lock()):
            if job.status is SubagentJobStatus.PENDING and not job.submission_started:
                # A queued invocation must not start while the backend stop yields.
                self._task_manager.cancel(run_id)
            await backend.stop(job.thread_id)
            job = self.get_job(run_id)
            if job.status not in TERMINAL_SUBAGENT_JOB_STATUSES:
                cleanup = self._finish(job, SubagentJobStatus.CANCELLED, reason)
                # The backend has stopped, so the run's local watcher is no longer needed.
                self._task_manager.cancel(run_id)
            # Finish the run's local work before another dispatch can reuse its agent session.
            if self._task_manager.owns(run_id):
                await asyncio.gather(self._task_manager[run_id], return_exceptions=True)
        if not backend.resumable:
            # No dispatch resumes this thread, so it needs no lock; current holders keep theirs.
            self._thread_dispatch_locks.pop(key, None)
        if cleanup is not None:
            # Isolated sessions end with their runs; release them before reporting the stop.
            await asyncio.gather(cleanup, return_exceptions=True)
        self._publish_job_terminal(job)
        _LOGGER.info("Stopped subagent job %s.", run_id)

    ## JOB STATE UPDATE CALLBACK FOR THE JOB RUNNER

    def _update_lifecycle(self, run_id: str, update: SubagentLifecycleUpdate) -> SubagentJob:
        """Persist one lifecycle update and publish its resulting event.

        The first ending wins: a run that already ended keeps its result, and
        a later ending only makes sure that its end was published.
        """
        job = self.get_job(run_id)
        if job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
            if isinstance(update, (JobFinished, BackendObserved)):
                self._publish_job_terminal(job)
            return job
        if job.thread_id is not None:
            self._active_runs_by_thread[(job.subagent, job.thread_id)] = run_id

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
    ) -> asyncio.Task[None] | None:
        """Save a job's terminal state, end its live state, and release its isolated resources.

        Callers publish the terminal event once every affected record is
        saved. Returns the task releasing an isolated session and directory.
        """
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
        return self._sessions.release(self._backends.get(job.subagent), job)

    def _publish_job_terminal(self, job: SubagentJob) -> None:
        """Publish one terminal event per job for this service process."""
        if self._event_bus is None or job.run_id in self._published_job_terminal_run_ids:
            return
        self._published_job_terminal_run_ids.add(job.run_id)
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
            active_jobs = [
                job
                for job in self._registry.list_all()
                if job.subagent == subagent_name
                and job.thread_id == thread_id
                and job.status not in TERMINAL_SUBAGENT_JOB_STATUSES
            ]
            if not active_jobs:
                return
            run_id = max(active_jobs, key=lambda job: job.created_at).run_id
            self._active_runs_by_thread[(subagent_name, thread_id)] = run_id

        if update.kind is SubagentActivityKind.ASSISTANT:
            # Whitespace between streamed chunks is part of the text, but alone it
            # cannot start a new entry.
            items = self._activity_by_run.get(run_id)
            continues_text = items is not None and bool(items) and items[-1].kind is SubagentActivityKind.ASSISTANT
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
            activity = SubagentActivity(
                run_id=run_id,
                thread_id=thread_id,
                sequence=self._next_activity_sequence(run_id),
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

    def _next_activity_sequence(self, run_id: str) -> int:
        """Return a run's next activity sequence; a run reports activity in one process only."""
        sequence = self._activity_sequences.get(run_id, 0) + 1
        self._activity_sequences[run_id] = sequence
        return sequence

    def _create_job(
        self,
        subagent_name: str,
        prompt: str,
        messages: list[ConversationMessage],
        *,
        launch_metadata: dict[str, object],
        thread_id: str | None = None,
        session_dir: str | None = None,
    ) -> SubagentJob:
        """Create and persist a pending subagent job."""
        now = datetime.now(UTC)
        job = SubagentJob(
            subagent=subagent_name,
            thread_id=thread_id,
            prompt=prompt,
            messages=messages,
            launch_metadata=launch_metadata,
            submission_started=False,
            session_dir=session_dir,
            created_at=now,
            updated_at=now,
        )
        self._registry.save(job)
        return job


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


def _new_messages_since(previous: SubagentJob, messages: list[ConversationMessage]) -> list[ConversationMessage]:
    """Return the messages that a resumed thread has not received, without the worker's own previous response.

    A successful turn confirms its input was delivered. Other terminal states
    may have stopped before delivery, so that turn's input is replayed as well
    as messages saved while it ran.
    """
    if previous.messages:
        replay_previous = previous.status is not SubagentJobStatus.DONE
        boundary = previous.messages[0 if replay_previous else -1].id
        start = next(
            (index + (0 if replay_previous else 1) for index, message in enumerate(messages) if message.id == boundary),
            0,
        )
    else:
        # Empty turns have no message ID to use as a boundary.
        start = next(
            (index for index, message in enumerate(messages) if message.created_at >= previous.created_at),
            len(messages),
        )
    return [message for message in messages[start:] if message.id != f"worker:{previous.run_id}"]
