# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Subagent service for dispatching work and recording job state."""

from __future__ import annotations

import logging
import os
import secrets
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import ClassVar

from typing_extensions import override

from ...config import REPO_ROOT, SUBAGENT_STORE, SubagentsConfig
from ...helpers import resolve_project_path
from ..eventbus import ApplicationService, EventBus
from ..registry import Registry
from .activity import ACTIVITY_PAGE_SIZE, RunActivity
from .backends import ProcessExecutor, SubagentBackend, build_subagent_backends
from .errors import SubagentNotConnectedError, SubagentPermissionError
from .events import JobCancelled, JobEnd, JobScheduled, JobStart
from .models import (
    TERMINAL_SUBAGENT_JOB_STATUSES,
    BackendObserved,
    ConversationMessage,
    JobFinished,
    PermissionStateChanged,
    ProcessExited,
    SessionOpened,
    SessionOptions,
    SessionSetupFailed,
    SteeringResult,
    SteeringStatus,
    SubagentActivity,
    SubagentJob,
    SubagentJobStatus,
    SubagentLifecycleUpdate,
    SubagentStatus,
    SubagentTurnState,
    SubmissionStarted,
)
from .reconciler import SubagentServiceReconciler
from .runner import SubagentJobRunner, job_event_payload, remove_session_dir

_LOGGER = logging.getLogger(__name__)
_ACTIVITY_LOG_DIR = "activity"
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
        session_root: Path | str | None = None,
        arena_mcp_urls: Mapping[str | tuple[str, str], str] | None = None,
        ensure_ready: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        super().__init__(event_bus=event_bus)

        # Initialize core service components.
        root = Path(workspace_root).expanduser().resolve()
        self._workspace_root = root
        # Isolated runs' working directories, by real path so that removal can check it contains them.
        self._session_root = Path(os.path.realpath(session_root)) if session_root is not None else None
        self._backends: dict[str, SubagentBackend] = dict(backends)
        self._registry: Registry[SubagentJob] = registry
        self._ensure_ready = ensure_ready

        # Initialize run execution: the runner and restart reconciliation.
        self._runner: SubagentJobRunner = SubagentJobRunner(
            get_job=self.get_job,
            experiment_jobs=lambda experiment_id: self.list_jobs(launch_metadata={"experiment_id": experiment_id}),
            update_lifecycle=self._update_lifecycle,
            max_concurrent=max_concurrent,
            workspace_root=root,
            session_root=self._session_root,
            arena_mcp_urls=arena_mcp_urls,
        )
        self._reconciler: SubagentServiceReconciler = SubagentServiceReconciler(
            backends=self._backends,
            list_jobs=self.list_jobs,
            update_lifecycle=self._update_lifecycle,
        )

        # Initialize and create the activity log to store subagent traces.
        self._activity: RunActivity = RunActivity(
            registry.path / _ACTIVITY_LOG_DIR, on_waiting=self._set_waiting, event_bus=event_bus,
        )

        # Set first by shutdown; afterwards no dispatch may start backend work.
        self._closing: bool = False

        # Prepare each backend.
        for subagent_name, backend in self._backends.items():
            backend.set_workspace_root(root)
            # Each backend reports its agents' activity straight to the run activity.
            backend.set_activity_sink(partial(self._activity.record, subagent_name))

    @classmethod
    @override
    def from_config(
        cls,
        config: SubagentsConfig,
        *,
        registry_path: Path | str | None = None,
        max_concurrent: int | None = None,
        event_bus: EventBus | None = None,
        arena_mcp_urls: Mapping[str | tuple[str, str], str] | None = None,
        executors: Mapping[str, ProcessExecutor] | None = None,
        ensure_ready: Callable[[str], Awaitable[None]] | None = None,
        session_root: Path | None = None,
    ) -> SubagentService:
        """Build a service from subagent config and a registry path.

        ``arena_mcp_urls`` maps each Arena MCP endpoint name that a subagent
        may name in ``arena_mcp`` to its URL; a run that needs a missing
        endpoint fails clearly. A ``(subagent, endpoint)`` key overrides the URL
        for one worker, allowing host and sandbox workers to share an endpoint.
        ``executors`` start the named subagents'
        processes elsewhere, such as in their OpenShell sandboxes.
        ``ensure_ready`` checks the execution environment before dispatch.
        ``session_root`` holds isolated runs' working directories; it must lie
        outside the project, /tmp, and $TMPDIR, which agents can write. Without
        it, isolated runs fail.
        """
        return cls(
            backends=build_subagent_backends(config.backend_configs(), config.backend_descriptions(), executors),
            registry=Registry(
                SUBAGENT_STORE if registry_path is None else registry_path,
                record_type=SubagentJob,
                key=lambda job: job.run_id,
            ),
            max_concurrent=config.max_concurrent if max_concurrent is None else max_concurrent,
            event_bus=event_bus,
            session_root=session_root,
            arena_mcp_urls=arena_mcp_urls,
            ensure_ready=ensure_ready,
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
            if self._session_root is not None:
                remove_session_dir(self._session_root, job.subagent, job.run_id)
        _LOGGER.info("Reconciled subagent jobs: %s.", stats)

    @override
    async def start_all(self) -> None:
        """Prepare backends before the API and experiment progression start."""
        for backend in self._backends.values():
            await backend.prepare()

    @override
    async def stop_all(self) -> None:
        """Refuse new work, cancel running tasks, and close all backends.

        Jobs keep their nonterminal status for the next reconciliation; each
        cancelled run releases its isolated session as it ends.
        """
        self._closing = True
        _LOGGER.info("Stopping subagent tasks and %d backends.", len(self._backends))

        # Flush all pending activity file writes.
        self._activity.flush_all()
        try:
            # Cancel all running tasks and close all backends.
            await self._runner.cancel_all()
            for backend in self._backends.values():
                await backend.close()
        finally:
            # Backends can still report activity while their turns and processes shut down.
            self._activity.flush_all()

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

    async def ensure_ready(self, subagent_name: str) -> None:
        """Check that the subagent's execution environment can accept new work."""
        if self._closing:
            raise SubagentNotConnectedError(_CLOSING_MESSAGE)
        if self._ensure_ready is not None:
            await self._ensure_ready(subagent_name)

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
        limit: int = ACTIVITY_PAGE_SIZE,
    ) -> list[SubagentActivity]:
        """Return one page of a job's activity in sequence order: the latest entries, or those before a sequence."""
        self.get_job(run_id)
        return self._activity.page(run_id, before=before, limit=limit)

    def list_pending_permissions(self, run_id: str | None = None) -> list[SubagentActivity]:
        """Return unresolved permission requests, oldest first, optionally for one job."""
        if run_id is not None:
            self.get_job(run_id)
        return self._activity.pending_permissions(run_id)

    async def resolve_permission(self, run_id: str, permission_id: str, option_id: str) -> None:
        """Send a user's permission choice to the backend running the job."""
        job = self.get_job(run_id)
        if job.status in TERMINAL_SUBAGENT_JOB_STATUSES or job.thread_id is None:
            raise SubagentPermissionError("Subagent job is not awaiting a permission decision.")
        backend = self._get_backend(job.subagent)
        await backend.resolve_permission(job.thread_id, permission_id, option_id)

    async def steer_run(self, run_id: str, text: str) -> SteeringResult:
        """Deliver text to one live run's agent through its backend, never to any other run.

        The run is checked again here, so a message for a run that ended
        meanwhile is reported as not delivered rather than reaching a later
        run on the same agent. A run that has not submitted its turn has
        nothing to steer, and nothing is sent. No lock is held, so steering
        never waits on the run's own turn. A failure after sending is reported
        as unconfirmed, with a fixed explanation; the error is logged.
        """
        job = self.get_job(run_id)
        if job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
            return SteeringResult(SteeringStatus.NOT_DELIVERED, "The run has ended.")
        if job.thread_id is None or not job.submission_started:
            return SteeringResult(SteeringStatus.UNSUPPORTED, "The run has not started its turn yet.")
        try:
            return await self._get_backend(job.subagent).steer(job.thread_id, text)
        except Exception as exc:
            _LOGGER.warning("Steering run %s failed: %s", run_id, exc)
            return SteeringResult(SteeringStatus.UNCONFIRMED, "The steering request failed.")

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
        session: SessionOptions | None = None,
    ) -> SubagentJob:
        """Save a job with an experiment's inputs and conversation, and schedule its run.

        Every subagent receives the same inputs, and its backend prepares the
        saved prompt from them. ``session`` says how the run's session opens, as
        the experiment's stage requires. The run opens its session once it starts, so
        dispatch never waits on a backend and returns before the run begins.
        Use ``ensure_ready`` first to check the subagent's execution environment.
        Raises ``SubagentNotConnectedError`` once shutdown has begun.
        """
        if self._closing:
            raise SubagentNotConnectedError(_CLOSING_MESSAGE)

        # Validate project paths and build the launch metadata before scheduling the run.
        backend = self._get_backend(subagent_name)
        metadata = {**(launch_metadata or {}), "experiment_id": experiment_id}
        paths = {"run_dir": run_dir, "src_dir": src_dir, "report_path": report_path, "plan_path": plan_path}
        for name, path in paths.items():
            if path is not None:
                # Validate metadata paths before scheduling external work.
                resolve_project_path(self._workspace_root, path)
                metadata[name] = Path(path).as_posix()
        session = session or SessionOptions()
        if session.arena_mcp is not None:
            # A server name of the run's own, which no server from the agent's configuration can take.
            metadata["arena_mcp_server"] = f"arena_{session.arena_mcp}_{secrets.token_hex(4)}"

        # Prepare the prompt.
        prompt = backend.prepare_prompt(metadata)

        # Create and save the job.
        job = SubagentJob(
            subagent=subagent_name,
            session=session,
            prompt=prompt,
            messages=[message.model_copy(deep=True) for message in messages],
            launch_metadata=metadata,
            submission_started=False,
        )
        self._registry.save(job)

        # Publish the job scheduled event if an event bus is configured.
        if self._event_bus is not None:
            JobScheduled(job_event_payload(job)).publish(self._event_bus)

        # Schedule the job run.
        self._runner.start(job.run_id, backend)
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
        await self._runner.cancel(run_id)
        _ = self._update_lifecycle(
            run_id, BackendObserved(SubagentJobStatus.CANCELLED, f"cancelled by stop_run for {run_id}"),
        )

    ## JOB STATE UPDATE CALLBACK FOR THE JOB RUNNER

    def _update_lifecycle(self, run_id: str, update: SubagentLifecycleUpdate) -> SubagentJob:
        """Persist one lifecycle update and publish its resulting event.

        The first ending wins: a run that already ended ignores later updates,
        and whoever ended it published its end.
        """
        # Ignore updates for a run that already ended.
        job = self.get_job(run_id)
        if job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
            return job

        # Record the run's session thread and route that thread's activity to the run.
        if isinstance(update, SessionOpened):
            job.thread_id = update.thread_id
            if update.messages is not None:
                job.messages = update.messages
            job.updated_at = datetime.now(UTC)
            self._registry.save(job)
            self._activity.link(job.subagent, update.thread_id, run_id)
            return job

        if isinstance(update, SessionSetupFailed):
            job.session_setup_failures.append(update.failure)
            job.updated_at = datetime.now(UTC)
            self._registry.save(job)
            return job

        # Record the exit of an evaluation's process, so a restart can recover its result.
        if isinstance(update, ProcessExited):
            job.return_code = update.return_code
            job.updated_at = datetime.now(UTC)
            self._registry.save(job)
            return job

        response: str | None
        if isinstance(update, JobFinished):
            # A finished turn ends the run; only a completed turn's metrics are kept.
            status, response = _job_status_from_turn_state(update.result.state), update.result.output
            metrics = update.result.metrics if status is SubagentJobStatus.DONE else None
        elif isinstance(update, BackendObserved):
            # A stop, a backend failure, or a restart ends the run outside a finished turn.
            status, response, metrics = update.status, update.response, None
        else:
            # Mark the run as running, or as waiting for a permission choice.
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

            # Publish the start once, when the run leaves PENDING.
            if previous_status is SubagentJobStatus.PENDING and self._event_bus is not None:
                JobStart(job_event_payload(job)).publish(self._event_bus)
            if job.status is not previous_status:
                _LOGGER.info("Subagent job %s is %s.", run_id, job.status.value)
            return job

        # End the run: save its final state before publishing, and drop its live state.
        job.status, job.response, job.metrics = status, response, metrics
        job.updated_at = job.finished_at = datetime.now(UTC)
        self._registry.save(job)
        self._activity.close(run_id)
        if self._event_bus is not None:
            event_type = JobCancelled if status is SubagentJobStatus.CANCELLED else JobEnd
            event_type(job_event_payload(job)).publish(self._event_bus)
        _LOGGER.info("Subagent job %s ended with status %s.", run_id, status.value)
        return job

    def _set_waiting(self, run_id: str, waiting: bool) -> None:
        """Record whether a run waits for a permission choice, as its activity reports."""
        _ = self._update_lifecycle(run_id, PermissionStateChanged(waiting=waiting))


def _job_status_from_turn_state(state: SubagentTurnState) -> SubagentJobStatus:
    """Map a backend turn state to a persisted job status."""
    if state == "completed":
        return SubagentJobStatus.DONE
    if state == "cancelled":
        return SubagentJobStatus.CANCELLED
    return SubagentJobStatus.FAIL
