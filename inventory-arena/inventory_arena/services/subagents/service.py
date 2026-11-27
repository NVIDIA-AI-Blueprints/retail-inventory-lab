# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Subagent service for dispatching work and recording job state."""

from __future__ import annotations

import logging
import secrets
import shutil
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
from ..registry import Registry
from .activity import ACTIVITY_PAGE_SIZE, RunActivity
from .backends import SubagentBackend, SubagentStatus, build_sandboxed_subagent_backend, build_subagent_backends
from .backends.protocol import SubagentTurnState
from .errors import SubagentDispatchRefusedError, SubagentNotConnectedError, SubagentPermissionError
from .events import ExecutionChanged, JobCancelled, JobEnd, JobScheduled, JobStart
from .models import (
    TERMINAL_SUBAGENT_JOB_STATUSES,
    SessionOptions,
    SubagentActivity,
    SubagentJob,
    SubagentJobStatus,
)
from .reconciler import SubagentServiceReconciler
from .runner import (
    BackendObserved,
    ExecutionRecorded,
    JobFinished,
    PermissionStateChanged,
    ProcessExited,
    RunNotice,
    SessionOpened,
    SubagentJobRunner,
    SubagentLifecycleUpdate,
    SubmissionStarted,
    job_event_payload,
    remove_session_dir,
)
from .sandbox.decision import OpenShellSetting
from .sandbox.errors import SandboxCleanupError
from .sandbox.lifecycle import delete_and_verify, sweep_project_sandboxes
from .sandbox.openshell import EXECUTABLE, CliError, CliNotFound, OpenShellCli
from .sandbox.settings import SandboxLaunch, SandboxSettings
from .sandbox.status import ExecutionStatus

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
        arena_mcp_urls: Mapping[str, str] | None = None,
        openshell: OpenShellSetting = False,
        sandbox: SandboxSettings | None = None,
        execution_status: ExecutionStatus | None = None,
    ) -> None:
        super().__init__(event_bus=event_bus)

        # Initialize core service components.
        root = Path(workspace_root).expanduser().resolve()
        self._workspace_root = root
        self._backends: dict[str, SubagentBackend] = dict(backends)
        self._registry: Registry[SubagentJob] = registry
        self._sandbox: SandboxSettings | None = sandbox
        # Where runs execute, as the Dashboard shows it; every change is published as an event.
        self._execution: ExecutionStatus = execution_status or ExecutionStatus(openshell=openshell, ready=False)
        self._execution.on_change = self._publish_execution
        # Each sandboxed run's own agent backend, by run ID. Only the service and the run's task know it.
        self._run_backends: dict[str, SubagentBackend] = {}

        # Initialize run execution: the runner and restart reconciliation. Only ACP subagents can run in a sandbox.
        self._runner: SubagentJobRunner = SubagentJobRunner(
            get_job=self.get_job,
            experiment_jobs=lambda experiment_id: self.list_jobs(launch_metadata={"experiment_id": experiment_id}),
            update_lifecycle=self._update_lifecycle,
            max_concurrent=max_concurrent,
            workspace_root=root,
            arena_mcp_urls=arena_mcp_urls,
            openshell=openshell,
            sandbox=sandbox,
            sandboxable=frozenset(name for name, backend in self._backends.items() if backend.type == "acp"),
            build_sandboxed_backend=self._build_sandboxed_backend,
            status=self._execution,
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
        arena_mcp_urls: Mapping[str, str] | None = None,
        openshell: OpenShellSetting = False,
        sandbox: SandboxSettings | None = None,
        execution_status: ExecutionStatus | None = None,
    ) -> SubagentService:
        """Build a service from subagent config and a registry path.

        ``arena_mcp_urls`` maps each Arena MCP endpoint name that a subagent
        may name in ``arena_mcp`` to its URL on the host; a run that needs a
        missing endpoint fails clearly. ``openshell`` and ``sandbox`` decide
        where runs execute; the default keeps every run on the host.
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
            openshell=openshell,
            sandbox=sandbox,
            execution_status=execution_status,
        )

    def execution_summary(self) -> dict[str, object]:
        """Return where developer and judge runs execute, in the shape the Dashboard reads."""
        return self._execution.summary()

    def _publish_execution(self) -> None:
        """Publish the execution summary after it changed, so open Dashboards refresh the indicator."""
        if self._event_bus is not None:
            ExecutionChanged(self.execution_summary()).publish(self._event_bus)

    @override
    async def reconcile(self) -> None:
        """End the jobs that were alive when the previous process stopped, then sweep leftover sandboxes.

        A run releases its session before its end is recorded, so only these
        runs can have left a session directory behind, after a crash. No run is
        live at this point, so every sandbox of this project is leftover.
        """
        alive = self.list_jobs(alive_only=True)
        stats = await self._reconciler.reconcile()
        for job in alive:
            remove_session_dir(job.subagent, job.run_id)
        await self._sweep_sandboxes()
        _LOGGER.info("Reconciled subagent jobs: %s.", stats)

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

    def _backend_for_run(self, run_id: str, subagent_name: str) -> SubagentBackend:
        """Return the backend that runs a job: its sandboxed run's own backend, or the subagent's host backend."""
        return self._run_backends.get(run_id) or self._get_backend(subagent_name)

    def _build_sandboxed_backend(self, launch: SandboxLaunch) -> SubagentBackend:
        """Create the agent backend of one sandboxed run, owned by that run until it ends."""
        if self._sandbox is None:
            raise RuntimeError("sandboxed runs need sandbox settings")
        config = self._sandbox.agents[launch.subagent]
        backend = build_sandboxed_subagent_backend(
            launch.subagent, config, self._get_backend(launch.subagent).description, launch,
        )
        backend.set_workspace_root(self._workspace_root)
        backend.set_activity_sink(partial(self._activity.record, launch.subagent))
        self._run_backends[launch.run_id] = backend
        return backend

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
        backend = self._backend_for_run(run_id, job.subagent)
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
        session: SessionOptions | None = None,
    ) -> SubagentJob:
        """Save a job with an experiment's inputs and conversation, and schedule its run.

        Every subagent receives the same inputs, and its backend prepares the
        saved prompt from them. ``session`` says how the run's session opens, as
        the experiment's stage requires. The run opens its session once it starts, so
        dispatch never waits on a backend and returns before the run begins.
        Raises ``SubagentNotConnectedError`` once shutdown has begun.
        """
        if self._closing:
            raise SubagentNotConnectedError(_CLOSING_MESSAGE)
        # Only developer runs block here; a judge's unverified cleanup is a warning (see ensure_dispatch_allowed).
        blocking = [job for job in self._unresolved_cleanups(experiment_id) if not job.session.isolated]
        if blocking:
            raise SubagentDispatchRefusedError(_unverified_cleanup_message(experiment_id, blocking))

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

    async def ensure_dispatch_allowed(self, experiment_id: str) -> None:
        """Retry each unverified sandbox cleanup of an experiment's runs; refuse while a developer's stays unverified.

        Each run whose cleanup is recorded as ``unverified`` gets one teardown retry
        against its recorded sandbox name: delete, then verify absence. A retry that
        verifies absence clears the flag. A developer run is sandboxed with writable
        mounts, so a cleanup that still cannot be verified refuses the dispatch with
        the sandbox name. A judge run is only warned about and never blocks: its
        sandbox writes only its scratch directory and a fresh state directory, never
        the experiment's run or source directories or any retained state.
        """
        if self._closing:
            return
        blocking: list[SubagentJob] = []
        for job in self._unresolved_cleanups(experiment_id):
            if await self._retry_cleanup(job):
                self._record_cleanup(job, "verified")
            elif job.session.isolated:
                _LOGGER.warning(
                    "Judge run %s of experiment %s: sandbox %s is still not confirmed deleted; dispatch continues.",
                    job.run_id, experiment_id, _execution_field(job, "sandbox") or "(unrecorded)",
                )
            else:
                blocking.append(job)
        if blocking:
            raise SubagentDispatchRefusedError(_unverified_cleanup_message(experiment_id, blocking))

    def _unresolved_cleanups(self, experiment_id: str) -> list[SubagentJob]:
        """Return the experiment's runs whose sandbox cleanup is recorded as unverified."""
        return [
            job for job in self.list_jobs(launch_metadata={"experiment_id": experiment_id})
            if _execution_field(job, "cleanup") == "unverified"
        ]

    async def _retry_cleanup(self, job: SubagentJob) -> bool:
        """Delete a run's recorded sandbox and verify its absence; False when that cannot be confirmed."""
        name = _execution_field(job, "sandbox")
        if name is None or shutil.which(EXECUTABLE) is None:
            return False
        gateway = self._sandbox.gateway if self._sandbox is not None else None
        try:
            await delete_and_verify(OpenShellCli(gateway=gateway), name)
        except (SandboxCleanupError, CliError, ValueError, OSError):
            return False
        return True

    def _record_cleanup(self, job: SubagentJob, state: str) -> None:
        """Set the cleanup state in a run's execution record, keeping the rest of the record."""
        current = job.launch_metadata.get("execution")
        base: dict[str, object] = dict(current) if isinstance(current, dict) else {}
        execution: dict[str, object] = {**base, "cleanup": state}
        _ = self._update_lifecycle(job.run_id, ExecutionRecorded(execution))

    async def _sweep_sandboxes(self) -> None:
        """Delete every sandbox of this project; at startup no run owns one.

        Without sandbox settings there is no project label to sweep with, and
        without the CLI there is nothing to sweep, so both return quietly. A failed
        listing logs one warning and startup continues. A deletion that is not
        verified is recorded on its run as unverified, so the dispatch gate holds
        that experiment until the cleanup is confirmed.
        """
        settings = self._sandbox
        if settings is None:
            return
        if shutil.which(EXECUTABLE) is None:
            _LOGGER.debug("The openshell CLI is not on PATH; no leftover sandboxes to sweep.")
            return
        try:
            swept = await sweep_project_sandboxes(OpenShellCli(gateway=settings.gateway), settings.project)
        except CliNotFound:
            _LOGGER.debug("The openshell CLI is not on PATH; no leftover sandboxes to sweep.")
            return
        except (CliError, ValueError, OSError):
            _LOGGER.warning("Unable to list OpenShell sandboxes at startup; continuing without the sweep.")
            return
        for sandbox in swept:
            if sandbox.verified:
                _LOGGER.info("Deleted leftover sandbox %s.", sandbox.name)
            else:
                _LOGGER.warning("OpenShell did not confirm that leftover sandbox %s was deleted.", sandbox.name)
            job = self._registry.get(sandbox.run_id) if sandbox.run_id is not None else None
            if job is not None and _execution_field(job, "sandbox") == sandbox.name:
                self._record_cleanup(job, "verified" if sandbox.verified else "unverified")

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
            await self._backend_for_run(run_id, job.subagent).stop(job.thread_id)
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
        # Ignore updates for a run that already ended, except its execution record: the dispatch gate
        # and the startup sweep correct a sandbox's cleanup state after the run has ended.
        job = self.get_job(run_id)
        if job.status in TERMINAL_SUBAGENT_JOB_STATUSES and not isinstance(update, ExecutionRecorded):
            self._run_backends.pop(run_id, None)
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

        # Record the exit of an evaluation's process, so a restart can recover its result.
        if isinstance(update, ProcessExited):
            job.return_code = update.return_code
            job.updated_at = datetime.now(UTC)
            self._registry.save(job)
            return job

        # Record a sandboxed run's identity and cleanup state, or a notice about the run's execution.
        if isinstance(update, ExecutionRecorded):
            job.launch_metadata["execution"] = dict(update.execution)
            job.updated_at = datetime.now(UTC)
            self._registry.save(job)
            return job
        if isinstance(update, RunNotice):
            self._activity.notice(run_id, update.message)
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
        self._run_backends.pop(run_id, None)
        if self._event_bus is not None:
            event_type = JobCancelled if status is SubagentJobStatus.CANCELLED else JobEnd
            event_type(job_event_payload(job)).publish(self._event_bus)
        _LOGGER.info("Subagent job %s ended with status %s.", run_id, status.value)
        return job

    def _set_waiting(self, run_id: str, waiting: bool) -> None:
        """Record whether a run waits for a permission choice, as its activity reports."""
        _ = self._update_lifecycle(run_id, PermissionStateChanged(waiting=waiting))


def _execution_field(job: SubagentJob, key: str) -> str | None:
    """Return a string field of a run's execution record, or None when the record or field is absent."""
    execution = job.launch_metadata.get("execution")
    if not isinstance(execution, dict):
        return None
    value = execution.get(key)
    return value if isinstance(value, str) else None


def _unverified_cleanup_message(experiment_id: str, jobs: Sequence[SubagentJob]) -> str:
    """Name the experiment and each sandbox whose deletion OpenShell did not confirm."""
    sandboxes = ", ".join(_execution_field(job, "sandbox") or "(unrecorded)" for job in jobs)
    return (
        f"Experiment {experiment_id} cannot start a run: OpenShell did not confirm that sandbox {sandboxes} "
        "was deleted, so it may still be running."
    )


def _job_status_from_turn_state(state: SubagentTurnState) -> SubagentJobStatus:
    """Map a backend turn state to a persisted job status."""
    if state == "completed":
        return SubagentJobStatus.DONE
    if state == "cancelled":
        return SubagentJobStatus.CANCELLED
    return SubagentJobStatus.FAIL
