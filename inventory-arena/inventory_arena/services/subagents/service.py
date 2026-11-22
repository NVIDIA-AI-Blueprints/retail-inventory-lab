# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Subagent service for dispatching work and recording job state."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import ClassVar

from typing_extensions import override

from ...config import REPO_ROOT, SUBAGENT_STORE, EvaluationConfig, SubagentsConfig
from ...helpers import resolve_project_path
from ..eventbus import ApplicationService, EventBus
from ..experiments.conversation import ConversationMessage
from ..registry import AppendLog, Registry
from .backends import (
    SubagentActivityUpdate,
    SubagentBackend,
    SubagentStatus,
    build_subagent_backends,
)
from .backends.evaluation import EvaluationProcessBackend
from .backends.protocol import SubagentTurnState
from .errors import SubagentPermissionError, SubagentThreadBusyError
from .events import JobActivity, JobCancelled, JobEnd, JobScheduled, JobStart, JobStop
from .models import (
    EXPERIMENT_JOB_ROLE_METADATA_KEY,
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
from .task_manager import RunTaskManager

_LOGGER = logging.getLogger(__name__)
_MAX_ACTIVITY_ITEMS = 100
_MAX_ACTIVITY_MESSAGE_CHARS = 4_000
_ACTIVITY_FLUSH_INTERVAL_SECONDS = 1.0
_ACTIVITY_LOG_DIR = "activity"
# Run logs are bulky local diagnostics; keep them out of Git while the rest of
# .arena/ can be committed. The file keeps itself tracked so the rule travels.
_ACTIVITY_LOG_GITIGNORE = "*\n!.gitignore\n"


class SubagentService(ApplicationService):
    """Manage configured subagents and their persisted job records."""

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
        evaluation_config: EvaluationConfig | None = None,
    ) -> None:
        super().__init__(event_bus=event_bus)
        root = Path(workspace_root).expanduser().resolve()
        self._workspace_root = root
        self._backends: dict[str, SubagentBackend] = dict(backends)
        self._backends.setdefault(
            "evaluator", EvaluationProcessBackend(config=evaluation_config or EvaluationConfig()),
        )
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
            get_job=self.get_job,
            update_lifecycle=self._update_lifecycle,
            task_manager=self._task_manager,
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
        evaluation_config: EvaluationConfig | None = None,
    ) -> SubagentService:
        """Build a service from subagent config and a registry path."""
        return cls(
            backends=build_subagent_backends(config.backend_configs(), config.backend_descriptions()),
            registry=Registry(
                SUBAGENT_STORE if registry_path is None else registry_path,
                record_type=SubagentJob,
                key=lambda job: job.run_id,
            ),
            max_concurrent=config.max_concurrent if max_concurrent is None else max_concurrent,
            event_bus=event_bus,
            evaluation_config=evaluation_config,
        )

    @override
    async def reconcile(self) -> None:
        """Reconcile persisted nonterminal jobs after a service restart."""
        if self._started:
            return
        stats = await self._reconciler.reconcile()
        _LOGGER.info("Reconciled subagent jobs: %s.", stats)

    @override
    async def stop_all(self) -> None:
        """Cancel running job tasks and close all configured subagent backends."""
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

    async def dispatch(
        self,
        subagent_name: str,
        prompt: str | None = None,
        *,
        messages: Sequence[ConversationMessage] | None = None,
        experiment_id: str | None = None,
        run_dir: Path | None = None,
        src_dir: Path | None = None,
        report_path: Path | None = None,
        plan_path: Path | None = None,
        thread_id: str | None = None,
        launch_metadata: dict[str, object] | None = None,
        parent_run_id: str | None = None,
    ) -> SubagentJob:
        """Snapshot new conversation context and dispatch it with experiment metadata.

        Agent backends receive the saved job and build their own instructions.
        Reuse the experiment's thread when resumable, omitting confirmed
        prior context and the worker's own previous final response.
        Standalone callers may supply a prompt instead of a conversation.
        Evaluation stores the history but executes its exact process request.
        After scheduling, return without yielding so the experiment service can
        persist its lifecycle state before the backend invokes the job.
        """
        backend = self._get_backend(subagent_name)
        saved_messages = [message.model_copy(deep=True) for message in messages or ()]
        metadata = dict(launch_metadata or {})
        if experiment_id is not None:
            if not experiment_id.strip() or run_dir is None or src_dir is None:
                raise ValueError("Experiment dispatch requires an ID, run_dir, and src_dir.")
            metadata["experiment_id"] = experiment_id
            metadata[EXPERIMENT_JOB_ROLE_METADATA_KEY] = subagent_name
        paths = {
            "run_dir": run_dir,
            "src_dir": src_dir,
            "report_path": report_path,
            "plan_path": plan_path,
        }
        for name, path in paths.items():
            if path is not None:
                # Validate metadata paths before scheduling external work.
                resolve_project_path(self._workspace_root, path)
                metadata[name] = Path(path).as_posix()
        if isinstance(backend, EvaluationProcessBackend):
            if prompt is not None or thread_id is not None:
                raise ValueError("Evaluator dispatch does not accept a prompt or thread_id.")
            saved_run_dir = metadata.get("run_dir")
            saved_src_dir = metadata.get("src_dir")
            if not isinstance(saved_run_dir, str) or not isinstance(saved_src_dir, str):
                raise ValueError("Evaluator dispatch requires experiment run and source directories.")
            request = backend.prepare_request(Path(saved_run_dir), Path(saved_src_dir))
            task = request.model_dump_json()
            metadata.update(
                evaluation_request_id=request.request_id,
                evaluation_log_path=request.log_path.as_posix(),
            )
        else:
            if messages is None and (prompt is None or not prompt.strip()):
                raise ValueError(f"{subagent_name.capitalize()} dispatch requires a nonblank prompt.")
            task = prompt or ""
        launch_metadata = metadata
        # One experiment keeps one session per resumable worker. Stopping a turn
        # does not replace that session; an active session hits the busy guard.
        saved_experiment_id = metadata.get("experiment_id")
        experiment_jobs = []
        if isinstance(saved_experiment_id, str):
            experiment_jobs = [
                job for job in self.list_jobs(launch_metadata={"experiment_id": saved_experiment_id})
                if job.subagent == subagent_name
            ]
        if backend.resumable and experiment_jobs:
            latest = max(
                (job for job in experiment_jobs if job.thread_id is not None),
                key=lambda job: job.created_at, default=None,
            )
            if latest is not None:
                if thread_id is not None and thread_id != latest.thread_id:
                    raise ValueError(
                        f"Experiment {saved_experiment_id} already uses {subagent_name} thread {latest.thread_id}."
                    )
                thread_id = latest.thread_id
        if thread_id is not None and backend.resumable:
            lock = self._thread_dispatch_locks.setdefault((subagent_name, thread_id), asyncio.Lock())
            async with lock:
                active_run_ids = tuple(
                    job.run_id
                    for job in self._registry.list_all()
                    if job.subagent == subagent_name
                    if job.thread_id == thread_id and job.status not in TERMINAL_SUBAGENT_JOB_STATUSES
                )
                if active_run_ids:
                    raise SubagentThreadBusyError(subagent_name, thread_id, active_run_ids)
                active_thread_id = await backend.resume(thread_id)
                # Only omit prior messages when the same thread actually resumes.
                # A fresh session still needs its bounded experiment history.
                previous = max(
                    (job for job in experiment_jobs if job.thread_id == active_thread_id),
                    key=lambda job: job.created_at, default=None,
                )
                if previous is not None and active_thread_id == thread_id:
                    # A successful turn confirms its input was delivered. Other
                    # terminal states may have stopped before delivery, so replay
                    # that turn's input as well as messages saved while it ran.
                    if previous.messages:
                        replay_previous = previous.status is not SubagentJobStatus.DONE
                        boundary = previous.messages[0 if replay_previous else -1].id
                        start = next(
                            (index + (0 if replay_previous else 1) for index, message in enumerate(saved_messages)
                             if message.id == boundary),
                            0,
                        )
                    else:
                        # Empty turns have no message ID to use as a boundary.
                        start = next(
                            (index for index, message in enumerate(saved_messages)
                             if message.created_at >= previous.created_at),
                            len(saved_messages),
                        )
                    saved_messages = [
                        message for message in saved_messages[start:]
                        if message.id != f"worker:{previous.run_id}"
                    ]
                job = self._create_job(
                    subagent_name,
                    task,
                    messages=saved_messages,
                    thread_id=active_thread_id,
                    launch_metadata=launch_metadata,
                    parent_run_id=parent_run_id,
                )
        else:
            active_thread_id = await backend.new()
            job = self._create_job(
                subagent_name,
                task,
                messages=saved_messages,
                thread_id=active_thread_id,
                launch_metadata=launch_metadata,
                parent_run_id=parent_run_id,
            )
        self._active_runs_by_thread[(subagent_name, active_thread_id)] = job.run_id
        if self._event_bus is not None:
            JobScheduled(job_event_payload(job)).publish(self._event_bus)

        self._task_manager.schedule(job.run_id, self._runner.run_job(job.run_id, backend, active_thread_id))
        _LOGGER.info(
            "Scheduled subagent job %s for %s on thread %s.",
            job.run_id,
            subagent_name,
            active_thread_id,
        )
        return self.get_job(job.run_id)

    async def continue_interrupted_job(
        self,
        run_id: str,
        prompt: str | None = None,
        *,
        messages: Sequence[ConversationMessage] | None = None,
        launch_metadata: dict[str, object] | None = None,
    ) -> SubagentJob:
        """Continue an interrupted job as a new run on its existing subagent thread."""
        interrupted_job = self.get_job(run_id)
        if (
            interrupted_job.subagent == "evaluator"
            or interrupted_job.launch_metadata.get(EXPERIMENT_JOB_ROLE_METADATA_KEY) == "evaluator"
        ):
            raise ValueError("Evaluation processes cannot be continued; dispatch a new evaluation attempt.")
        if interrupted_job.status is not SubagentJobStatus.INTERRUPTED:
            raise ValueError(
                f"Only interrupted jobs can be continued. Job {run_id} has status {interrupted_job.status.value}."
            )
        if interrupted_job.resolution_run_id is not None:
            raise ValueError(f"Subagent job was already continued by {interrupted_job.resolution_run_id}")
        if interrupted_job.thread_id is None:
            raise ValueError(f"Interrupted subagent job has no thread ID: {run_id}")
        continued_job = await self.dispatch(
            interrupted_job.subagent,
            prompt,
            messages=messages,
            thread_id=interrupted_job.thread_id,
            launch_metadata={
                **interrupted_job.launch_metadata,
                **(launch_metadata or {}),
            },
            parent_run_id=interrupted_job.run_id,
        )
        interrupted_job.resolution_run_id = continued_job.run_id
        interrupted_job.updated_at = datetime.now(UTC)
        self._registry.save(interrupted_job)
        return continued_job

    async def stop_thread(
        self,
        subagent_name: str,
        thread_id: str,
    ) -> None:
        """Interrupt a running subagent thread."""
        backend = self._get_backend(subagent_name)
        # Serialize stopping with dispatches targeting the same thread.
        lock = self._thread_dispatch_locks.setdefault((subagent_name, thread_id), asyncio.Lock())
        async with lock:
            # A queued invocation must not start while backend cancellation
            # yields, for example when rolling back an unaccepted dispatch.
            for job in self._registry.list_all():
                if (
                    job.subagent == subagent_name
                    and job.thread_id == thread_id
                    and job.status is SubagentJobStatus.PENDING
                    and not job.submission_started
                ):
                    self._task_manager.cancel(job.run_id)
            # Stop backend work before recording its active jobs as cancelled.
            await backend.stop(thread_id)
            cancelled_jobs: list[SubagentJob] = []
            for job in self._registry.list_all():
                if job.subagent != subagent_name:
                    continue
                if job.thread_id == thread_id and job.status not in TERMINAL_SUBAGENT_JOB_STATUSES:
                    now = datetime.now(UTC)
                    job.status = SubagentJobStatus.CANCELLED
                    job.response = f"cancelled by stop_subagent for {thread_id}"
                    job.updated_at = now
                    job.finished_at = now
                    self._registry.save(job)
                    cancelled_jobs.append(job)
                    self._active_runs_by_thread.pop((job.subagent, thread_id), None)
                    self._close_run_activity(job.run_id)
                    # The backend has stopped, so its local watcher is no longer needed.
                    self._task_manager.cancel(job.run_id)
            # Finish the old turn's local cleanup before another dispatch can
            # acquire this thread lock and reuse the same agent session.
            for job in self._registry.list_all():
                if (
                    job.subagent == subagent_name and job.thread_id == thread_id
                    and self._task_manager.owns(job.run_id)
                ):
                    await asyncio.gather(self._task_manager[job.run_id], return_exceptions=True)
        # Notify subscribers after every affected registry record is terminal.
        for job in cancelled_jobs:
            self._publish_job_terminal(job)
        if self._event_bus is not None:
            JobStop(
                {
                    "subagent": subagent_name,
                    "status": SubagentJobStatus.CANCELLED.value,
                    "thread_id": thread_id,
                    "run_ids": [job.run_id for job in cancelled_jobs],
                }
            ).publish(self._event_bus)
        _LOGGER.info(
            "Stopped subagent thread %s for %s; cancelled %d jobs.",
            thread_id,
            subagent_name,
            len(cancelled_jobs),
        )

    ## JOB STATE UPDATE CALLBACK FOR THE JOB RUNNER

    def _update_lifecycle(self, run_id: str, update: SubagentLifecycleUpdate) -> SubagentJob:
        """Persist one lifecycle update and publish its resulting event."""
        root = self._workspace_root
        job = self.get_job(run_id)
        if job.thread_id is not None and job.status not in TERMINAL_SUBAGENT_JOB_STATUSES:
            self._active_runs_by_thread[(job.subagent, job.thread_id)] = run_id
        if job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
            # An ended job cannot still be waiting for a permission choice.
            self._pending_permissions_by_run.pop(run_id, None)
            # Preserve a result that races behind a terminal backend observation.
            if isinstance(update, JobFinished):
                now = datetime.now(UTC)
                job.response = job.response or update.response
                response_path = job.response_path or update.response_path
                job.response_path = (
                    None
                    if response_path is None
                    else resolve_project_path(root, response_path).relative_to(root).as_posix()
                )
                job.updated_at = now
                job.finished_at = job.finished_at or now
                self._registry.save(job)

            # A terminal record found through reconciliation may not have emitted
            # its event in this service process, so publish it through the guard.
            if isinstance(update, JobFinished) or (
                isinstance(update, BackendObserved) and update.status in TERMINAL_SUBAGENT_JOB_STATUSES
            ):
                self._publish_job_terminal(job)
            return job

        if isinstance(update, SubmissionStarted):
            now = datetime.now(UTC)
            job.submission_started = True
            job.started_at = job.started_at or now
            job.updated_at = now
            self._registry.save(job)
            _LOGGER.info("Started backend submission for subagent job %s.", run_id)
            return job

        if isinstance(update, JobFinished):
            now = datetime.now(UTC)
            job.status = _job_status_from_turn_state(update.result.state)
            job.response = update.response
            job.response_path = (
                None
                if update.response_path is None
                else resolve_project_path(root, update.response_path).relative_to(root).as_posix()
            )
            job.updated_at = now
            job.finished_at = now
            self._registry.save(job)
            if job.thread_id is not None:
                self._active_runs_by_thread.pop((job.subagent, job.thread_id), None)
            self._close_run_activity(run_id)
            self._publish_job_terminal(job)
            _LOGGER.info("Subagent job %s finished with status %s.", run_id, job.status.value)
            return job

        if isinstance(update, PermissionStateChanged):
            previous_status = job.status
            if update.waiting and job.status in {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING}:
                job.status = SubagentJobStatus.WAITING
            elif not update.waiting and job.status is SubagentJobStatus.WAITING:
                job.status = SubagentJobStatus.RUNNING
            now = datetime.now(UTC)
            job.started_at = job.started_at or now
            job.updated_at = now
            self._registry.save(job)
            if previous_status is SubagentJobStatus.PENDING and self._event_bus is not None:
                JobStart(job_event_payload(job)).publish(self._event_bus)
            if job.status is not previous_status:
                _LOGGER.info(
                    "Subagent job %s transitioned from %s to %s.",
                    run_id,
                    previous_status.value,
                    job.status.value,
                )
            return job

        if update.thread_id is not None:
            job.thread_id = update.thread_id
        if update.remote_job_id is not None:
            job.remote_job_id = update.remote_job_id

        previous_status = job.status
        publish_start = False
        publish_end = False
        now = datetime.now(UTC)
        if update.status in {SubagentJobStatus.RUNNING, SubagentJobStatus.DONE}:
            if job.status is SubagentJobStatus.PENDING:
                job.status = SubagentJobStatus.RUNNING
                job.started_at = now
                publish_start = True
        elif update.status is not None:
            job.status = update.status
            job.response = update.response
            if update.status in TERMINAL_SUBAGENT_JOB_STATUSES:
                job.finished_at = now
            publish_end = update.status in TERMINAL_SUBAGENT_JOB_STATUSES

        job.updated_at = now
        self._registry.save(job)
        if job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
            if job.thread_id is not None:
                self._active_runs_by_thread.pop((job.subagent, job.thread_id), None)
            self._close_run_activity(run_id)
        if job.status is not previous_status:
            _LOGGER.info(
                "Subagent job %s transitioned from %s to %s.",
                run_id,
                previous_status.value,
                job.status.value,
            )
        if self._event_bus is not None:
            if publish_start:
                JobStart(job_event_payload(job)).publish(self._event_bus)
            if publish_end:
                self._publish_job_terminal(job)
        return job

    def _publish_job_terminal(self, job: SubagentJob) -> None:
        """Publish one terminal event per job for this service process."""
        if self._event_bus is None or job.run_id in self._published_job_terminal_run_ids:
            return
        self._published_job_terminal_run_ids.add(job.run_id)
        event_type = JobCancelled if job.status is SubagentJobStatus.CANCELLED else JobEnd
        event_type(job_event_payload(job)).publish(self._event_bus)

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
        """Drop an ended job's unresolved permission requests and save its remaining activity."""
        self._pending_permissions_by_run.pop(run_id, None)
        self._flush_activity(run_id)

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
        """Return a run's next activity sequence, continuing after any saved entries.

        Recovery can run a job again under the same run ID in a new process;
        restarting at 1 would replace its saved entries in the log.
        """
        sequence = self._activity_sequences.get(run_id)
        if sequence is None:
            try:
                sequence = max((item.sequence for item in self._activity_log.read(run_id)), default=0)
            except Exception:
                _LOGGER.warning("Unable to read saved activity sequences for subagent job %s.", run_id, exc_info=True)
                sequence = 0
        self._activity_sequences[run_id] = sequence + 1
        return sequence + 1

    def _create_job(
        self,
        subagent_name: str,
        task: str,
        *,
        messages: list[ConversationMessage] | None = None,
        thread_id: str | None = None,
        launch_metadata: dict[str, object] | None = None,
        parent_run_id: str | None = None,
    ) -> SubagentJob:
        """Create and persist a pending subagent job."""
        now = datetime.now(UTC)
        job = SubagentJob(
            subagent=subagent_name,
            thread_id=thread_id,
            prompt=task,
            messages=messages or [],
            launch_metadata=launch_metadata or {},
            parent_run_id=parent_run_id,
            submission_started=False,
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
