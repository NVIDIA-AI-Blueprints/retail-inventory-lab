"""Subagent service for dispatching work and recording job state."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from pathlib import Path

from ..config import SUBAGENT_STORE, SubagentsConfig
from ..utilities.eventbus import AssistantService, EventBus
from ..utilities.registry import Registry
from ..utilities.task_manager import RunTaskManager
from ..utilities.time import utc_now
from .backends import (
    SubagentBackend,
    SubagentStatus,
    build_subagent_backends,
)
from .backends.protocol import SubagentTurnState
from .events import (
    ASSISTANT_THREAD_ID_METADATA_KEY,
    JobEnd,
    JobScheduled,
    JobStart,
    JobStop,
)
from .models import TERMINAL_SUBAGENT_JOB_STATUSES, SubagentJob, SubagentJobStatus
from .reconciler import SubagentServiceReconciler
from .runner import (
    BackendObserved,
    JobFinished,
    SubagentJobRunner,
    SubagentLifecycleUpdate,
    SubmissionStarted,
    job_event_payload,
    set_backend_workspace_root,
)

_LOGGER = logging.getLogger(__name__)


class SubagentThreadBusyError(RuntimeError):
    """Raised when a new turn targets a subagent thread with active work."""

    def __init__(self, subagent_name: str, thread_id: str, active_run_ids: tuple[str, ...]) -> None:
        self.subagent_name = subagent_name
        self.thread_id = thread_id
        self.active_run_ids = active_run_ids
        runs = ", ".join(active_run_ids)
        super().__init__(
            f"Subagent thread {thread_id} is busy with active run(s): {runs}. "
            "Cancel the current work with stop_subagent before retrying."
        )


class SubagentDisabledError(RuntimeError):
    """Raised when work targets an intentionally disabled subagent role."""

    def __init__(self, subagent_name: str, message: str) -> None:
        self.subagent_name = subagent_name
        self.message = message
        super().__init__(message)


class SubagentService(AssistantService):
    """Manage configured subagents and their persisted job records."""

    service_name = "subagents"

    ## PROTOCOL BOILERPLATE

    def __init__(
        self,
        *,
        backends: dict[str, SubagentBackend],
        registry: Registry[SubagentJob],
        max_concurrent: int = 4,
        disabled_subagents: dict[str, str] | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        super().__init__(event_bus=event_bus)
        self._backends = dict(backends)
        self._disabled_subagents = dict(disabled_subagents or {})
        self._registry = registry
        self._task_manager = RunTaskManager()
        self._thread_dispatch_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._runner = SubagentJobRunner(
            get_job=self.get_job,
            update_lifecycle=self._update_lifecycle,
            max_concurrent=max_concurrent,
        )
        self._reconciler = SubagentServiceReconciler(
            backends=self._backends,
            list_jobs=self.list_jobs,
            get_job=self.get_job,
            update_lifecycle=self._update_lifecycle,
            task_manager=self._task_manager,
            runner=self._runner,
        )

    @classmethod
    def from_config(
        cls,
        config: SubagentsConfig,
        *,
        registry_path: Path | str | None = None,
        max_concurrent: int | None = None,
        event_bus: EventBus | None = None,
    ) -> SubagentService:
        """Build a service from subagent config and a registry path."""
        return cls(
            backends=build_subagent_backends(config.backend_configs(), config.backend_descriptions()),
            disabled_subagents=config.disabled_subagents(),
            registry=Registry(
                SUBAGENT_STORE if registry_path is None else registry_path,
                record_type=SubagentJob,
                key=lambda job: job.run_id,
            ),
            max_concurrent=config.max_concurrent if max_concurrent is None else max_concurrent,
            event_bus=event_bus,
        )

    async def reconcile(self) -> None:
        """Reconcile persisted nonterminal jobs after a service restart."""
        if self._started:
            return
        stats = await self._reconciler.reconcile()
        _LOGGER.info("Reconciled subagent jobs: %s.", stats)

    async def stop_all(self) -> None:
        """Cancel running job tasks and close all configured subagent backends."""
        _LOGGER.info("Stopping subagent tasks and %d backends.", len(self._backends))
        await self._task_manager.cancel_all()
        for backend in self._backends.values():
            await backend.close()

    ## SUBAGENT/BACKEND INTERACTIONS

    def _get_backend(self, subagent_name: str) -> SubagentBackend:
        """Return a configured backend or raise a clear error."""
        disabled_message = self.disabled_message(subagent_name)
        if disabled_message is not None:
            raise SubagentDisabledError(subagent_name, disabled_message)
        try:
            return self._backends[subagent_name]
        except KeyError as exc:
            raise KeyError(f"unknown subagent: {subagent_name}") from exc

    def list_subagents(self) -> list[dict[str, object]]:
        """Return configured subagent runtime specs."""
        configured = [
            {
                "name": name,
                "type": self._backends[name].type,
                "resumable": self._backends[name].resumable,
                "description": self._backends[name].description,
            }
            for name in sorted(self._backends)
        ]
        disabled = [
            {
                "name": name,
                "type": "disabled",
                "resumable": False,
                "description": message,
            }
            for name, message in sorted(self._disabled_subagents.items())
        ]
        return sorted(configured + disabled, key=lambda item: str(item["name"]))

    def disabled_message(self, subagent_name: str) -> str | None:
        """Return guidance when a subagent role is intentionally disabled."""
        return self._disabled_subagents.get(subagent_name)

    def subagent_status(self, subagent_name: str) -> SubagentStatus:
        """Return current status for a configured subagent."""
        disabled_message = self.disabled_message(subagent_name)
        if disabled_message is not None:
            return SubagentStatus(
                name=subagent_name,
                type="disabled",
                state="unavailable",
                detail=disabled_message,
            )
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

    def list_interrupted(self, assistant_thread_id: str) -> list[SubagentJob]:
        """Return interrupted jobs launched by one assistant thread."""
        return [
            job
            for job in self._registry.list_all()
            if job.status is SubagentJobStatus.INTERRUPTED
            and job.resolution_run_id is None
            and job.launch_metadata.get(ASSISTANT_THREAD_ID_METADATA_KEY) == assistant_thread_id
        ]

    def get_job(self, run_id: str) -> SubagentJob:
        """Return a persisted subagent job by run ID."""
        job = self._registry.get(run_id)
        if job is None:
            raise KeyError(run_id)
        return job

    async def dispatch(
        self,
        subagent_name: str,
        task: str,
        *,
        thread_id: str | None = None,
        launch_metadata: dict[str, object] | None = None,
        parent_run_id: str | None = None,
    ) -> SubagentJob:
        """Dispatch a task to a subagent and return the persisted job handle."""
        backend = self._get_backend(subagent_name)
        set_backend_workspace_root(backend, launch_metadata)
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
                job = self._create_job(
                    subagent_name,
                    task,
                    thread_id=active_thread_id,
                    launch_metadata=launch_metadata,
                    parent_run_id=parent_run_id,
                )
        else:
            active_thread_id = await backend.new()
            job = self._create_job(
                subagent_name,
                task,
                thread_id=active_thread_id,
                launch_metadata=launch_metadata,
                parent_run_id=parent_run_id,
            )
        if self._event_bus is not None:
            JobScheduled(job_event_payload(job)).publish(self._event_bus)

        self._task_manager.schedule(job.run_id, self._runner.run_job(job.run_id, backend, active_thread_id, task))
        _LOGGER.info(
            "Scheduled subagent job %s for %s on thread %s.",
            job.run_id,
            subagent_name,
            active_thread_id,
        )
        return self.get_job(job.run_id)

    async def continue_interrupted_job(self, run_id: str, prompt: str) -> SubagentJob:
        """Continue an interrupted job as a new run on its existing subagent thread."""
        interrupted_job = self.get_job(run_id)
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
            thread_id=interrupted_job.thread_id,
            launch_metadata=interrupted_job.launch_metadata,
            parent_run_id=interrupted_job.run_id,
        )
        interrupted_job.resolution_run_id = continued_job.run_id
        interrupted_job.updated_at = utc_now()
        self._registry.save(interrupted_job)
        return continued_job

    async def stop_thread(
        self,
        subagent_name: str,
        thread_id: str,
        *,
        launch_metadata: dict[str, object] | None = None,
    ) -> None:
        """Interrupt a running subagent thread."""
        backend = self._get_backend(subagent_name)
        # Serialize stopping with dispatches targeting the same thread.
        lock = self._thread_dispatch_locks.setdefault((subagent_name, thread_id), asyncio.Lock())
        async with lock:
            # Stop backend work before recording its active jobs as cancelled.
            await backend.stop(thread_id)
            cancelled_jobs = []
            for job in self._registry.list_all():
                if job.subagent != subagent_name:
                    continue
                if job.thread_id == thread_id and job.status not in TERMINAL_SUBAGENT_JOB_STATUSES:
                    now = utc_now()
                    job.status = SubagentJobStatus.CANCELLED
                    job.response = f"cancelled by stop_subagent for {thread_id}"
                    job.updated_at = now
                    job.finished_at = now
                    self._registry.save(job)
                    cancelled_jobs.append(job)
                    # The backend has stopped, so its local watcher is no longer needed.
                    self._task_manager.cancel(job.run_id)
        # Notify subscribers after every affected registry record is terminal.
        if self._event_bus is not None:
            JobStop(
                {
                    "subagent": subagent_name,
                    "status": SubagentJobStatus.CANCELLED.value,
                    "thread_id": thread_id,
                    "launch_metadata": launch_metadata or {},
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
        job = self.get_job(run_id)
        if job.status in TERMINAL_SUBAGENT_JOB_STATUSES:
            if (
                job.status in {SubagentJobStatus.DONE, SubagentJobStatus.FAIL}
                and (
                    isinstance(update, JobFinished)
                    or (isinstance(update, BackendObserved) and update.status is SubagentJobStatus.FAIL)
                )
                and self._event_bus is not None
            ):
                JobEnd(job_event_payload(job)).publish(self._event_bus)
            return job

        if isinstance(update, SubmissionStarted):
            now = utc_now()
            job.submission_started = True
            job.started_at = job.started_at or now
            job.updated_at = now
            self._registry.save(job)
            _LOGGER.info("Started backend submission for subagent job %s.", run_id)
            return job

        if isinstance(update, JobFinished):
            now = utc_now()
            job.status = _job_status_from_turn_state(update.result.state)
            job.response = update.response
            job.response_path = update.response_path
            job.updated_at = now
            job.finished_at = now
            self._registry.save(job)
            if self._event_bus is not None:
                JobEnd(job_event_payload(job)).publish(self._event_bus)
            _LOGGER.info("Subagent job %s finished with status %s.", run_id, job.status.value)
            return job

        if update.thread_id is not None:
            job.thread_id = update.thread_id
        if update.remote_job_id is not None:
            job.remote_job_id = update.remote_job_id

        previous_status = job.status
        publish_start = False
        publish_end = False
        now = utc_now()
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
            publish_end = update.status is SubagentJobStatus.FAIL

        job.updated_at = now
        self._registry.save(job)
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
                JobEnd(job_event_payload(job)).publish(self._event_bus)
        return job

    def _create_job(
        self,
        subagent_name: str,
        task: str,
        *,
        thread_id: str | None = None,
        launch_metadata: dict[str, object] | None = None,
        parent_run_id: str | None = None,
    ) -> SubagentJob:
        """Create and persist a pending subagent job."""
        now = utc_now()
        job = SubagentJob(
            subagent=subagent_name,
            thread_id=thread_id,
            prompt=task,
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
