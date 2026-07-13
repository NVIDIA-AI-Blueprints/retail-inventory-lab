"""Subagent service for dispatching work and recording job state."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Coroutine
from pathlib import Path

from ..config import SUBAGENT_STORE, SubagentsConfig
from ..utilities.eventbus import AssistantService, EventBus
from ..utilities.task_manager import RunTaskManager
from .backends import (
    SubagentBackend,
    SubagentStatus,
    SubagentTurnResult,
    build_subagent_backends,
)
from .events import (
    ASSISTANT_THREAD_ID_METADATA_KEY,
    ASSISTANT_WORKSPACE_ROOT_METADATA_KEY,
    JobEnd,
    JobQueue,
    JobStart,
    JobStop,
    Stop,
)
from .models import TERMINAL_SUBAGENT_JOB_STATUSES, SubagentJob, SubagentJobStatus
from .reconciler import SubagentServiceReconciler
from .registry import SubagentRegistry

_JOB_STATUS_POLL_INTERVAL_SECONDS = 1.0
_REPORT_SLUG_LENGTH = 64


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


class SubagentService(AssistantService):
    """Manage configured subagents and their persisted job records."""

    service_name = "subagents"

    ## PROTOCOL BOILERPLATE

    def __init__(
        self,
        *,
        backends: dict[str, SubagentBackend],
        registry: SubagentRegistry,
        max_concurrent: int = 4,
        event_bus: EventBus | None = None,
    ) -> None:
        super().__init__(event_bus=event_bus)
        self._backends = dict(backends)
        self._registry = registry
        self._task_manager = RunTaskManager()
        self._thread_dispatch_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._capacity = asyncio.Semaphore(max_concurrent)
        self._reconciler = SubagentServiceReconciler(
            backends=self._backends,
            registry=self._registry,
            task_manager=self._task_manager,
            service=self,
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
            registry=SubagentRegistry(SUBAGENT_STORE if registry_path is None else registry_path),
            max_concurrent=config.max_concurrent if max_concurrent is None else max_concurrent,
            event_bus=event_bus,
        )

    async def reconcile(self) -> dict[str, int]:
        """Reconcile persisted nonterminal jobs after a service restart."""
        if self._started:
            return {}
        return await self._reconciler.reconcile()

    async def stop_all(self) -> None:
        """Cancel running job tasks and close all configured subagent backends."""
        await self._task_manager.cancel_all()
        for backend in self._backends.values():
            await backend.close()

    async def close(self) -> None:
        """Close the service and publish a subagents stop event."""
        await super().close()
        if self._event_bus is not None:
            Stop().publish(self._event_bus)

    ## SUBAGENT/BACKEND INTERACTIONS

    def list_subagents(self) -> list[dict[str, object]]:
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

    def is_resumable(self, subagent_name: str) -> bool:
        """Return whether a configured subagent supports thread resumption."""
        return self._get_backend(subagent_name).resumable

    def status(self, subagent_name: str) -> SubagentStatus:
        """Return current status for a configured subagent."""
        return self._get_backend(subagent_name).status()

    ## JOB INTERACTIONS

    def list_jobs(self) -> list[SubagentJob]:
        """Return all persisted subagent jobs."""
        return self._registry.list_all()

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
        return self._registry[run_id]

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
        self._set_backend_workspace_root(backend, launch_metadata)
        if thread_id is not None and backend.resumable:
            lock = self._thread_dispatch_locks.setdefault((subagent_name, thread_id), asyncio.Lock())
            async with lock:
                active_run_ids = tuple(
                    job.run_id
                    for job in self._registry.list_for_subagent(subagent_name)
                    if job.thread_id == thread_id and job.status not in TERMINAL_SUBAGENT_JOB_STATUSES
                )
                if active_run_ids:
                    raise SubagentThreadBusyError(subagent_name, thread_id, active_run_ids)
                active_thread_id = await backend.resume(thread_id)
                job = self._registry.create(
                    subagent_name=subagent_name,
                    backend_type=backend.type,
                    task=task,
                    thread_id=active_thread_id,
                    launch_metadata=launch_metadata,
                    parent_run_id=parent_run_id,
                )
        else:
            active_thread_id = await backend.new()
            job = self._registry.create(
                subagent_name=subagent_name,
                backend_type=backend.type,
                task=task,
                thread_id=active_thread_id,
                launch_metadata=launch_metadata,
                parent_run_id=parent_run_id,
            )
        if self._event_bus is not None:
            JobQueue(_job_payload(job)).publish(self._event_bus)

        self._task_manager.schedule(job.run_id, self.run_job(job.run_id, backend, active_thread_id, task))
        return self._registry[job.run_id]

    async def continue_interrupted_job(self, run_id: str, prompt: str) -> SubagentJob:
        """Continue an interrupted job as a new run on its existing subagent thread."""
        interrupted_job = self._registry[run_id]
        if interrupted_job.status is not SubagentJobStatus.INTERRUPTED:
            raise ValueError(f"Subagent job is not interrupted: {run_id}")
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
        self._registry.mark_continued(interrupted_job.run_id, resolution_run_id=continued_job.run_id)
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
        lock = self._thread_dispatch_locks.setdefault((subagent_name, thread_id), asyncio.Lock())
        async with lock:
            await backend.stop(thread_id)
            cancelled_jobs = self._mark_thread_jobs_cancelled(subagent_name, thread_id)
            for job in cancelled_jobs:
                self._task_manager.cancel(job.run_id)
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

    ## JOB LIFECYCLE

    async def run_job(self, run_id: str, backend: SubagentBackend, thread_id: str, prompt: str) -> None:
        """Run a subagent prompt and keep the persisted job status updated."""
        # Capacity covers the backend submission and the entire active turn.
        async with self._capacity:
            self._set_backend_workspace_root(backend, self._registry[run_id].launch_metadata)
            # Persist the unsafe-to-redispatch boundary before calling the backend.
            self._registry.mark_submission_started(run_id)
            prompt_task = asyncio.create_task(backend.prompt(thread_id, prompt))
            # Capture backend status and durable IDs while the prompt is running.
            while not prompt_task.done():
                await self._refresh_job_status(run_id, backend, thread_id)
                if prompt_task.done():
                    break
                await asyncio.wait({prompt_task}, timeout=_JOB_STATUS_POLL_INTERVAL_SECONDS)
            await self.watch_job(run_id, backend, prompt_task, acquire_capacity=False)

    async def watch_job(
        self,
        run_id: str,
        backend: SubagentBackend,
        result: Awaitable[SubagentTurnResult],
        *,
        acquire_capacity: bool,
    ) -> None:
        """Persist the final result for a local or recovered subagent job."""
        # Recovered monitors enter here without an existing capacity reservation.
        if acquire_capacity:
            async with self._capacity:
                await self.watch_job(run_id, backend, result, acquire_capacity=False)
            return

        # Cancellation or another reconciler may have already ended this job.
        if self._registry[run_id].status in TERMINAL_SUBAGENT_JOB_STATUSES:
            if isinstance(result, Coroutine):
                result.close()
            return
        # Convert backend exceptions into the same persisted failure as normal execution.
        try:
            turn_result = await result
        except Exception as exc:
            if self._publish_existing_job_end(run_id):
                return
            job = self._registry.mark_failed(run_id, error=str(exc))
            if self._event_bus is not None:
                JobEnd(_job_payload(job)).publish(self._event_bus)
            return
        if self._publish_existing_job_end(run_id):
            return
        await self.finish_job(run_id, backend, turn_result)

    async def finish_job(
        self,
        run_id: str,
        backend: SubagentBackend,
        turn_result: SubagentTurnResult,
    ) -> None:
        """Persist and publish one backend result."""
        # Finishing is idempotent because normal execution and recovery can converge here.
        if self._registry[run_id].status in TERMINAL_SUBAGENT_JOB_STATUSES:
            return
        report_path = None
        cache_path = backend.response_cache
        # Cache configured responses, but do not fail a completed job if the write fails.
        if cache_path is not None and turn_result.state == "completed" and turn_result.output.strip():
            job = self._registry[run_id]
            workspace_root = _workspace_root(job.launch_metadata)
            report_file = _report_path(workspace_root, cache_path, job)
            try:
                report_file.parent.mkdir(parents=True, exist_ok=True)
                report_file.write_text(turn_result.output, encoding="utf-8")
                report_path = (
                    report_file.relative_to(workspace_root).as_posix()
                    if report_file.is_relative_to(workspace_root)
                    else report_file.as_posix()
                )
            except OSError:
                pass
        # Persist the terminal record before notifying event subscribers.
        job = self._registry.mark_finished(
            run_id,
            state=turn_result.state,
            result=turn_result.output,
            report_path=report_path,
        )
        self.publish_job_end(job)

    ## EVENT PUSHERS

    def publish_job_start(self, job: SubagentJob) -> None:
        """Publish the standard running event for a persisted job."""
        if self._event_bus is not None:
            JobStart(_job_payload(job)).publish(self._event_bus)

    def publish_job_end(self, job: SubagentJob) -> None:
        """Publish the standard terminal event for a persisted job."""
        if self._event_bus is not None:
            JobEnd(_job_payload(job)).publish(self._event_bus)

    ##########

    ## HELPERS FOR UPDATING THE REGISTRY

    def _publish_existing_job_end(self, run_id: str) -> bool:
        """Publish a terminal job event if another process already persisted the result."""
        job = self._registry[run_id]
        if job.status not in {SubagentJobStatus.DONE, SubagentJobStatus.FAIL}:
            return False
        if self._event_bus is not None:
            JobEnd(_job_payload(job)).publish(self._event_bus)
        return True

    async def _refresh_job_status(self, run_id: str, backend: SubagentBackend, thread_id: str) -> None:
        """Refresh one job status from the backend."""
        try:
            remote_job_id = backend.active_remote_job_id(thread_id)
            if remote_job_id is not None and self._registry[run_id].remote_job_id != remote_job_id:
                self._registry.set_remote_job_id(run_id, remote_job_id)
            status = await backend.job_status(thread_id)
        except Exception:
            return
        remote_job_id = backend.active_remote_job_id(thread_id)
        if remote_job_id is not None and self._registry[run_id].remote_job_id != remote_job_id:
            self._registry.set_remote_job_id(run_id, remote_job_id)
        current_status = self._registry[run_id].status
        if status is SubagentJobStatus.RUNNING and current_status is SubagentJobStatus.PENDING:
            job = self._registry.mark_running(run_id, thread_id=thread_id)
            self.publish_job_start(job)
        elif status is SubagentJobStatus.FAIL and current_status in {
            SubagentJobStatus.PENDING,
            SubagentJobStatus.RUNNING,
        }:
            self._registry.mark_failed(run_id, error="remote job failed")
        elif status is SubagentJobStatus.DONE and current_status is SubagentJobStatus.PENDING:
            job = self._registry.mark_running(run_id, thread_id=thread_id)
            self.publish_job_start(job)

    def _mark_thread_jobs_cancelled(self, subagent_name: str, thread_id: str) -> list[SubagentJob]:
        """Mark nonterminal jobs for a stopped subagent thread as cancelled."""
        cancelled_jobs = []
        for job in self._registry.list_for_subagent(subagent_name):
            if job.thread_id == thread_id and job.status not in TERMINAL_SUBAGENT_JOB_STATUSES:
                cancelled_jobs.append(
                    self._registry.mark_cancelled(job.run_id, reason=f"cancelled by stop_subagent for {thread_id}")
                )
        return cancelled_jobs

    def _get_backend(self, subagent_name: str) -> SubagentBackend:
        """Return a configured backend or raise a clear error."""
        try:
            return self._backends[subagent_name]
        except KeyError as exc:
            raise KeyError(f"unknown subagent: {subagent_name}") from exc

    def _set_backend_workspace_root(
        self,
        backend: SubagentBackend,
        launch_metadata: dict[str, object] | None,
    ) -> None:
        """Set the backend workspace root from assistant launch metadata."""
        if launch_metadata is None:
            return
        raw_workspace_root = launch_metadata.get(ASSISTANT_WORKSPACE_ROOT_METADATA_KEY)
        if not isinstance(raw_workspace_root, str) or not raw_workspace_root:
            return
        backend.set_workspace_root(Path(raw_workspace_root).expanduser().resolve())


def _job_payload(job: SubagentJob) -> dict[str, object]:
    """Return the standard payload for persisted subagent job events."""
    return {
        "run_id": job.run_id,
        "subagent": job.subagent,
        "status": job.status.value,
        "thread_id": job.thread_id,
        "launch_metadata": job.launch_metadata,
        "parent_run_id": job.parent_run_id,
        "resolution_run_id": job.resolution_run_id,
        "remote_job_id": job.remote_job_id,
        "report_path": job.report_path,
    }


def _workspace_root(launch_metadata: dict[str, object]) -> Path:
    """Return the workspace root for subagent artifacts."""
    raw_workspace_root = launch_metadata.get(ASSISTANT_WORKSPACE_ROOT_METADATA_KEY)
    if isinstance(raw_workspace_root, str) and raw_workspace_root:
        workspace_root = Path(raw_workspace_root).expanduser()
    else:
        workspace_root = Path.cwd()
    return workspace_root.resolve()


def _report_path(workspace_root: Path, cache_path: Path, job: SubagentJob) -> Path:
    """Return a deterministic report path for a completed subagent job."""
    cache_root = cache_path if cache_path.is_absolute() else workspace_root / cache_path
    return cache_root / f"{_report_slug(job)}-{job.run_id.removeprefix('subagent-run-')[:8]}.md"


def _report_slug(job: SubagentJob) -> str:
    """Return a filesystem-safe slug for a subagent report."""
    words = re.findall(r"[a-z0-9]+", job.prompt.lower())
    slug = "-".join(words)[:_REPORT_SLUG_LENGTH].strip("-")
    return slug or job.subagent
