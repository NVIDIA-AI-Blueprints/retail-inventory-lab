"""Subagent service for dispatching work and recording job state."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable
from contextlib import suppress
from pathlib import Path

from ..config import SUBAGENT_STORE, SubagentsConfig
from ..utilities.eventbus import AssistantService, EventBus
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
from .models import SubagentJob, SubagentJobStatus
from .registry import SubagentRegistry

_JOB_STATUS_POLL_INTERVAL_SECONDS = 1.0
_NONTERMINAL_JOB_STATUSES = {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING}
_TERMINAL_JOB_STATUSES = {SubagentJobStatus.CANCELLED, SubagentJobStatus.DONE, SubagentJobStatus.FAIL}
_REPORT_DIR_NAME = "research"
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
        self._tasks: set[asyncio.Task[None]] = set()
        self._thread_dispatch_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._capacity = asyncio.Semaphore(max_concurrent)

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
        stats = {
            "reconciled": 0,
            "scheduled": 0,
            "unrecoverable": 0,
            "failed": 0,
            "interrupted": 0,
            "cancelled": 0,
        }
        for job in self._registry.list_all():
            if job.status not in {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING}:
                continue
            backend = self._backends.get(job.subagent)
            if backend is not None and backend.type == "acp" and job.status is SubagentJobStatus.RUNNING:
                assistant_thread_id = job.launch_metadata.get(ASSISTANT_THREAD_ID_METADATA_KEY)
                if isinstance(assistant_thread_id, str) and assistant_thread_id:
                    self._registry.mark_interrupted(
                        job.run_id,
                        reason="ACP developer process stopped before the job completed.",
                    )
                    stats["interrupted"] += 1
                else:
                    self._registry.mark_cancelled(
                        job.run_id,
                        reason="ACP developer process stopped and the job has no originating assistant thread.",
                    )
                    stats["cancelled"] += 1
                continue
            if backend is None or job.thread_id is None or job.remote_job_id is None:
                stats["unrecoverable"] += 1
                continue
            try:
                status = await backend.remote_job_status(job.remote_job_id)
            except Exception as exc:
                failed_job = self._registry.mark_failed(job.run_id, error=f"remote job reconciliation failed: {exc}")
                if self._event_bus is not None:
                    JobEnd(_job_payload(failed_job)).publish(self._event_bus)
                stats["failed"] += 1
                continue
            if status in {SubagentJobStatus.DONE, SubagentJobStatus.FAIL}:
                await self._watch_job(
                    job.run_id,
                    backend,
                    backend.remote_job_result(job.thread_id, job.remote_job_id),
                    acquire_capacity=True,
                )
                stats["reconciled"] += 1
                continue
            if status is SubagentJobStatus.RUNNING and job.status is SubagentJobStatus.PENDING:
                running_job = self._registry.mark_running(job.run_id, thread_id=job.thread_id)
                if self._event_bus is not None:
                    JobStart(_job_payload(running_job)).publish(self._event_bus)
            task = asyncio.create_task(
                self._watch_job(
                    job.run_id,
                    backend,
                    backend.remote_job_result(job.thread_id, job.remote_job_id),
                    acquire_capacity=True,
                )
            )
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            stats["scheduled"] += 1
        return stats

    def interrupted_jobs(self, assistant_thread_id: str) -> list[SubagentJob]:
        """Return interrupted jobs launched by one assistant thread."""
        return [
            job
            for job in self._registry.list_all()
            if job.status is SubagentJobStatus.INTERRUPTED
            and job.resolution_run_id is None
            and job.launch_metadata.get(ASSISTANT_THREAD_ID_METADATA_KEY) == assistant_thread_id
        ]

    async def stop_all(self) -> None:
        """Cancel running job tasks and close all configured subagent backends."""
        for task in list(self._tasks):
            task.cancel()
        for task in list(self._tasks):
            with suppress(asyncio.CancelledError):
                await task
        for backend in self._backends.values():
            await backend.close()

    async def close(self) -> None:
        """Close the service and publish a subagents stop event."""
        await super().close()
        if self._event_bus is not None:
            Stop().publish(self._event_bus)

    ## SUBAGENT INTERACTIONS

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

    def get_job(self, run_id: str) -> SubagentJob:
        """Return a persisted subagent job by run ID."""
        return self._registry[run_id]

    def list_jobs(self) -> list[SubagentJob]:
        """Return all persisted subagent jobs."""
        return self._registry.list_all()

    def is_resumable(self, subagent_name: str) -> bool:
        """Return whether a configured subagent supports thread resumption."""
        return self._get_backend(subagent_name).resumable

    def status(self, subagent_name: str) -> SubagentStatus:
        """Return current status for a configured subagent."""
        return self._get_backend(subagent_name).status()

    async def new_thread(self, subagent_name: str) -> str:
        """Create a new thread for a configured subagent."""
        return await self._get_backend(subagent_name).new()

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
                    if job.thread_id == thread_id and job.status in _NONTERMINAL_JOB_STATUSES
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

        lifecycle_task = asyncio.create_task(self._run_job(job.run_id, backend, active_thread_id, task))
        self._tasks.add(lifecycle_task)
        lifecycle_task.add_done_callback(self._tasks.discard)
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

    async def stop(
        self,
        subagent_name: str,
        thread_id: str,
        *,
        launch_metadata: dict[str, object] | None = None,
    ) -> None:
        """Interrupt a running subagent thread."""
        backend = self._get_backend(subagent_name)
        active_remote_job_id = None
        with suppress(Exception):
            active_remote_job_id = backend.active_remote_job_id(thread_id)
        await backend.stop(thread_id)
        remote_cancel_errors = await self._cancel_persisted_remote_jobs(
            backend,
            subagent_name,
            thread_id,
            skip_remote_job_id=active_remote_job_id,
        )
        cancelled_jobs = self._mark_thread_jobs_cancelled(subagent_name, thread_id)
        if self._event_bus is not None:
            JobStop(
                {
                    "subagent": subagent_name,
                    "status": SubagentJobStatus.CANCELLED.value,
                    "thread_id": thread_id,
                    "launch_metadata": launch_metadata or {},
                    "run_ids": [job.run_id for job in cancelled_jobs],
                    "remote_cancel_errors": remote_cancel_errors,
                }
            ).publish(self._event_bus)

    async def steer(self, subagent_name: str, thread_id: str, message: str) -> None:
        """Steer a running subagent thread when supported."""
        await self._get_backend(subagent_name).steer(thread_id, message)

    ## HELPERS FOR MANAGING SUBAGENT JOBS AND BACKENDS

    async def _run_job(self, run_id: str, backend: SubagentBackend, thread_id: str, prompt: str) -> None:
        """Run a subagent prompt and keep the persisted job status updated."""
        async with self._capacity:
            self._set_backend_workspace_root(backend, self._registry[run_id].launch_metadata)
            prompt_task = asyncio.create_task(backend.prompt(thread_id, prompt))
            while not prompt_task.done():
                await self._refresh_job_status(run_id, backend, thread_id)
                if prompt_task.done():
                    break
                await asyncio.wait({prompt_task}, timeout=_JOB_STATUS_POLL_INTERVAL_SECONDS)
            await self._watch_job(run_id, backend, prompt_task, acquire_capacity=False)

    async def _watch_job(
        self,
        run_id: str,
        backend: SubagentBackend,
        result: Awaitable[SubagentTurnResult],
        *,
        acquire_capacity: bool,
    ) -> None:
        """Persist the final result for a local or recovered subagent job."""
        # Acquire capacity reservation if requested
        if acquire_capacity:
            async with self._capacity:
                await self._watch_job(run_id, backend, result, acquire_capacity=False)
            return

        # Watch the job and publish events.
        if self._registry[run_id].status in _TERMINAL_JOB_STATUSES:
            return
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
        report_path = self._write_report_artifact(run_id, backend, turn_result)
        job = self._registry.mark_finished(
            run_id,
            state=turn_result.state,
            result=turn_result.output,
            report_path=report_path,
        )
        if self._event_bus is not None:
            JobEnd(_job_payload(job)).publish(self._event_bus)

    def _write_report_artifact(
        self,
        run_id: str,
        backend: SubagentBackend,
        turn_result: SubagentTurnResult,
    ) -> str | None:
        """Write completed AIQ report output to the workspace research folder."""
        if backend.type != "aiq" or turn_result.state != "completed" or not turn_result.output.strip():
            return None
        job = self._registry[run_id]
        workspace_root = _workspace_root(job.launch_metadata)
        report_path = _report_path(workspace_root, job)
        try:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(turn_result.output, encoding="utf-8")
        except OSError:
            return None
        return report_path.relative_to(workspace_root).as_posix()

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
            if self._event_bus is not None:
                JobStart(_job_payload(job)).publish(self._event_bus)
        elif status is SubagentJobStatus.FAIL and current_status in {
            SubagentJobStatus.PENDING,
            SubagentJobStatus.RUNNING,
        }:
            self._registry.mark_failed(run_id, error="remote job failed")
        elif status is SubagentJobStatus.DONE and current_status is SubagentJobStatus.PENDING:
            job = self._registry.mark_running(run_id, thread_id=thread_id)
            if self._event_bus is not None:
                JobStart(_job_payload(job)).publish(self._event_bus)

    def _mark_thread_jobs_cancelled(self, subagent_name: str, thread_id: str) -> list[SubagentJob]:
        """Mark nonterminal jobs for a stopped subagent thread as cancelled."""
        cancelled_jobs = []
        for job in self._registry.list_for_subagent(subagent_name):
            if job.thread_id == thread_id and job.status in _NONTERMINAL_JOB_STATUSES:
                cancelled_jobs.append(
                    self._registry.mark_cancelled(job.run_id, reason=f"cancelled by stop_subagent for {thread_id}")
                )
        return cancelled_jobs

    async def _cancel_persisted_remote_jobs(
        self,
        backend: SubagentBackend,
        subagent_name: str,
        thread_id: str,
        *,
        skip_remote_job_id: str | None,
    ) -> list[str]:
        """Cancel durable remote jobs for a stopped thread."""
        errors = []
        for job in self._registry.list_for_subagent(subagent_name):
            if job.thread_id != thread_id or job.status not in _NONTERMINAL_JOB_STATUSES or job.remote_job_id is None:
                continue
            if job.remote_job_id == skip_remote_job_id:
                continue
            try:
                await backend.cancel_remote_job(job.remote_job_id)
            except Exception as exc:
                errors.append(f"{job.run_id}: {exc}")
        return errors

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


def _report_path(workspace_root: Path, job: SubagentJob) -> Path:
    """Return a deterministic report path for a completed subagent job."""
    return workspace_root / _REPORT_DIR_NAME / f"{_report_slug(job)}-{job.run_id.removeprefix('subagent-run-')[:8]}.md"


def _report_slug(job: SubagentJob) -> str:
    """Return a filesystem-safe slug for a subagent report."""
    words = re.findall(r"[a-z0-9]+", job.prompt.lower())
    slug = "-".join(words)[:_REPORT_SLUG_LENGTH].strip("-")
    return slug or job.subagent
