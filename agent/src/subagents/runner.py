"""Execution lifecycle for persisted subagent jobs."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Coroutine
from pathlib import Path

from ..utilities.eventbus import EventBus
from .backends import SubagentBackend, SubagentTurnResult
from .events import ASSISTANT_WORKSPACE_ROOT_METADATA_KEY, JobEnd, JobStart
from .models import TERMINAL_SUBAGENT_JOB_STATUSES, SubagentJob, SubagentJobStatus
from .registry import SubagentRegistry

_JOB_STATUS_POLL_INTERVAL_SECONDS = 1.0
_REPORT_SLUG_LENGTH = 64


class SubagentJobRunner:
    """Run, monitor, and finish persisted subagent jobs."""

    def __init__(
        self,
        *,
        registry: SubagentRegistry,
        max_concurrent: int,
        event_bus: EventBus | None = None,
    ) -> None:
        self.registry = registry
        self._capacity = asyncio.Semaphore(max_concurrent)
        self._event_bus = event_bus

    async def run_job(self, run_id: str, backend: SubagentBackend, thread_id: str, prompt: str) -> None:
        """Run a subagent prompt and keep the persisted job status updated."""
        # Capacity covers the backend submission and the entire active turn.
        async with self._capacity:
            set_backend_workspace_root(backend, self.registry[run_id].launch_metadata)
            # Persist the unsafe-to-redispatch boundary before calling the backend.
            self.registry.mark_submission_started(run_id)
            prompt_task = asyncio.create_task(backend.prompt(thread_id, prompt))
            # Capture backend status and durable IDs while the prompt is running.
            while not prompt_task.done():
                await self._refresh_job_status(run_id, backend, thread_id)
                if prompt_task.done():
                    break
                await asyncio.wait({prompt_task}, timeout=_JOB_STATUS_POLL_INTERVAL_SECONDS)
            await self.watch_job(run_id, backend, prompt_task, acquire_capacity=False)

    async def _refresh_job_status(self, run_id: str, backend: SubagentBackend, thread_id: str) -> None:
        """Refresh one job status from the backend."""
        try:
            remote_job_id = backend.active_remote_job_id(thread_id)
            if remote_job_id is not None and self.registry[run_id].remote_job_id != remote_job_id:
                self.registry.set_remote_job_id(run_id, remote_job_id)
            status = await backend.job_status(thread_id)
        except Exception:
            return
        remote_job_id = backend.active_remote_job_id(thread_id)
        if remote_job_id is not None and self.registry[run_id].remote_job_id != remote_job_id:
            self.registry.set_remote_job_id(run_id, remote_job_id)
        current_status = self.registry[run_id].status
        if status is SubagentJobStatus.RUNNING and current_status is SubagentJobStatus.PENDING:
            self.publish_job_start(self.registry.mark_running(run_id, thread_id=thread_id))
        elif status is SubagentJobStatus.FAIL and current_status in {
            SubagentJobStatus.PENDING,
            SubagentJobStatus.RUNNING,
        }:
            self.registry.mark_failed(run_id, error="remote job failed")
        elif status is SubagentJobStatus.DONE and current_status is SubagentJobStatus.PENDING:
            self.publish_job_start(self.registry.mark_running(run_id, thread_id=thread_id))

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
        if self.registry[run_id].status in TERMINAL_SUBAGENT_JOB_STATUSES:
            if isinstance(result, Coroutine):
                result.close()
            return
        # Convert backend exceptions into the same persisted failure as normal execution.
        try:
            turn_result = await result
        except Exception as exc:
            if self._publish_existing_job_end(run_id):
                return
            self.publish_job_end(self.registry.mark_failed(run_id, error=str(exc)))
            return
        if self._publish_existing_job_end(run_id):
            return
        await self.finish_job(run_id, backend, turn_result)

    def _publish_existing_job_end(self, run_id: str) -> bool:
        """Publish a terminal job event if another process already persisted the result."""
        job = self.registry[run_id]
        if job.status not in {SubagentJobStatus.DONE, SubagentJobStatus.FAIL}:
            return False
        self.publish_job_end(job)
        return True

    async def finish_job(
        self,
        run_id: str,
        backend: SubagentBackend,
        turn_result: SubagentTurnResult,
    ) -> None:
        """Persist and publish one backend result."""
        # Finishing is idempotent because normal execution and recovery can converge here.
        if self.registry[run_id].status in TERMINAL_SUBAGENT_JOB_STATUSES:
            return
        report_path = None
        cache_path = backend.response_cache
        # Cache configured responses, but do not fail a completed job if the write fails.
        if cache_path is not None and turn_result.state == "completed" and turn_result.output.strip():
            job = self.registry[run_id]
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
        job = self.registry.mark_finished(
            run_id,
            state=turn_result.state,
            result=turn_result.output,
            report_path=report_path,
        )
        self.publish_job_end(job)

    def publish_job_start(self, job: SubagentJob) -> None:
        """Publish the standard running event for a persisted job."""
        if self._event_bus is not None:
            JobStart(job_event_payload(job)).publish(self._event_bus)

    def publish_job_end(self, job: SubagentJob) -> None:
        """Publish the standard terminal event for a persisted job."""
        if self._event_bus is not None:
            JobEnd(job_event_payload(job)).publish(self._event_bus)


def job_event_payload(job: SubagentJob) -> dict[str, object]:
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


def set_backend_workspace_root(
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
