"""Subagent service for dispatching work and recording job state."""

from __future__ import annotations

import asyncio
from pathlib import Path

from ..config import SUBAGENT_STORE, SubagentsConfig
from ..utilities.eventbus import AssistantService, EventBus
from ..utilities.task_manager import RunTaskManager
from .backends import (
    SubagentBackend,
    SubagentStatus,
    build_subagent_backends,
)
from .events import (
    ASSISTANT_THREAD_ID_METADATA_KEY,
    JobScheduled,
    JobStop,
    Stop,
)
from .models import TERMINAL_SUBAGENT_JOB_STATUSES, SubagentJob, SubagentJobStatus
from .reconciler import SubagentServiceReconciler
from .registry import SubagentRegistry
from .runner import SubagentJobRunner, job_event_payload, set_backend_workspace_root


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
        self._runner = SubagentJobRunner(
            registry=self._registry,
            max_concurrent=max_concurrent,
            event_bus=event_bus,
        )
        self._reconciler = SubagentServiceReconciler(
            backends=self._backends,
            registry=self._registry,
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

    def _get_backend(self, subagent_name: str) -> SubagentBackend:
        """Return a configured backend or raise a clear error."""
        try:
            return self._backends[subagent_name]
        except KeyError as exc:
            raise KeyError(f"unknown subagent: {subagent_name}") from exc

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

    def subagent_status(self, subagent_name: str) -> SubagentStatus:
        """Return current status for a configured subagent."""
        return self._get_backend(subagent_name).status()

    ## JOB INTERACTIONS

    def list_jobs(self) -> list[dict[str, object]]:
        """Return persisted jobs enriched with current backend capabilities."""
        jobs = []
        for job in self._registry.list_all():
            payload = job.model_dump(mode="json")
            backend = self._backends.get(job.subagent)
            payload["resumable"] = backend.resumable if backend is not None else False
            jobs.append(payload)
        return jobs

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
        set_backend_workspace_root(backend, launch_metadata)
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
            JobScheduled(job_event_payload(job)).publish(self._event_bus)

        self._task_manager.schedule(job.run_id, self._runner.run_job(job.run_id, backend, active_thread_id, task))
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
        # Serialize stopping with dispatches targeting the same thread.
        lock = self._thread_dispatch_locks.setdefault((subagent_name, thread_id), asyncio.Lock())
        async with lock:
            # Stop backend work before recording its active jobs as cancelled.
            await backend.stop(thread_id)
            cancelled_jobs = []
            for job in self._registry.list_for_subagent(subagent_name):
                if job.thread_id == thread_id and job.status not in TERMINAL_SUBAGENT_JOB_STATUSES:
                    cancelled_job = self._registry.mark_cancelled(
                        job.run_id,
                        reason=f"cancelled by stop_subagent for {thread_id}",
                    )
                    cancelled_jobs.append(cancelled_job)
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
