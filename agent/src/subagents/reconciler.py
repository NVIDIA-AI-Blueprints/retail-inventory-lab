"""Restart reconciliation for persisted subagent jobs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..utilities.task_manager import RunTaskManager
from .backends import SubagentBackend, SubagentReconciliation, SubagentReconciliationAction
from .models import SubagentJob, SubagentJobStatus
from .registry import SubagentRegistry

if TYPE_CHECKING:
    from .service import SubagentService


@dataclass(slots=True)
class SubagentServiceReconciler:
    """Apply backend-owned recovery decisions through service operations."""

    backends: dict[str, SubagentBackend]
    registry: SubagentRegistry
    task_manager: RunTaskManager
    service: SubagentService

    async def reconcile(self) -> dict[str, int]:
        """Reconcile every persisted job that still needs runtime ownership."""
        stats = {action.value.lower(): 0 for action in SubagentReconciliationAction}
        stats.update(
            {"reconciled": 0, "scheduled": 0, "unrecoverable": 0, "failed": 0, "interrupted": 0, "cancelled": 0}
        )

        # Only jobs without active runtime ownership need recovery.
        for job in self.registry.list_alive():
            if self.task_manager.owns(job.run_id):
                continue

            backend = self.backends.get(job.subagent)
            if backend is None:
                reason = f"Configured backend '{job.subagent}' no longer exists; recovery is impossible."
                self.service.publish_job_end(self.registry.mark_failed(job.run_id, error=reason))
                stats["unrecoverable"] += 1
                stats["fail"] += 1
                continue

            # The backend decides what its persisted identifiers and remote state mean.
            try:
                outcome = await backend.reconcile(job.model_copy(deep=True))
            except Exception as exc:
                reason = f"backend reconciliation failed: {exc}"
                self.service.publish_job_end(self.registry.mark_failed(job.run_id, error=reason))
                stats["failed"] += 1
                stats["fail"] += 1
                continue

            # Perform the outcome requested by the backend
            await self._apply_outcome(job, backend, outcome)

            # Keep aggregate startup diagnostics separate from each job's durable result.
            stats[outcome.action.value.lower()] += 1
            stats["reconciled"] += 1
            if outcome.action in {SubagentReconciliationAction.MONITOR, SubagentReconciliationAction.REDISPATCH}:
                stats["scheduled"] += 1
            if outcome.action is SubagentReconciliationAction.INTERRUPT:
                stats["interrupted"] += 1
            elif outcome.action is SubagentReconciliationAction.CANCEL:
                stats["cancelled"] += 1
            elif outcome.action is SubagentReconciliationAction.FAIL:
                stats["failed"] += 1
        return stats

    async def _apply_outcome(
        self,
        job: SubagentJob,
        backend: SubagentBackend,
        outcome: SubagentReconciliation,
    ) -> None:
        """Route a typed reconciliation decision to its action handler."""
        match outcome.action:
            case SubagentReconciliationAction.INTERRUPT:
                self._apply_interrupt(job, outcome)
            case SubagentReconciliationAction.CANCEL:
                self._apply_cancel(job, outcome)
            case SubagentReconciliationAction.FAIL:
                self._apply_fail(job, outcome)
            case SubagentReconciliationAction.COMPLETE:
                await self._apply_complete(job, backend, outcome)
            case SubagentReconciliationAction.REDISPATCH:
                await self._apply_redispatch(job, backend, outcome)
            case SubagentReconciliationAction.MONITOR:
                self._apply_monitor(job, backend, outcome)

    def _apply_interrupt(self, job: SubagentJob, outcome: SubagentReconciliation) -> None:
        self.registry.mark_interrupted(job.run_id, reason=outcome.reason)

    def _apply_cancel(self, job: SubagentJob, outcome: SubagentReconciliation) -> None:
        self.registry.mark_cancelled(job.run_id, reason=outcome.reason)

    def _apply_fail(self, job: SubagentJob, outcome: SubagentReconciliation) -> None:
        self.service.publish_job_end(self.registry.mark_failed(job.run_id, error=outcome.reason))

    async def _apply_complete(
        self,
        job: SubagentJob,
        backend: SubagentBackend,
        outcome: SubagentReconciliation,
    ) -> None:
        if outcome.result is None:
            failed_job = self.registry.mark_failed(
                job.run_id,
                error="Backend returned COMPLETE without a result.",
            )
            self.service.publish_job_end(failed_job)
            return
        await self.service.finish_job(job.run_id, backend, outcome.result)

    async def _apply_redispatch(
        self,
        job: SubagentJob,
        backend: SubagentBackend,
        outcome: SubagentReconciliation,
    ) -> None:
        thread_id = outcome.thread_id or job.thread_id
        if thread_id is None:
            thread_id = await backend.new()
            job.thread_id = thread_id
            self.registry.save(job)
        self.task_manager.schedule(job.run_id, self.service.run_job(job.run_id, backend, thread_id, job.prompt))

    def _apply_monitor(
        self,
        job: SubagentJob,
        backend: SubagentBackend,
        outcome: SubagentReconciliation,
    ) -> None:
        if not outcome.thread_id or not outcome.remote_job_id:
            failed_job = self.registry.mark_failed(
                job.run_id,
                error="Backend returned MONITOR without durable identifiers.",
            )
            self.service.publish_job_end(failed_job)
            return
        if (
            self.registry[job.run_id].status is SubagentJobStatus.PENDING
            and outcome.backend_status == SubagentJobStatus.RUNNING.value
        ):
            running_job = self.registry.mark_running(job.run_id, thread_id=outcome.thread_id)
            self.service.publish_job_start(running_job)
        recovered_job = job.model_copy(
            update={"thread_id": outcome.thread_id, "remote_job_id": outcome.remote_job_id}
        )
        self.task_manager.schedule(job.run_id, self._monitor_job(recovered_job, backend))

    async def _monitor_job(self, job: SubagentJob, backend: SubagentBackend) -> None:
        if job.thread_id is None or job.remote_job_id is None:
            raise ValueError(f"Recovered job lacks durable identifiers: {job.run_id}")
        await self.service.watch_job(
            job.run_id,
            backend,
            backend.remote_job_result(job.thread_id, job.remote_job_id),
            acquire_capacity=True,
        )
