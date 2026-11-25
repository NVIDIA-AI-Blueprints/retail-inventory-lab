# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Restart reconciliation for persisted subagent jobs."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from .backends import SubagentBackend, SubagentReconciliation, SubagentReconciliationAction
from .models import SubagentJob, SubagentJobStatus
from .runner import BackendObserved, SubagentJobRunner, UpdateSubagentLifecycle
from .task_manager import RunTaskManager

_LOGGER = logging.getLogger(__name__)
_UNSAVED_DISPATCH_REASON = (
    "Experiment dispatch may have stopped before its board state was saved. "
    "Retry this work by moving the experiment."
)
_ACTION_STATUSES = {
    SubagentReconciliationAction.INTERRUPT: SubagentJobStatus.INTERRUPTED,
    SubagentReconciliationAction.CANCEL: SubagentJobStatus.CANCELLED,
    SubagentReconciliationAction.FAIL: SubagentJobStatus.FAIL,
}


@dataclass(slots=True)
class SubagentServiceReconciler:
    """Apply backend-owned recovery decisions through service operations."""

    backends: dict[str, SubagentBackend]
    list_jobs: Callable[[bool], list[SubagentJob]]
    update_lifecycle: UpdateSubagentLifecycle
    task_manager: RunTaskManager
    runner: SubagentJobRunner

    async def reconcile(self) -> dict[str, int]:
        """Reconcile every persisted job that still needs runtime ownership."""
        stats = {action.value.lower(): 0 for action in SubagentReconciliationAction}
        stats.update({"reconciled": 0, "scheduled": 0, "unrecoverable": 0})

        # Only jobs without active runtime ownership need recovery.
        for job in self.list_jobs(True):
            if self.task_manager.owns(job.run_id):
                continue

            backend = self.backends.get(job.subagent)
            if backend is None:
                reason = f"Configured backend '{job.subagent}' no longer exists; recovery is impossible."
                self.update_lifecycle(job.run_id, BackendObserved(status=SubagentJobStatus.FAIL, response=reason))
                stats["unrecoverable"] += 1
                stats["fail"] += 1
                _LOGGER.error(
                    "Unable to reconcile subagent job %s: backend %s is unavailable.",
                    job.run_id,
                    job.subagent,
                )
                continue

            try:
                experiment_id = job.launch_metadata.get("experiment_id")
                if (
                    job.status is SubagentJobStatus.PENDING
                    and not job.submission_started
                    and isinstance(experiment_id, str)
                    and experiment_id.strip()
                ):
                    # The job can be durable before its experiment's board
                    # update. A restart cannot prove that dispatch finished.
                    outcome = SubagentReconciliation(
                        action=SubagentReconciliationAction.INTERRUPT,
                        reason=_UNSAVED_DISPATCH_REASON,
                    )
                else:
                    # Backends own recovery for submitted and standalone work.
                    outcome = await backend.reconcile(job.model_copy(deep=True))
            except Exception as exc:
                _LOGGER.exception("Backend reconciliation failed for subagent job %s.", job.run_id)
                reason = f"backend reconciliation failed: {exc}"
                self.update_lifecycle(job.run_id, BackendObserved(status=SubagentJobStatus.FAIL, response=reason))
                stats["fail"] += 1
                continue

            await self._apply_outcome(job, backend, outcome)
            _LOGGER.info("Reconciled subagent job %s with action %s.", job.run_id, outcome.action.value)

            # Keep aggregate startup diagnostics separate from each job's durable result.
            stats[outcome.action.value.lower()] += 1
            stats["reconciled"] += 1
            if outcome.action is SubagentReconciliationAction.REDISPATCH:
                stats["scheduled"] += 1
        return stats

    async def _apply_outcome(
        self,
        job: SubagentJob,
        backend: SubagentBackend,
        outcome: SubagentReconciliation,
    ) -> None:
        """Route a typed reconciliation decision to its action handler."""
        match outcome.action:
            case SubagentReconciliationAction.COMPLETE:
                if outcome.result is None:
                    self.update_lifecycle(
                        job.run_id,
                        BackendObserved(
                            status=SubagentJobStatus.FAIL,
                            response="Backend returned COMPLETE without a result.",
                        ),
                    )
                    return
                self.runner.finish_job(job.run_id, backend, outcome.result)
            case SubagentReconciliationAction.REDISPATCH:
                thread_id = outcome.thread_id or job.thread_id
                if thread_id is None:
                    thread_id = await backend.new()
                if job.thread_id != thread_id:
                    self.update_lifecycle(job.run_id, BackendObserved(thread_id=thread_id))
                self.task_manager.schedule(job.run_id, self.runner.run_job(job.run_id, backend))
            case _:
                self.update_lifecycle(
                    job.run_id,
                    BackendObserved(status=_ACTION_STATUSES[outcome.action], response=outcome.reason),
                )
