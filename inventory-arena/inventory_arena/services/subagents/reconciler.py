# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Restart reconciliation for persisted subagent jobs."""

from __future__ import annotations

import logging
from collections.abc import Callable, Container
from dataclasses import dataclass

from .backends import SubagentBackend, SubagentReconciliation, SubagentReconciliationAction
from .models import SubagentJob, SubagentJobStatus
from .runner import (
    BackendObserved,
    GetSubagentJob,
    SubagentJobRunner,
    UpdateSubagentLifecycle,
)
from .task_manager import RunTaskManager

_LOGGER = logging.getLogger(__name__)
_UNSAVED_DISPATCH_REASON = (
    "Experiment dispatch may have stopped before its board state was saved. "
    "Retry this work from the experiment."
)
_ISOLATED_RUN_REASON = (
    "Arena restarted during this run, and its isolated session cannot be resumed. "
    "Retry this work from the experiment."
)


@dataclass(slots=True)
class SubagentServiceReconciler:
    """Apply backend-owned recovery decisions through service operations.

    Runs of isolated subagents, such as judge reviews, own a session, working
    directory, and credential that end with the process. They are always
    interrupted instead of continued or dispatched again.
    """

    backends: dict[str, SubagentBackend]
    list_jobs: Callable[[bool], list[SubagentJob]]
    get_job: GetSubagentJob
    update_lifecycle: UpdateSubagentLifecycle
    task_manager: RunTaskManager
    runner: SubagentJobRunner
    isolated_subagents: frozenset[str] = frozenset()
    # Runs this process is still dispatching, such as isolated sessions being created.
    dispatching_runs: Container[str] = frozenset()

    async def reconcile(self) -> dict[str, int]:
        """Reconcile every persisted job that still needs runtime ownership."""
        stats = {action.value.lower(): 0 for action in SubagentReconciliationAction}
        stats.update({"reconciled": 0, "scheduled": 0, "unrecoverable": 0})

        # Only jobs without active runtime ownership need recovery.
        for job in self.list_jobs(True):
            if self.task_manager.owns(job.run_id) or job.run_id in self.dispatching_runs:
                continue

            backend = self.backends.get(job.subagent)
            if backend is None:
                reason = f"Configured backend '{job.subagent}' no longer exists; recovery is impossible."
                self.update_lifecycle(
                    job.run_id,
                    BackendObserved(status=SubagentJobStatus.FAIL, response=reason),
                )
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
                if job.subagent in self.isolated_subagents:
                    # Its session, directory, and credential ended with the old process.
                    outcome = SubagentReconciliation(
                        action=SubagentReconciliationAction.INTERRUPT,
                        reason=_ISOLATED_RUN_REASON,
                        thread_id=job.thread_id,
                    )
                elif (
                    job.status is SubagentJobStatus.PENDING
                    and not job.submission_started
                    and job.remote_job_id is None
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
                self.update_lifecycle(
                    job.run_id,
                    BackendObserved(status=SubagentJobStatus.FAIL, response=reason),
                )
                stats["fail"] += 1
                continue

            # Perform the outcome requested by the backend
            await self._apply_outcome(job, backend, outcome)
            _LOGGER.info(
                "Reconciled subagent job %s with action %s.",
                job.run_id,
                outcome.action.value,
            )

            # Keep aggregate startup diagnostics separate from each job's durable result.
            stats[outcome.action.value.lower()] += 1
            stats["reconciled"] += 1
            if outcome.action in {SubagentReconciliationAction.MONITOR, SubagentReconciliationAction.REDISPATCH}:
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
            case SubagentReconciliationAction.INTERRUPT:
                self._apply_interrupt(job, outcome)
            case SubagentReconciliationAction.CANCEL:
                self._apply_cancel(job, outcome)
            case SubagentReconciliationAction.FAIL:
                self._apply_fail(job, outcome)
            case SubagentReconciliationAction.COMPLETE:
                self._apply_complete(job, backend, outcome)
            case SubagentReconciliationAction.REDISPATCH:
                await self._apply_redispatch(job, backend, outcome)
            case SubagentReconciliationAction.MONITOR:
                self._apply_monitor(job, backend, outcome)

    def _apply_interrupt(self, job: SubagentJob, outcome: SubagentReconciliation) -> None:
        self.update_lifecycle(
            job.run_id,
            BackendObserved(status=SubagentJobStatus.INTERRUPTED, response=outcome.reason),
        )

    def _apply_cancel(self, job: SubagentJob, outcome: SubagentReconciliation) -> None:
        self.update_lifecycle(
            job.run_id,
            BackendObserved(status=SubagentJobStatus.CANCELLED, response=outcome.reason),
        )

    def _apply_fail(self, job: SubagentJob, outcome: SubagentReconciliation) -> None:
        self.update_lifecycle(
            job.run_id,
            BackendObserved(status=SubagentJobStatus.FAIL, response=outcome.reason),
        )

    def _apply_complete(
        self,
        job: SubagentJob,
        backend: SubagentBackend,
        outcome: SubagentReconciliation,
    ) -> None:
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

    async def _apply_redispatch(
        self,
        job: SubagentJob,
        backend: SubagentBackend,
        outcome: SubagentReconciliation,
    ) -> None:
        thread_id = outcome.thread_id or job.thread_id
        if thread_id is None:
            thread_id = await backend.new()
        if job.thread_id != thread_id:
            self.update_lifecycle(job.run_id, BackendObserved(thread_id=thread_id))
        self.task_manager.schedule(job.run_id, self.runner.run_job(job.run_id, backend, thread_id))

    def _apply_monitor(
        self,
        job: SubagentJob,
        backend: SubagentBackend,
        outcome: SubagentReconciliation,
    ) -> None:
        if not outcome.thread_id or not outcome.remote_job_id:
            self.update_lifecycle(
                job.run_id,
                BackendObserved(
                    status=SubagentJobStatus.FAIL,
                    response="Backend returned MONITOR without durable identifiers.",
                ),
            )
            return
        current_job = self.get_job(job.run_id)
        status = (
            SubagentJobStatus.RUNNING
            if current_job.status is SubagentJobStatus.PENDING
            and outcome.backend_status == SubagentJobStatus.RUNNING.value
            else None
        )
        recovered_job = self.update_lifecycle(
            job.run_id,
            BackendObserved(
                thread_id=outcome.thread_id,
                remote_job_id=outcome.remote_job_id,
                status=status,
            ),
        )
        self.task_manager.schedule(job.run_id, self._monitor_job(recovered_job, backend))

    async def _monitor_job(self, job: SubagentJob, backend: SubagentBackend) -> None:
        if job.thread_id is None or job.remote_job_id is None:
            raise ValueError(f"Recovered job lacks durable identifiers: {job.run_id}")
        await self.runner.watch_job(
            job.run_id,
            backend,
            backend.remote_job_result(job.thread_id, job.remote_job_id),
            acquire_capacity=True,
        )
