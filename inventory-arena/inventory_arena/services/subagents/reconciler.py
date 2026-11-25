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

_LOGGER = logging.getLogger(__name__)
_UNSUBMITTED_REASON = "Arena restarted before this run started."


@dataclass(slots=True)
class SubagentServiceReconciler:
    """End the jobs that were alive when Arena stopped.

    A backend recovers a finished result or interrupts the job; this is the
    only place a job becomes ``INTERRUPTED``.
    """

    backends: dict[str, SubagentBackend]
    list_jobs: Callable[[bool], list[SubagentJob]]
    update_lifecycle: UpdateSubagentLifecycle
    runner: SubagentJobRunner

    async def reconcile(self) -> dict[str, int]:
        """Reconcile every persisted job that is still alive and return counts by outcome."""
        stats = {action.value.lower(): 0 for action in SubagentReconciliationAction} | {"fail": 0}
        for job in self.list_jobs(True):
            try:
                backend = self.backends[job.subagent]
                if job.status is SubagentJobStatus.PENDING and not job.submission_started:
                    # The backend never received this job, so it has nothing to recover.
                    outcome = SubagentReconciliation(SubagentReconciliationAction.INTERRUPT, _UNSUBMITTED_REASON)
                else:
                    outcome = await backend.reconcile(job.model_copy(deep=True))
            except Exception as exc:
                _LOGGER.exception("Backend reconciliation failed for subagent job %s.", job.run_id)
                self.update_lifecycle(
                    job.run_id, BackendObserved(SubagentJobStatus.FAIL, f"backend reconciliation failed: {exc}"),
                )
                stats["fail"] += 1
                continue
            if outcome.action is SubagentReconciliationAction.COMPLETE:
                assert outcome.result is not None
                self.runner.finish_job(job.run_id, backend, outcome.result)
            else:
                self.update_lifecycle(job.run_id, BackendObserved(SubagentJobStatus.INTERRUPTED, outcome.reason))
            stats[outcome.action.value.lower()] += 1
            _LOGGER.info("Reconciled subagent job %s with action %s.", job.run_id, outcome.action.value)
        return stats
