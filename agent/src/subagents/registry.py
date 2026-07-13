"""Persistent subagent job registry backed by diskcache."""

from __future__ import annotations

from pathlib import Path

from diskcache import Index  # type: ignore[import-untyped]

from .backends.protocol import SubagentBackendType, SubagentTurnState
from .models import TERMINAL_SUBAGENT_JOB_STATUSES, SubagentJob, SubagentJobStatus


class SubagentRegistry:
    """diskcache-backed subagent job registry."""

    def __init__(self, path: Path | str) -> None:
        self._records: Index = Index(str(Path(path)))

    def create(
        self,
        *,
        subagent_name: str,
        backend_type: SubagentBackendType,
        task: str,
        thread_id: str | None = None,
        launch_metadata: dict[str, object] | None = None,
        parent_run_id: str | None = None,
        now: float | None = None,
    ) -> SubagentJob:
        """Create and persist a pending subagent job."""
        job = SubagentJob(
            subagent=subagent_name,
            thread_id=thread_id,
            prompt=task,
            launch_metadata=launch_metadata or {},
            parent_run_id=parent_run_id,
            submission_started=False,
        )
        self.save(job)
        return job

    def get(self, run_id: str) -> SubagentJob | None:
        """Return a subagent job by run id."""
        payload = self._records.get(run_id)
        return SubagentJob.model_validate(payload) if isinstance(payload, dict) else None

    def __getitem__(self, run_id: str) -> SubagentJob:
        """Return a subagent job by run id or raise KeyError."""
        job = self.get(run_id)
        if job is None:
            raise KeyError(run_id)
        return job

    def save(self, job: SubagentJob, *, now: float | None = None) -> None:
        """Persist a subagent job."""
        self._records[job.run_id] = job.model_dump(mode="json")

    def mark_running(
        self,
        run_id: str,
        *,
        thread_id: str,
        now: float | None = None,
    ) -> SubagentJob:
        """Mark a job as running."""
        job = self[run_id]
        job.thread_id = thread_id
        job.status = SubagentJobStatus.RUNNING
        self.save(job)
        return job

    def set_remote_job_id(self, run_id: str, remote_job_id: str, *, now: float | None = None) -> SubagentJob:
        """Persist the backend-specific remote job id for a subagent job."""
        job = self[run_id]
        job.remote_job_id = remote_job_id
        self.save(job)
        return job

    def mark_submission_started(self, run_id: str) -> SubagentJob:
        """Persist that backend submission may have produced external work."""
        job = self[run_id]
        job.submission_started = True
        self.save(job)
        return job

    def mark_finished(
        self,
        run_id: str,
        *,
        state: SubagentTurnState,
        result: str,
        report_path: str | None = None,
        now: float | None = None,
    ) -> SubagentJob:
        """Mark a job as finished from a backend turn result."""
        job = self[run_id]
        job.status = _job_status_from_turn_state(state)
        job.response = result
        job.report_path = report_path
        self.save(job)
        return job

    def mark_failed(
        self,
        run_id: str,
        *,
        error: str,
        now: float | None = None,
    ) -> SubagentJob:
        """Mark a job as failed."""
        job = self[run_id]
        job.status = SubagentJobStatus.FAIL
        job.response = error
        self.save(job)
        return job

    def mark_interrupted(
        self,
        run_id: str,
        *,
        reason: str,
        now: float | None = None,
    ) -> SubagentJob:
        """Mark a job as interrupted by loss of its local backend process."""
        job = self[run_id]
        job.status = SubagentJobStatus.INTERRUPTED
        job.response = reason
        self.save(job)
        return job

    def mark_continued(self, run_id: str, *, resolution_run_id: str, now: float | None = None) -> SubagentJob:
        """Link an interrupted job to the follow-up run that continues it."""
        job = self[run_id]
        job.resolution_run_id = resolution_run_id
        self.save(job)
        return job

    def mark_cancelled(
        self,
        run_id: str,
        *,
        reason: str,
        now: float | None = None,
    ) -> SubagentJob:
        """Mark a job as cancelled."""
        job = self[run_id]
        job.status = SubagentJobStatus.CANCELLED
        job.response = reason
        self.save(job)
        return job

    def list_all(self) -> list[SubagentJob]:
        """Return every persisted job in stable order."""
        records = [
            SubagentJob.model_validate(payload) for payload in self._records.values() if isinstance(payload, dict)
        ]
        return sorted(records, key=lambda record: record.run_id)

    def list_alive(self) -> list[SubagentJob]:
        """Return persisted jobs that have not reached a terminal status."""
        return [record for record in self.list_all() if record.status not in TERMINAL_SUBAGENT_JOB_STATUSES]

    def list_for_subagent(self, subagent_name: str) -> list[SubagentJob]:
        """Return persisted jobs for one subagent."""
        return [record for record in self.list_all() if record.subagent == subagent_name]


def _job_status_from_turn_state(state: SubagentTurnState) -> SubagentJobStatus:
    """Map a backend turn state to a persisted job status."""
    if state == "completed":
        return SubagentJobStatus.DONE
    if state == "cancelled":
        return SubagentJobStatus.CANCELLED
    return SubagentJobStatus.FAIL
