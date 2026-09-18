"""AIQ-backed subagent runtime abstractions."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from uuid import uuid4

from ....config import AIQSubagentConfig
from ..models import SubagentJob, SubagentJobStatus
from .aiq_client import (
    FAILED_JOB_STATES,
    HTTP_TIMEOUT_SECONDS,
    SUCCESS_JOB_STATES,
    extract_job_id,
    extract_output,
    extract_reasoning_log,
    job_status_from_aiq_state,
    request_json_sync,
    validate_base_url,
)
from .protocol import (
    SubagentActivitySink,
    SubagentOperationNotSupported,
    SubagentPermissionError,
    SubagentReconciliation,
    SubagentReconciliationAction,
    SubagentStatus,
    SubagentTurnResult,
)

AIQ_ACCESS_CHANNEL = "skill"
CHAT_TIMEOUT_SECONDS = 3600
JOB_POLL_INTERVAL_SECONDS = 15
_LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class AIQSubagentBackend:
    """Backend for a remote AIQ subagent."""

    resumable: bool = field(init=False, default=False)

    name: str
    config: AIQSubagentConfig
    description: str
    _active_jobs: dict[str, str | None] = field(default_factory=dict)
    _active_turn_reasoning: dict[str, tuple[str, ...]] = field(default_factory=dict)
    _closed: bool = False
    _activity_sink: SubagentActivitySink | None = None

    @property
    def type(self) -> Literal["aiq"]:
        """Return the configured backend type."""
        return self.config.type

    @property
    def response_cache(self) -> Path | None:
        """Return the configured response cache directory."""
        return self.config.response_cache

    @property
    def url(self) -> str:
        """Return the AIQ service URL."""
        return validate_base_url(self.config.url)

    async def new(self) -> str:
        """Start a new local AIQ thread handle."""
        return f"{self.name}-{uuid4()}"

    async def resume(self, thread_id: str) -> str:
        """Raise because AIQ conversational threads cannot be resumed."""
        _ = thread_id
        raise SubagentOperationNotSupported("resume is not supported by AIQ backends")

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Send an AIQ prompt and return when a response is received."""
        self._raise_if_closed()
        self._active_jobs[thread_id] = None
        self._active_turn_reasoning[thread_id] = ()

        try:
            response = await self._request_json(
                "POST",
                "/chat",
                body={"messages": [{"role": "user", "content": message}]},
                headers={"X-AIQ-Mode": "headless", "X-AIQ-Access-Channel": AIQ_ACCESS_CHANNEL},
                timeout=CHAT_TIMEOUT_SECONDS,
            )
            job_id = extract_job_id(response)
            if job_id is not None:
                self._active_jobs[thread_id] = job_id
                return await self._poll_job(thread_id, job_id)
            return SubagentTurnResult(thread_id=thread_id, state="completed", output=extract_output(response))
        finally:
            self._active_jobs.pop(thread_id, None)
            self._active_turn_reasoning.pop(thread_id, None)

    async def reconcile(self, job: SubagentJob) -> SubagentReconciliation:
        """Restore and classify durable AIQ work."""
        if not job.thread_id or not job.remote_job_id:
            return SubagentReconciliation(
                action=SubagentReconciliationAction.FAIL,
                reason="AIQ submission state is ambiguous because no complete remote job identity was persisted.",
                thread_id=job.thread_id,
                remote_job_id=job.remote_job_id,
            )
        try:
            self.restore_active_job(job.thread_id, job.remote_job_id)
            status = await self.remote_job_status(job.remote_job_id)
        except Exception as exc:
            _LOGGER.warning(
                "Unable to reconcile AIQ job %s for backend %s.",
                job.remote_job_id,
                self.name,
                exc_info=True,
            )
            return SubagentReconciliation(
                action=SubagentReconciliationAction.FAIL,
                reason=f"AIQ remote job could not be reconciled: {exc}",
                thread_id=job.thread_id,
                remote_job_id=job.remote_job_id,
            )
        if status in {SubagentJobStatus.PENDING, SubagentJobStatus.RUNNING}:
            return SubagentReconciliation(
                action=SubagentReconciliationAction.MONITOR,
                reason="AIQ remote work is still active and monitoring was restored.",
                thread_id=job.thread_id,
                remote_job_id=job.remote_job_id,
                backend_status=status.value,
            )
        result = await self.remote_job_result(job.thread_id, job.remote_job_id)
        return SubagentReconciliation(
            action=SubagentReconciliationAction.COMPLETE,
            reason="AIQ remote work reached a terminal state and its result was recovered.",
            thread_id=job.thread_id,
            remote_job_id=job.remote_job_id,
            backend_status=status.value,
            result=result,
        )

    async def stop(self, thread_id: str) -> None:
        """Interrupt a running AIQ turn."""
        self._raise_if_closed()
        job_id = self._active_jobs.get(thread_id)
        if job_id is None:
            return
        await self.cancel_remote_job(job_id)

    async def cancel_remote_job(self, remote_job_id: str) -> None:
        """Cancel a durable AIQ job by remote job ID."""
        self._raise_if_closed()
        await self._request_json(
            "POST",
            f"/v1/jobs/async/job/{remote_job_id}/cancel",
            headers={"X-AIQ-Access-Channel": AIQ_ACCESS_CHANNEL},
        )
        _LOGGER.info("Cancelled AIQ job %s for backend %s.", remote_job_id, self.name)

    async def job_status(self, thread_id: str) -> SubagentJobStatus:
        """Return the current AIQ job status for a thread."""
        self._raise_if_closed()
        if thread_id not in self._active_jobs:
            return SubagentJobStatus.DONE
        job_id = self._active_jobs[thread_id]
        if job_id is None:
            return SubagentJobStatus.RUNNING

        return await self.remote_job_status(job_id)

    def active_remote_job_id(self, thread_id: str) -> str | None:
        """Return the active AIQ job ID for a thread when known."""
        return self._active_jobs.get(thread_id)

    def restore_active_job(self, thread_id: str, remote_job_id: str) -> None:
        """Restore a persisted AIQ job into the backend's runtime state."""
        self._raise_if_closed()
        existing_job_id = self._active_jobs.get(thread_id)
        if existing_job_id is not None and existing_job_id != remote_job_id:
            raise RuntimeError(f"AIQ thread {thread_id} is already attached to job {existing_job_id}")
        self._active_jobs[thread_id] = remote_job_id
        self._active_turn_reasoning[thread_id] = ()

    async def remote_job_status(self, remote_job_id: str) -> SubagentJobStatus:
        """Return the current AIQ status for a durable remote job."""
        status = await self._request_json(
            "GET",
            f"/v1/jobs/async/job/{remote_job_id}",
            headers={"X-AIQ-Access-Channel": AIQ_ACCESS_CHANNEL},
        )
        return job_status_from_aiq_state(str(status.get("status", "UNKNOWN")))

    async def remote_job_result(self, thread_id: str, remote_job_id: str) -> SubagentTurnResult:
        """Return the final result for a durable AIQ job."""
        try:
            status = await self.remote_job_status(remote_job_id)
            if status is SubagentJobStatus.DONE:
                report = await self._request_json(
                    "GET",
                    f"/v1/jobs/async/job/{remote_job_id}/report",
                    headers={"X-AIQ-Access-Channel": AIQ_ACCESS_CHANNEL},
                )
                return SubagentTurnResult(thread_id=thread_id, state="completed", output=extract_output(report))
            if status is SubagentJobStatus.FAIL:
                return SubagentTurnResult(
                    thread_id=thread_id,
                    state="failed",
                    output=f"AIQ job failed: {remote_job_id}",
                )
            return await self._poll_job(thread_id, remote_job_id)
        finally:
            if self._active_jobs.get(thread_id) == remote_job_id:
                self._active_jobs.pop(thread_id, None)
                self._active_turn_reasoning.pop(thread_id, None)

    async def close(self) -> None:
        """Close AIQ backend resources."""
        self._closed = True
        self._active_jobs.clear()
        self._active_turn_reasoning.clear()
        _LOGGER.info("Closed AIQ backend %s.", self.name)

    def status(self) -> SubagentStatus:
        """Return the current AIQ backend status."""
        if self._closed:
            state: Literal["idle", "running", "closed", "unavailable"] = "closed"
            detail = "AIQ backend is closed"
        elif self._active_jobs:
            state = "running"
            active_job_count = sum(job_id is not None for job_id in self._active_jobs.values())
            pending_turn_count = len(self._active_jobs) - active_job_count
            detail_parts: list[str] = []
            if active_job_count:
                detail_parts.append(f"{active_job_count} AIQ job(s) running")
            if pending_turn_count:
                detail_parts.append(f"{pending_turn_count} AIQ turn(s) pending job id")
            detail = ", ".join(detail_parts)
        else:
            state = "idle"
            detail = None
        active_turn_reasoning = tuple(
            entry for reasoning in self._active_turn_reasoning.values() for entry in reasoning
        )
        return SubagentStatus(
            name=self.name,
            type=self.type,
            state=state,
            active_turn_reasoning=active_turn_reasoning,
            detail=detail,
        )

    def set_activity_sink(self, sink: SubagentActivitySink | None) -> None:
        """Reserve the common activity callback for future AIQ streaming."""
        self._activity_sink = sink

    async def resolve_permission(self, thread_id: str, permission_id: str, option_id: str) -> None:
        """Reject permissions because AIQ does not use the ACP interaction."""
        del thread_id, permission_id, option_id
        raise SubagentPermissionError("AIQ subagents do not expose interactive permission requests")

    def set_workspace_root(self, workspace_root: Path) -> None:
        """Accept workspace root updates for backend protocol parity."""
        _ = workspace_root

    async def _poll_job(self, thread_id: str, job_id: str) -> SubagentTurnResult:
        """Poll an async AIQ job until it reaches a terminal state."""
        while True:
            status = await self._request_json(
                "GET",
                f"/v1/jobs/async/job/{job_id}",
                headers={"X-AIQ-Access-Channel": AIQ_ACCESS_CHANNEL},
            )
            job_state = str(status.get("status", "UNKNOWN")).lower()
            await self._refresh_turn_reasoning(thread_id, job_id)
            if job_state in SUCCESS_JOB_STATES:
                report = await self._request_json(
                    "GET",
                    f"/v1/jobs/async/job/{job_id}/report",
                    headers={"X-AIQ-Access-Channel": AIQ_ACCESS_CHANNEL},
                )
                return SubagentTurnResult(thread_id=thread_id, state="completed", output=extract_output(report))
            if job_state in FAILED_JOB_STATES:
                return SubagentTurnResult(thread_id=thread_id, state="failed", output=extract_output(status))
            await asyncio.sleep(JOB_POLL_INTERVAL_SECONDS)

    async def _refresh_turn_reasoning(self, thread_id: str, job_id: str) -> None:
        """Refresh observable AIQ job activity for status reporting."""
        state = await self._request_json(
            "GET",
            f"/v1/jobs/async/job/{job_id}/state",
            headers={"X-AIQ-Access-Channel": AIQ_ACCESS_CHANNEL},
        )
        self._active_turn_reasoning[thread_id] = extract_reasoning_log(state)

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
        timeout: int = HTTP_TIMEOUT_SECONDS,
    ) -> dict[str, object]:
        """Send an AIQ HTTP request and return the JSON response."""
        return await asyncio.to_thread(
            request_json_sync,
            self.url,
            method,
            path,
            body,
            headers or {},
            timeout,
        )

    def _raise_if_closed(self) -> None:
        """Raise when the backend has been closed."""
        if self._closed:
            raise RuntimeError(f"AIQ backend '{self.name}' is closed")
