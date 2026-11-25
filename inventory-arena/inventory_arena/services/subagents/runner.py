# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execution lifecycle for persisted subagent jobs."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

from ...helpers import resolve_project_path
from .backends import SubagentBackend, SubagentTurnResult
from .models import SubagentJob, SubagentJobStatus

_RESPONSE_SLUG_LENGTH = 64
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SubmissionStarted:
    """Record that backend submission may have created external work."""


@dataclass(frozen=True, slots=True)
class BackendObserved:
    """Record a thread or status observed outside a finished turn, such as a failure."""

    thread_id: str | None = None
    status: SubagentJobStatus | None = None
    response: str | None = None


@dataclass(frozen=True, slots=True)
class JobFinished:
    """Record a completed backend turn."""

    result: SubagentTurnResult
    response: str
    response_path: str | None = None


@dataclass(frozen=True, slots=True)
class PermissionStateChanged:
    """Record whether a running job is waiting for a user permission choice."""

    waiting: bool


SubagentLifecycleUpdate: TypeAlias = SubmissionStarted | BackendObserved | JobFinished | PermissionStateChanged
GetSubagentJob: TypeAlias = Callable[[str], SubagentJob]
UpdateSubagentLifecycle: TypeAlias = Callable[[str, SubagentLifecycleUpdate], SubagentJob]


class SubagentJobRunner:
    """Run subagent jobs through service-owned lifecycle callbacks."""

    def __init__(
        self,
        *,
        get_job: GetSubagentJob,
        update_lifecycle: UpdateSubagentLifecycle,
        max_concurrent: int,
        workspace_root: Path,
    ) -> None:
        self._get_job: GetSubagentJob = get_job
        self._update_lifecycle: UpdateSubagentLifecycle = update_lifecycle
        self._capacity: asyncio.Semaphore = asyncio.Semaphore(max_concurrent)
        self._workspace_root: Path = workspace_root.expanduser().resolve()

    async def run_job(self, run_id: str, backend: SubagentBackend) -> None:
        """Invoke a job's backend within the shared capacity and persist its result.

        Capacity covers the backend submission and the entire turn, including
        its cleanup after cancellation.
        """
        async with self._capacity:
            job = self._get_job(run_id)
            # Persist the unsafe-to-redispatch boundary before calling the backend.
            _ = self._update_lifecycle(run_id, SubmissionStarted())
            try:
                result = await backend.invoke(job)
            except Exception as exc:
                # Convert backend exceptions into the same persisted failure as a failed turn.
                _LOGGER.exception("Backend execution failed for subagent job %s.", run_id)
                _ = self._update_lifecycle(run_id, BackendObserved(status=SubagentJobStatus.FAIL, response=str(exc)))
                return
            self.finish_job(run_id, backend, result)

    def finish_job(
        self,
        run_id: str,
        backend: SubagentBackend,
        turn_result: SubagentTurnResult,
    ) -> None:
        """Prepare one backend result for service-owned persistence."""
        job = self._get_job(run_id)
        result = turn_result.output
        response_path = None
        cache_path = backend.response_cache
        # Cache configured responses, but do not fail a completed job if the write fails.
        if cache_path is not None and turn_result.state == "completed" and turn_result.output.strip():
            try:
                response_file = _response_path(self._workspace_root, cache_path, job, turn_result.output)
                response_file.parent.mkdir(parents=True, exist_ok=True)
                response_file.write_text(turn_result.output, encoding="utf-8")
                response_path = (
                    resolve_project_path(self._workspace_root, response_file)
                    .relative_to(self._workspace_root)
                    .as_posix()
                )
            except ValueError as exc:
                _ = self._update_lifecycle(run_id, BackendObserved(status=SubagentJobStatus.FAIL, response=str(exc)))
                return
            except OSError:
                _LOGGER.warning("Unable to cache response for subagent job %s.", run_id, exc_info=True)
        _ = self._update_lifecycle(
            run_id,
            JobFinished(result=turn_result, response=result, response_path=response_path),
        )


def job_event_payload(job: SubagentJob) -> dict[str, object]:
    """Return the standard payload for persisted subagent job events."""
    return {
        "run_id": job.run_id,
        "subagent": job.subagent,
        "status": job.status.value,
        "thread_id": job.thread_id,
        "launch_metadata": job.launch_metadata,
        "response": job.response,
        "response_path": job.response_path,
        "metrics": job.metrics,
    }


def _response_path(
    workspace_root: Path,
    cache_path: Path,
    job: SubagentJob,
    output: str,
) -> Path:
    """Return a deterministic cache path for a completed subagent response."""
    cache_root = resolve_project_path(workspace_root, cache_path)
    return resolve_project_path(
        workspace_root, cache_root / f"{_response_slug(job, output)}-{job.run_id.removeprefix('subagent-run-')[:8]}.md"
    )


def _response_slug(job: SubagentJob, output: str) -> str:
    """Slugify the report's first Markdown H1, falling back to its prompt."""
    heading = re.search(r"(?m)^#\s+(.+?)\s*$", output)
    source = heading.group(1).rstrip("#").strip() if heading is not None else job.prompt
    words = re.findall(r"[a-z0-9]+", source.lower())
    slug = "-".join(words)[:_RESPONSE_SLUG_LENGTH].strip("-")
    return slug or job.subagent
