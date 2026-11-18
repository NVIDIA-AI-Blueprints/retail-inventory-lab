# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execution lifecycle for persisted subagent jobs."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

from ...helpers import resolve_project_path
from .backends import SubagentBackend, SubagentTurnResult
from .models import (
    EXPERIMENT_JOB_ROLE_METADATA_KEY,
    TERMINAL_SUBAGENT_JOB_STATUSES,
    SubagentJob,
    SubagentJobStatus,
)

_JOB_STATUS_POLL_INTERVAL_SECONDS = 1.0
_RESPONSE_SLUG_LENGTH = 64
_DEVELOPER_PROMPT_TEMPLATE = """You are a developer agent working for Inventory Agent.
Your persisted Arena job ID is {job_id}.

{task}"""
_EVALUATOR_PROMPT_TEMPLATE = """You are an evaluation worker working for Inventory Agent.
Your persisted Arena job ID is {job_id}.

{task}"""
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SubmissionStarted:
    """Record that backend submission may have created external work."""


@dataclass(frozen=True, slots=True)
class BackendObserved:
    """Record identifiers and status observed from a backend."""

    thread_id: str | None = None
    remote_job_id: str | None = None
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
    """Run and monitor subagent jobs through service-owned lifecycle callbacks."""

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

    async def run_job(self, run_id: str, backend: SubagentBackend, thread_id: str, prompt: str) -> None:
        """Run a subagent prompt and keep the persisted job status updated."""
        # Capacity covers the backend submission and the entire active turn.
        async with self._capacity:
            # Development and evaluation share a backend but retain distinct roles.
            job = self._get_job(run_id)
            if job.subagent == "developer":
                template = (
                    _EVALUATOR_PROMPT_TEMPLATE
                    if job.launch_metadata.get(EXPERIMENT_JOB_ROLE_METADATA_KEY) == "evaluator"
                    else _DEVELOPER_PROMPT_TEMPLATE
                )
                prompt = template.format(job_id=job.run_id, task=prompt)

            # Persist the unsafe-to-redispatch boundary before calling the backend.
            _ = self._update_lifecycle(run_id, SubmissionStarted())
            prompt_task = asyncio.create_task(backend.prompt(thread_id, prompt))

            # Let the prompt establish its active-turn state before polling the
            # backend, so a prior turn cannot win the first observation.
            await asyncio.sleep(0)

            # Capture backend status and durable IDs while the prompt is running.
            while not prompt_task.done():
                await self._refresh_job_status(run_id, backend, thread_id)
                if prompt_task.done():
                    break
                _ = await asyncio.wait({prompt_task}, timeout=_JOB_STATUS_POLL_INTERVAL_SECONDS)
            await self.watch_job(run_id, backend, prompt_task, acquire_capacity=False)

    async def _refresh_job_status(self, run_id: str, backend: SubagentBackend, thread_id: str) -> None:
        """Refresh one job status from the backend."""
        try:
            status = await backend.job_status(thread_id)
            remote_job_id = backend.active_remote_job_id(thread_id)
        except Exception:
            _LOGGER.debug("Unable to refresh status for subagent job %s.", run_id, exc_info=True)
            return
        _ = self._update_lifecycle(
            run_id,
            BackendObserved(
                thread_id=thread_id,
                remote_job_id=remote_job_id,
                status=status,
                response="remote job failed" if status is SubagentJobStatus.FAIL else None,
            ),
        )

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
        # Still consume a completed task so its response can enrich missing
        # terminal data without producing another end event.
        terminal = self._get_job(run_id).status in TERMINAL_SUBAGENT_JOB_STATUSES
        completed_task = isinstance(result, asyncio.Future) and result.done()
        if terminal and not completed_task:
            if isinstance(result, Coroutine):
                result.close()
            return
        # Convert backend exceptions into the same persisted failure as normal execution.
        try:
            turn_result = await result
        except Exception as exc:
            _LOGGER.exception("Backend execution failed for subagent job %s.", run_id)
            _ = self._update_lifecycle(
                run_id,
                BackendObserved(status=SubagentJobStatus.FAIL, response=str(exc)),
            )
            return
        self.finish_job(run_id, backend, turn_result)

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
                result = f"Subagent result saved to {response_path}."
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
        "parent_run_id": job.parent_run_id,
        "resolution_run_id": job.resolution_run_id,
        "remote_job_id": job.remote_job_id,
        "response": job.response,
        "response_path": job.response_path,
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
