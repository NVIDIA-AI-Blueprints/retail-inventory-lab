# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execution lifecycle for persisted subagent jobs.

A run opens its session, invokes its backend, and releases its session, in
that order, within the shared capacity, and only then records how it ended.
An isolated run gets a fresh session in ``<AGENT_ROOT>/<subagent>-sessions/
<run-id>`` and, when its backend names an Arena MCP endpoint, a credential that
exists only in memory until the session is released.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import secrets
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

from ... import config as arena_config
from ...helpers import resolve_project_path
from ..experiments.conversation import ConversationMessage
from .backends import SubagentBackend, SubagentMcpServer, SubagentSessionContext, SubagentTurnResult
from .models import SubagentJob, SubagentJobStatus

ARENA_TOKEN_HEADER = "X-Arena-Token"
"""HTTP header that carries an isolated run's Arena MCP credential."""

_RESPONSE_SLUG_LENGTH = 64
_REDACTED = "[redacted]"
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SessionOpened:
    """Record the thread a run works in and, after a resume, the history that thread still lacks."""

    thread_id: str
    messages: list[ConversationMessage] | None = None


@dataclass(frozen=True, slots=True)
class SubmissionStarted:
    """Record that backend submission may have created external work."""


@dataclass(frozen=True, slots=True)
class BackendObserved:
    """Record a job ending outside a finished turn, such as a backend failure or a restart."""

    status: SubagentJobStatus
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


SubagentLifecycleUpdate: TypeAlias = (
    SessionOpened | SubmissionStarted | BackendObserved | JobFinished | PermissionStateChanged
)
GetSubagentJob: TypeAlias = Callable[[str], SubagentJob]
ListExperimentJobs: TypeAlias = Callable[[str], list[SubagentJob]]
UpdateSubagentLifecycle: TypeAlias = Callable[[str, SubagentLifecycleUpdate], SubagentJob]


class SubagentJobRunner:
    """Run subagent jobs through service-owned lifecycle callbacks."""

    def __init__(
        self,
        *,
        get_job: GetSubagentJob,
        experiment_jobs: ListExperimentJobs,
        update_lifecycle: UpdateSubagentLifecycle,
        max_concurrent: int,
        workspace_root: Path,
        arena_mcp_urls: Mapping[str, str] | None = None,
    ) -> None:
        self._get_job: GetSubagentJob = get_job
        self._experiment_jobs: ListExperimentJobs = experiment_jobs
        self._update_lifecycle: UpdateSubagentLifecycle = update_lifecycle
        self._capacity: asyncio.Semaphore = asyncio.Semaphore(max_concurrent)
        self._workspace_root: Path = workspace_root.expanduser().resolve()
        self._arena_mcp_urls: dict[str, str] = dict(arena_mcp_urls or {})
        # Hashes of live run credentials mapped to their run IDs; raw credentials are never kept.
        self._credentials: dict[str, str] = {}
        # The task of each run that has not finished yet.
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def start(self, run_id: str, backend: SubagentBackend) -> None:
        """Start a run's task without waiting for it; the task is tracked until it finishes."""
        task = asyncio.create_task(self.run_job(run_id, backend))
        self._tasks[run_id] = task
        task.add_done_callback(lambda _task: self._tasks.pop(run_id, None))

    async def cancel(self, run_id: str) -> None:
        """Cancel a run's task, if it has one, and wait until the task has ended."""
        task = self._tasks.get(run_id)
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def cancel_all(self) -> None:
        """Cancel every run's task and wait until all of them have ended."""
        tasks = tuple(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def credential_owner(self, token: str | None) -> str | None:
        """Return the run whose session holds an Arena MCP credential, if any."""
        return self._credentials.get(_token_key(token)) if token else None

    async def run_job(self, run_id: str, backend: SubagentBackend) -> None:
        """Open a job's session, invoke its backend, release the session, and record how the run ended.

        Capacity covers the whole run. A cancelled run, whether stopped or
        shut down, releases its session and records nothing: a stop records
        the run's end itself, and the next startup interrupts a run that
        shutdown cut off.
        """
        async with self._capacity:
            job = self._get_job(run_id)
            try:
                outcome = await self._open_and_invoke(job, backend)
            finally:
                if job.session.isolated:
                    await self._release(self._get_job(run_id), backend)
            if isinstance(outcome, SubagentTurnResult):
                self.finish_job(run_id, backend, outcome)
            else:
                self._update_lifecycle(run_id, outcome)

    def finish_job(self, run_id: str, backend: SubagentBackend, turn_result: SubagentTurnResult) -> None:
        """Record a finished turn, caching its response where the backend is configured to."""
        job = self._get_job(run_id)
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
            JobFinished(result=turn_result, response=turn_result.output, response_path=response_path),
        )

    async def _open_and_invoke(
        self, job: SubagentJob, backend: SubagentBackend,
    ) -> SubagentTurnResult | BackendObserved:
        """Open the job's session and invoke its backend; a failure becomes the run's failed ending."""
        try:
            await self._open_session(job, backend)
        except Exception as exc:
            reason = f"The {job.subagent} session could not start: {str(exc) or type(exc).__name__}"
            _LOGGER.warning("Subagent job %s ended before its turn: %s", job.run_id, reason)
            return BackendObserved(status=SubagentJobStatus.FAIL, response=reason)
        job = self._get_job(job.run_id)
        # Persist that the backend may hold work before calling it; a restart then cannot tell whether it ran.
        _ = self._update_lifecycle(job.run_id, SubmissionStarted())
        try:
            return await backend.invoke(job)
        except Exception as exc:
            # Convert backend exceptions into the same persisted failure as a failed turn.
            _LOGGER.exception("Backend execution failed for subagent job %s.", job.run_id)
            return BackendObserved(status=SubagentJobStatus.FAIL, response=str(exc))

    async def _open_session(self, job: SubagentJob, backend: SubagentBackend) -> None:
        """Open the session the job's turn runs in and record its thread.

        The job's stage decides how: an isolated job gets a fresh session in
        its own directory, and a read-only job runs in the agent's read-only
        mode. A resumable job continues its experiment's latest thread with only
        the history that thread has not received; when the agent replaces that
        thread, or the job starts its experiment's first thread, the session
        gets the whole history.
        """
        if job.session.isolated:
            await self._open_isolated_session(job, backend)
            return
        read_only = job.session.read_only
        previous = self._latest_thread_run(job) if backend.resumable else None
        if previous is None or previous.thread_id is None:
            thread_id = await backend.new(SubagentSessionContext(read_only=read_only))
            _ = self._update_lifecycle(job.run_id, SessionOpened(thread_id))
            return
        thread_id = await backend.resume(previous.thread_id, read_only=read_only)
        # A resumed thread holds the earlier conversation; a session that replaced it gets the whole history.
        messages = _new_messages_since(previous, job.messages) if thread_id == previous.thread_id else None
        _ = self._update_lifecycle(job.run_id, SessionOpened(thread_id, messages))

    def _latest_thread_run(self, job: SubagentJob) -> SubagentJob | None:
        """Return the experiment's latest earlier run of the job's subagent that had a thread."""
        runs = [
            other for other in self._experiment_jobs(str(job.launch_metadata["experiment_id"]))
            if other.subagent == job.subagent and other.thread_id is not None
        ]
        return max(runs, key=lambda other: other.created_at, default=None)

    async def _open_isolated_session(self, job: SubagentJob, backend: SubagentBackend) -> None:
        """Open a fresh session in the job's own directory, with the Arena MCP endpoint its stage names.

        The credential resolves before the session exists, because the agent
        connects to the injected server while Arena creates the session. A
        failure is reported without the credential.
        """
        token: str | None = None
        servers: tuple[SubagentMcpServer, ...] = ()
        endpoint = job.session.arena_mcp
        if endpoint is not None:
            url = self._arena_mcp_urls.get(endpoint)
            if url is None:
                raise RuntimeError(f"Arena's {endpoint} MCP endpoint has no configured URL.")
            token = secrets.token_urlsafe(32)
            self._credentials[_token_key(token)] = job.run_id
            name = str(job.launch_metadata["arena_mcp_server"])
            servers = (SubagentMcpServer(name=name, url=url, headers=((ARENA_TOKEN_HEADER, token),)),)

        def opened(session_id: str) -> None:
            # Route activity that the agent reports while Arena configures the session to this run.
            _ = self._update_lifecycle(job.run_id, SessionOpened(session_id))

        context = SubagentSessionContext(
            cwd=_create_session_dir(job.subagent, job.run_id),
            mcp_servers=servers,
            title=f"Arena {job.subagent} {job.run_id}",
            read_only=job.session.read_only,
            on_created=opened,
        )
        try:
            opened(await backend.new(context))
        except Exception as exc:
            if token is not None and token in str(exc):
                raise RuntimeError(str(exc).replace(token, _REDACTED)) from None
            raise

    async def _release(self, job: SubagentJob, backend: SubagentBackend) -> None:
        """Revoke an isolated run's credential, release its session, and delete its directory."""
        for token_key in [key for key, owner in self._credentials.items() if owner == job.run_id]:
            del self._credentials[token_key]
        try:
            if job.thread_id is not None:
                await backend.release(job.thread_id)
        except Exception:
            _LOGGER.warning("Unable to release session %s of subagent %s.", job.thread_id, job.subagent, exc_info=True)
        finally:
            remove_session_dir(job.subagent, job.run_id)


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


def remove_session_dir(subagent_name: str, run_id: str) -> None:
    """Delete a run's isolated session directory, if it has one."""
    root = _session_root(subagent_name)
    path = root / run_id
    if path.parent != root:
        # Run IDs come from job records, which can be edited; never leave the session root.
        _LOGGER.warning("Refusing to remove a session directory outside %s: %s", root, path)
        return
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        return
    except OSError:
        _LOGGER.warning("Unable to remove session directory %s.", path, exc_info=True)


def _session_root(subagent_name: str) -> Path:
    """Return the Arena-owned directory that holds a subagent's isolated session directories.

    It is ``<AGENT_ROOT>/<subagent>-sessions``, private to this user, so
    agents whose sandboxes can write the project, /tmp, or $TMPDIR cannot
    place files in another run's working directory.
    """
    return Path(os.path.realpath(Path(arena_config.AGENT_ROOT) / f"{subagent_name}-sessions"))


def _create_session_dir(subagent_name: str, run_id: str) -> Path:
    """Create a private, empty working directory for one run's isolated session."""
    root = _session_root(subagent_name)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / run_id
    path.mkdir(mode=0o700)
    return path


def _token_key(token: str) -> str:
    """Return the lookup key for a credential, so the raw value is never kept."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _new_messages_since(previous: SubagentJob, messages: list[ConversationMessage]) -> list[ConversationMessage]:
    """Return the messages that a resumed thread has not received, without the worker's own previous response.

    A successful turn confirms its input was delivered. Other terminal states
    may have stopped before delivery, so that turn's input is replayed as well
    as messages saved while it ran.
    """
    if previous.messages:
        replay_previous = previous.status is not SubagentJobStatus.DONE
        boundary = previous.messages[0 if replay_previous else -1].id
        start = next(
            (index + (0 if replay_previous else 1) for index, message in enumerate(messages) if message.id == boundary),
            0,
        )
    else:
        # Empty turns have no message ID to use as a boundary.
        start = next(
            (index for index, message in enumerate(messages) if message.created_at >= previous.created_at),
            len(messages),
        )
    return [message for message in messages[start:] if message.id != f"worker:{previous.run_id}"]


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
    """Slugify the report's first Markdown H1, falling back to the subagent name."""
    heading = re.search(r"(?m)^#\s+(.+?)\s*$", output)
    words = re.findall(r"[a-z0-9]+", heading.group(1).lower()) if heading is not None else []
    return "-".join(words)[:_RESPONSE_SLUG_LENGTH].strip("-") or job.subagent
