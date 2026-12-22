# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execution lifecycle for persisted subagent jobs.

A run opens its session, invokes its backend, and releases its session, in
that order, within the shared capacity, and only then records how it ended.
An isolated run gets a fresh session in ``<session root>/<subagent>/<run-id>``.
Any run using an Arena MCP endpoint gets a credential that exists only in memory
until the run ends, including runs that resume an existing session.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import random
import secrets
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TypeAlias

from .backends import SubagentBackend
from .errors import SubagentSetupError
from .models import (
    BackendObserved,
    ConversationMessage,
    JobFinished,
    ProcessExited,
    SessionOpened,
    SessionSetupFailed,
    SubagentJob,
    SubagentJobStatus,
    SubagentLifecycleUpdate,
    SubagentMcpServer,
    SubagentSessionContext,
    SubmissionStarted,
)

ARENA_TOKEN_HEADER = "X-Arena-Token"
"""HTTP header that carries a run's Arena MCP credential."""

_REDACTED = "[redacted]"
_SESSION_SETUP_ATTEMPTS = 3
_SESSION_SETUP_RETRY_DELAY_SECONDS = 0.5
_LOGGER = logging.getLogger(__name__)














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
        session_root: Path | None,
        arena_mcp_urls: Mapping[str | tuple[str, str], str] | None = None,
    ) -> None:
        self._get_job: GetSubagentJob = get_job
        self._experiment_jobs: ListExperimentJobs = experiment_jobs
        self._update_lifecycle: UpdateSubagentLifecycle = update_lifecycle
        self._capacity: asyncio.Semaphore = asyncio.Semaphore(max_concurrent)
        self._workspace_root: Path = workspace_root.expanduser().resolve()
        self._session_root: Path | None = session_root
        self._arena_mcp_urls: dict[str | tuple[str, str], str] = dict(arena_mcp_urls or {})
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
                self._revoke_credentials(run_id)
                if job.session.isolated:
                    await self._release(self._get_job(run_id), backend)
            _ = self._update_lifecycle(run_id, outcome)

    async def _open_and_invoke(
        self, job: SubagentJob, backend: SubagentBackend,
    ) -> JobFinished | BackendObserved:
        """Open the job's session and invoke its backend; a failure becomes the run's failed ending."""
        try:
            await self._open_session_with_retries(job, backend)
        except Exception as exc:
            reason = f"The {job.subagent} session could not start: {str(exc) or type(exc).__name__}"
            _LOGGER.warning("Subagent job %s ended before its turn: %s", job.run_id, reason)
            return BackendObserved(status=SubagentJobStatus.FAIL, response=reason)
        job = self._get_job(job.run_id)
        # Persist that the backend may hold work before calling it; a restart then cannot tell whether it ran.
        _ = self._update_lifecycle(job.run_id, SubmissionStarted())
        try:
            return JobFinished(await backend.invoke(job))
        except Exception as exc:
            # Convert backend exceptions into the same persisted failure as a failed turn.
            _LOGGER.exception("Backend execution failed for subagent job %s.", job.run_id)
            return BackendObserved(status=SubagentJobStatus.FAIL, response=str(exc))

    async def _open_session_with_retries(self, job: SubagentJob, backend: SubagentBackend) -> None:
        """Retry classified setup failures before a session is announced or a turn is submitted."""
        for attempt in range(1, _SESSION_SETUP_ATTEMPTS + 1):
            try:
                await self._open_session(job, backend)
            except SubagentSetupError as exc:
                self._revoke_credentials(job.run_id)
                job = self._update_lifecycle(job.run_id, SessionSetupFailed(exc.failure))
                if (
                    not exc.failure.retryable
                    or attempt == _SESSION_SETUP_ATTEMPTS
                    or job.thread_id is not None
                    or job.submission_started
                ):
                    raise
                if job.session.isolated and not await self._release(job, backend):
                    raise RuntimeError(f"{exc} Arena could not clean up the failed session attempt.") from None
                _LOGGER.info(
                    "Retrying session setup for subagent job %s after attempt %d: %s", job.run_id, attempt, exc,
                )
                delay = _SESSION_SETUP_RETRY_DELAY_SECONDS * 2 ** (attempt - 1)
                await asyncio.sleep(delay + random.uniform(0, delay / 2))
            else:
                return

    async def _open_session(self, job: SubagentJob, backend: SubagentBackend) -> None:
        """Open the session the job's turn runs in and record its thread.

        The job's stage decides how: an isolated job gets a fresh session in
        its own directory, and a read-only job runs in the agent's read-only
        mode. A resumable job continues its experiment's latest thread with only
        the history that thread has not received; when the agent replaces that
        thread, or the job starts its experiment's first thread, the session
        gets the whole history.
        """
        token: str | None = None
        if job.session.arena_mcp is not None:
            token = secrets.token_urlsafe(32)
            self._credentials[_token_key(token)] = job.run_id

        try:
            if job.session.isolated:
                await self._open_isolated_session(job, backend, token)
            else:
                await self._open_project_session(job, backend, token)
        except Exception as exc:
            if token is not None and token in str(exc):
                raise RuntimeError(str(exc).replace(token, _REDACTED)) from None
            raise

    async def _open_project_session(self, job: SubagentJob, backend: SubagentBackend, token: str | None) -> None:
        """Create or resume a project session with this run's MCP configuration."""

        def exited(return_code: int) -> None:
            _ = self._update_lifecycle(job.run_id, ProcessExited(return_code))

        context = SubagentSessionContext(
            read_only=job.session.read_only, mcp_servers=self._mcp_servers(job, token), on_exit=exited,
        )
        previous = self._latest_thread_run(job) if backend.resumable else None
        if previous is None or previous.thread_id is None:
            thread_id = await backend.new(context)
            _ = self._update_lifecycle(job.run_id, SessionOpened(thread_id))
            return
        thread_id = await backend.resume(previous.thread_id, context)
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

    def _mcp_servers(self, job: SubagentJob, token: str | None = None) -> tuple[SubagentMcpServer, ...]:
        endpoint = job.session.arena_mcp
        if endpoint is None:
            return ()
        url = self._arena_mcp_urls.get((job.subagent, endpoint), self._arena_mcp_urls.get(endpoint))
        if url is None:
            raise RuntimeError(f"Arena's {endpoint} MCP endpoint has no configured URL.")
        headers = ((ARENA_TOKEN_HEADER, token),) if token is not None else ()
        return (SubagentMcpServer(name=str(job.launch_metadata["arena_mcp_server"]), url=url, headers=headers),)

    async def _open_isolated_session(self, job: SubagentJob, backend: SubagentBackend, token: str | None) -> None:
        """Open a fresh session in the job's own directory with this run's MCP configuration."""
        if self._session_root is None:
            raise RuntimeError("Arena has no directory for isolated sessions.")

        def opened(session_id: str) -> None:
            # Route activity that the agent reports while Arena configures the session to this run.
            _ = self._update_lifecycle(job.run_id, SessionOpened(session_id))

        context = SubagentSessionContext(
            cwd=_create_session_dir(self._session_root, job.subagent, job.run_id),
            mcp_servers=self._mcp_servers(job, token),
            title=f"Arena {job.subagent} {job.run_id}",
            read_only=job.session.read_only,
            on_created=opened,
        )
        opened(await backend.new(context))

    def _revoke_credentials(self, run_id: str) -> None:
        """End the authority of a run or failed setup attempt without deleting its thread."""
        for token_key in [key for key, owner in self._credentials.items() if owner == run_id]:
            del self._credentials[token_key]

    async def _release(self, job: SubagentJob, backend: SubagentBackend) -> bool:
        """Report whether an isolated run's session and directory were removed."""
        released = removed = True
        try:
            if job.thread_id is not None:
                await backend.release(job.thread_id)
        except Exception:
            released = False
            _LOGGER.warning("Unable to release session %s of subagent %s.", job.thread_id, job.subagent, exc_info=True)
        finally:
            if self._session_root is not None:
                removed = remove_session_dir(self._session_root, job.subagent, job.run_id)
        return released and removed


def job_event_payload(job: SubagentJob) -> dict[str, object]:
    """Return the standard payload for persisted subagent job events."""
    return {
        "run_id": job.run_id,
        "subagent": job.subagent,
        "status": job.status.value,
        "thread_id": job.thread_id,
        "launch_metadata": job.launch_metadata,
        "response": job.response,
        "metrics": job.metrics,
    }


def remove_session_dir(session_root: Path, subagent_name: str, run_id: str) -> bool:
    """Delete a run's isolated session directory and report whether cleanup succeeded."""
    root = session_root / subagent_name
    path = root / run_id
    if path.parent != root:
        # Run IDs come from job records, which can be edited; never leave the session root.
        _LOGGER.warning("Refusing to remove a session directory outside %s: %s", root, path)
        return False
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        pass
    except OSError:
        _LOGGER.warning("Unable to remove session directory %s.", path, exc_info=True)
        return False
    return True


def _create_session_dir(session_root: Path, subagent_name: str, run_id: str) -> Path:
    """Create a private, empty working directory for one run's isolated session."""
    root = session_root / subagent_name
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
