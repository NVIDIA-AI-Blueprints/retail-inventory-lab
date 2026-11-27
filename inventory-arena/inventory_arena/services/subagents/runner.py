# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execution lifecycle for persisted subagent jobs.

A run opens its session, invokes its backend, and releases its session, in
that order, within the shared capacity, and only then records how it ended.
An isolated run gets a fresh session in ``<AGENT_ROOT>/<subagent>-sessions/
<run-id>`` and, when its backend names an Arena MCP endpoint, a credential that
exists only in memory until the session is released.

Where a run executes is decided once per run. A sandboxed run gets its own
sandbox and its own ACP backend, created by the service's factory; the runner
owns the sandbox from creation to verified deletion. An environment failure
before the agent starts falls back to the host under ``auto`` with a notice,
and is refused under ``true``. A failure caused by the run's own directories
refuses the run in every mode.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import secrets
import shutil
from collections.abc import Callable, Coroutine, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

from ... import config as arena_config
from ..experiments.conversation import ConversationMessage
from .backends import SubagentBackend, SubagentMcpServer, SubagentSessionContext, SubagentTurnResult
from .errors import SubagentNotConnectedError
from .models import SubagentJob, SubagentJobStatus
from .sandbox.decision import (
    REASON_NOT_CONFIGURED,
    REASON_RUN_PATHS_INVALID,
    ExecutionDecision,
    ExecutionMode,
    OpenShellSetting,
    decide_environment_failure,
    decide_execution,
)
from .sandbox.errors import SandboxCleanupError, SandboxEnvironmentError, SandboxRunPathsError
from .sandbox.openshell import EXECUTABLE, OpenShellCli
from .sandbox.run import SandboxRun
from .sandbox.settings import SandboxLaunch, SandboxSettings
from .sandbox.status import ExecutionStatus

ARENA_TOKEN_HEADER = "X-Arena-Token"
"""HTTP header that carries an isolated run's Arena MCP credential."""

_REDACTED = "[redacted]"


def _status_reason(reason: str) -> str:
    """Return the sentence the Dashboard shows for an environment reason code."""
    return f"The OpenShell sandbox could not be used ({reason})."
_REFUSAL_HINT = "Set openshell to auto or false to run this agent on the host."
_RESUME_FALLBACK_NOTICE = "The previous session could not be resumed; replaying the bounded history."
_CLEANUP_FAILURE = (
    "The {subagent} run ended, but OpenShell did not confirm that its sandbox was deleted; "
    "it may still be running."
)
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SessionOpened:
    """Record the thread a run works in and, after a resume, the history that thread still lacks."""

    thread_id: str
    messages: list[ConversationMessage] | None = None


@dataclass(frozen=True, slots=True)
class ProcessExited:
    """Record the exit code of the process an evaluation run launched."""

    return_code: int


@dataclass(frozen=True, slots=True)
class SubmissionStarted:
    """Record that backend submission may have created external work."""


@dataclass(frozen=True, slots=True)
class BackendObserved:
    """Record a job ending outside a finished turn: a stop, a backend failure, or a restart."""

    status: SubagentJobStatus
    response: str | None = None


@dataclass(frozen=True, slots=True)
class JobFinished:
    """Record a completed backend turn."""

    result: SubagentTurnResult


@dataclass(frozen=True, slots=True)
class PermissionStateChanged:
    """Record whether a running job is waiting for a user permission choice."""

    waiting: bool


@dataclass(frozen=True, slots=True)
class ExecutionRecorded:
    """Record the sandbox identity and cleanup state of a sandboxed run in its launch metadata."""

    execution: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class RunNotice:
    """Record a run-level notice in the run's activity, such as a fallback to the host."""

    message: str


SubagentLifecycleUpdate: TypeAlias = (
    SessionOpened
    | ProcessExited
    | SubmissionStarted
    | BackendObserved
    | JobFinished
    | PermissionStateChanged
    | ExecutionRecorded
    | RunNotice
)
GetSubagentJob: TypeAlias = Callable[[str], SubagentJob]
ListExperimentJobs: TypeAlias = Callable[[str], list[SubagentJob]]
UpdateSubagentLifecycle: TypeAlias = Callable[[str, SubagentLifecycleUpdate], SubagentJob]
BuildSandboxedBackend: TypeAlias = Callable[[SandboxLaunch], SubagentBackend]


class SubagentJobRunner:
    """Run subagent jobs through service-owned lifecycle callbacks.

    ``openshell`` and ``sandbox`` decide where a run executes. ``sandboxable``
    names the subagents that have an ACP backend; the others always run on the
    host. ``build_sandboxed_backend`` creates the per-run backend of a sandboxed run.
    """

    def __init__(
        self,
        *,
        get_job: GetSubagentJob,
        experiment_jobs: ListExperimentJobs,
        update_lifecycle: UpdateSubagentLifecycle,
        max_concurrent: int,
        workspace_root: Path,
        arena_mcp_urls: Mapping[str, str] | None = None,
        openshell: OpenShellSetting = False,
        sandbox: SandboxSettings | None = None,
        sandboxable: frozenset[str] = frozenset(),
        build_sandboxed_backend: BuildSandboxedBackend | None = None,
        status: ExecutionStatus | None = None,
    ) -> None:
        self._get_job: GetSubagentJob = get_job
        self._experiment_jobs: ListExperimentJobs = experiment_jobs
        self._update_lifecycle: UpdateSubagentLifecycle = update_lifecycle
        self._capacity: asyncio.Semaphore = asyncio.Semaphore(max_concurrent)
        self._workspace_root: Path = workspace_root.expanduser().resolve()
        self._arena_mcp_urls: dict[str, str] = dict(arena_mcp_urls or {})
        self._openshell: OpenShellSetting = openshell
        self._sandbox: SandboxSettings | None = sandbox
        self._sandboxable: frozenset[str] = sandboxable
        self._build_sandboxed_backend: BuildSandboxedBackend | None = build_sandboxed_backend
        # What the Dashboard shows about where runs execute; each fallback, refusal, and sandboxed start updates it.
        self._status: ExecutionStatus = status or ExecutionStatus(openshell=openshell, ready=False)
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
        """Decide where a job runs, run it, and record how it ended.

        Capacity covers the whole run. A cancelled run, whether stopped or
        shut down, releases its session and records nothing: a stop records
        the run's end itself, and the next startup interrupts a run that
        shutdown cut off.
        """
        async with self._capacity:
            job = self._get_job(run_id)
            outcome = await self._execute(job, backend)
            _ = self._update_lifecycle(run_id, outcome)

    async def _execute(self, job: SubagentJob, backend: SubagentBackend) -> JobFinished | BackendObserved:
        """Run the job in the sandbox its decision names, or on the host, and return how it ended."""
        decision = self._decide(job)
        if decision.mode is ExecutionMode.REFUSED:
            return self._refuse(job, decision.reason)
        if decision.mode is ExecutionMode.SANDBOX:
            try:
                return await self._run_sandboxed(job)
            except SandboxRunPathsError:
                return self._refuse(job, REASON_RUN_PATHS_INVALID)
            except SandboxEnvironmentError as exc:
                # The sandbox is already gone here, so a fallback never runs beside it.
                decision = decide_environment_failure(self._openshell, exc.reason)
                if decision.mode is ExecutionMode.REFUSED:
                    return self._refuse(job, exc.reason)
                self._record_fallback(job, exc.reason)
            except Exception as exc:
                # An unexpected failure still ends the run; leaving it unended would strand its stage.
                _LOGGER.exception("Subagent job %s failed in its sandbox.", job.run_id)
                failure = f"The {job.subagent} session could not start: {exc}"
                return BackendObserved(SubagentJobStatus.FAIL, response=failure)
        if decision.reason == REASON_NOT_CONFIGURED:
            _LOGGER.debug("Subagent job %s runs on the host: no sandbox image is configured.", job.run_id)
        if decision.fallback:
            self._fall_back(job, decision.reason)
        try:
            return await self._open_and_invoke(job, backend, sandbox=None)
        finally:
            if job.session.isolated:
                await self._release(self._get_job(job.run_id), backend)

    def _decide(self, job: SubagentJob) -> ExecutionDecision:
        """Return where a job runs, from the setting, the CLI on PATH, and the subagent's sandbox settings."""
        configured = self._sandbox is not None and self._sandbox.image is not None
        complete = self._sandbox is not None and self._sandbox.complete_for(job.subagent)
        return decide_execution(
            self._openshell,
            cli_available=shutil.which(EXECUTABLE) is not None,
            sandbox_configured=configured,
            sandbox_complete=complete,
            sandboxable=job.subagent in self._sandboxable,
        )

    def _refuse(self, job: SubagentJob, reason: str) -> BackendObserved:
        """Fail a run that the sandbox setting refuses; the stage blocks with this first line."""
        _LOGGER.warning("Subagent job %s refused: OpenShell sandbox unavailable (%s).", job.run_id, reason)
        self._status.note_refused(_status_reason(reason))
        message = (
            f"The {job.subagent} session could not start: OpenShell sandbox unavailable ({reason}): {_REFUSAL_HINT}"
        )
        return BackendObserved(SubagentJobStatus.FAIL, response=message)

    def _record_fallback(self, job: SubagentJob, reason: str) -> None:
        """Record that a sandboxed run ran on the host, keeping its sandbox name and cleanup state.

        Only a run that created a sandbox has an execution record to correct; a run
        that never reached a sandbox keeps its host job record unchanged.
        """
        self._status.note_fallback(_status_reason(reason))
        current = self._get_job(job.run_id).launch_metadata.get("execution")
        if isinstance(current, dict) and current.get("mode") == "sandbox":
            execution: dict[str, object] = {**current, "mode": "host", "fallback": reason}
            _ = self._update_lifecycle(job.run_id, ExecutionRecorded(execution))

    def _fall_back(self, job: SubagentJob, reason: str) -> None:
        """Log and record that a run executes on the host because its sandbox was unavailable."""
        _LOGGER.warning("Subagent job %s runs on the host: OpenShell sandbox unavailable (%s).", job.run_id, reason)
        self._status.note_fallback(_status_reason(reason))
        _ = self._update_lifecycle(
            job.run_id, RunNotice(f"Ran on the host: OpenShell sandbox unavailable ({reason})."),
        )

    async def _run_sandboxed(self, job: SubagentJob) -> JobFinished | BackendObserved:
        """Create the run's sandbox, run the job in it, and delete the sandbox before returning.

        Environment and path failures propagate after the sandbox is torn down,
        so the caller may fall back or refuse. A cleanup that is not verified
        fails the run and is never a fallback.
        """
        settings = self._sandbox
        if settings is None:
            raise RuntimeError("a sandboxed run needs sandbox settings")
        cli = OpenShellCli(gateway=settings.gateway)
        sandbox = SandboxRun(job=job, settings=settings, workspace_root=self._workspace_root, cli=cli)
        try:
            outcome = await self._invoke_sandboxed(job, sandbox)
        except (SandboxEnvironmentError, SandboxRunPathsError):
            # The sandbox must be gone before the caller falls back or refuses; a cleanup that fails never falls back.
            try:
                await self._end_sandbox(job, sandbox)
            except SandboxCleanupError:
                return BackendObserved(SubagentJobStatus.FAIL, response=_CLEANUP_FAILURE.format(subagent=job.subagent))
            raise
        except BaseException:
            # Cancellation: tear down shielded, then let the cancellation through.
            with suppress(SandboxCleanupError):
                await self._end_sandbox(job, sandbox)
            raise
        try:
            await self._end_sandbox(job, sandbox)
        except SandboxCleanupError:
            return BackendObserved(SubagentJobStatus.FAIL, response=_CLEANUP_FAILURE.format(subagent=job.subagent))
        return outcome

    async def _invoke_sandboxed(self, job: SubagentJob, sandbox: SandboxRun) -> JobFinished | BackendObserved:
        """Prepare, create, and start the run's agent in its sandbox, then run the job there."""
        sandbox.prepare()
        # Persist the sandbox name before creation, so a crash after this point still names the sandbox.
        _ = self._update_lifecycle(
            job.run_id, ExecutionRecorded({"mode": "sandbox", "sandbox": sandbox.name, "cleanup": "pending"}),
        )
        await sandbox.create()
        self._status.note_sandboxed()
        if self._build_sandboxed_backend is None:
            raise RuntimeError("a sandboxed run needs a backend factory")
        backend = self._build_sandboxed_backend(sandbox.launch())
        sandbox.backend = backend
        return await self._open_and_invoke(job, backend, sandbox=sandbox)

    async def _end_sandbox(self, job: SubagentJob, sandbox: SandboxRun) -> None:
        """Release the run's session, stop its agent, and delete its sandbox, shielded from cancellation."""
        await _shielded(self._teardown_sandbox(job, sandbox))

    async def _teardown_sandbox(self, job: SubagentJob, sandbox: SandboxRun) -> None:
        """Stop the run's agent and delete its sandbox; record the cleanup state and raise when it is not verified."""
        backend = sandbox.backend
        if backend is not None:
            if job.session.isolated:
                await self._release(self._get_job(job.run_id), backend)
            try:
                await backend.close()
            except Exception:
                _LOGGER.warning("Unable to close the agent of subagent job %s.", job.run_id, exc_info=True)
        try:
            await sandbox.delete()
        except SandboxCleanupError:
            _ = self._update_lifecycle(
                job.run_id, ExecutionRecorded({"mode": "sandbox", "sandbox": sandbox.name, "cleanup": "unverified"}),
            )
            _LOGGER.error(
                "Subagent job %s: sandbox %s was not confirmed deleted; it may still be running.",
                job.run_id, sandbox.name,
            )
            raise
        if sandbox.creation_started:
            _ = self._update_lifecycle(
                job.run_id, ExecutionRecorded({"mode": "sandbox", "sandbox": sandbox.name, "cleanup": "verified"}),
            )
        sandbox.remove_local()

    async def _open_and_invoke(
        self, job: SubagentJob, backend: SubagentBackend, *, sandbox: SandboxRun | None,
    ) -> JobFinished | BackendObserved:
        """Open the job's session and invoke its backend; a failure becomes the run's failed ending.

        In a sandbox, a session whose agent never initialized is an environment
        failure, raised for the caller to fall back or refuse.
        """
        try:
            await self._open_session(job, backend, sandbox)
        except Exception as exc:
            if sandbox is not None and isinstance(exc, SubagentNotConnectedError):
                raise SandboxEnvironmentError("sandbox-start-failed") from exc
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

    async def _open_session(self, job: SubagentJob, backend: SubagentBackend, sandbox: SandboxRun | None) -> None:
        """Open the session the job's turn runs in and record its thread.

        The job's stage decides how: an isolated job gets a fresh session in
        its own directory, and a read-only job runs in the agent's read-only
        mode. A resumable job continues its experiment's latest thread with only
        the history that thread has not received; when the agent replaces that
        thread, or the job starts its experiment's first thread, the session
        gets the whole history. A sandboxed developer resumes from its retained
        state only when that state holds files; otherwise it starts a new thread.
        """
        if job.session.isolated:
            await self._open_isolated_session(job, backend, sandbox)
            return
        read_only = job.session.read_only
        previous = self._latest_thread_run(job) if backend.resumable else None
        previous_thread = previous.thread_id if previous is not None else None
        if previous is None or previous_thread is None or (sandbox is not None and not sandbox.has_retained_session):
            await self._start_thread(job, backend, read_only)
            return
        if sandbox is not None:
            await self._resume_sandboxed_thread(job, backend, previous, previous_thread, read_only)
            return
        thread_id = await backend.resume(previous_thread, read_only=read_only)
        # A resumed thread holds the earlier conversation; a session that replaced it gets the whole history.
        messages = _new_messages_since(previous, job.messages) if thread_id == previous_thread else None
        _ = self._update_lifecycle(job.run_id, SessionOpened(thread_id, messages))

    async def _start_thread(self, job: SubagentJob, backend: SubagentBackend, read_only: bool) -> None:
        """Start a new thread for the job and record it."""

        def exited(return_code: int) -> None:
            _ = self._update_lifecycle(job.run_id, ProcessExited(return_code))

        thread_id = await backend.new(SubagentSessionContext(read_only=read_only, on_exit=exited))
        _ = self._update_lifecycle(job.run_id, SessionOpened(thread_id))

    async def _resume_sandboxed_thread(
        self,
        job: SubagentJob,
        backend: SubagentBackend,
        previous: SubagentJob,
        previous_thread: str,
        read_only: bool,
    ) -> None:
        """Resume a sandboxed developer's previous thread from its retained state, or start a replacement.

        A resume that fails does not fail the run. The run then records one notice
        and starts a new thread that receives the bounded history. A sandbox whose
        agent never initialized raises ``SubagentNotConnectedError``, which the caller
        treats as an environment failure.
        """
        try:
            thread_id: str | None = await backend.resume(previous_thread, read_only=read_only)
        except SubagentNotConnectedError:
            raise
        except Exception:
            _LOGGER.warning("Subagent job %s could not resume thread %s.", job.run_id, previous_thread, exc_info=True)
            thread_id = None
        if thread_id == previous_thread:
            messages = _new_messages_since(previous, job.messages)
            _ = self._update_lifecycle(job.run_id, SessionOpened(thread_id, messages))
            return
        if thread_id is None:
            thread_id = await backend.new(SubagentSessionContext(read_only=read_only))
        # A backend that could not load the thread may already have started a replacement; either way it is new.
        _ = self._update_lifecycle(job.run_id, SessionOpened(thread_id))
        _ = self._update_lifecycle(job.run_id, RunNotice(_RESUME_FALLBACK_NOTICE))

    def _latest_thread_run(self, job: SubagentJob) -> SubagentJob | None:
        """Return the experiment's latest earlier run of the job's subagent that had a thread."""
        runs = [
            other for other in self._experiment_jobs(str(job.launch_metadata["experiment_id"]))
            if other.subagent == job.subagent and other.thread_id is not None
        ]
        return max(runs, key=lambda other: other.created_at, default=None)

    async def _open_isolated_session(
        self, job: SubagentJob, backend: SubagentBackend, sandbox: SandboxRun | None,
    ) -> None:
        """Open a fresh session in the job's own directory, with the Arena MCP endpoint its stage names.

        The credential resolves before the session exists, because the agent
        connects to the injected server while Arena creates the session. A
        sandboxed run reaches the endpoint through the judge listener and works
        in its scratch directory. A failure is reported without the credential.
        """
        token: str | None = None
        servers: tuple[SubagentMcpServer, ...] = ()
        endpoint = job.session.arena_mcp
        if endpoint is not None:
            url: str | None
            if sandbox is not None:
                url = sandbox.endpoint_url(endpoint)
            else:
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

        cwd = Path(sandbox.workdir) if sandbox is not None else _create_session_dir(job.subagent, job.run_id)
        context = SubagentSessionContext(
            cwd=cwd,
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


async def _shielded(work: Coroutine[object, object, None]) -> None:
    """Run cleanup to completion even when the caller is cancelled, then re-raise the cancellation.

    A cleanup error that happens during cancellation is logged by the cleanup
    itself; the cancellation is what the caller sees.
    """
    task: asyncio.Task[None] = asyncio.ensure_future(work)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        _ = await asyncio.wait((task,))
        if not task.cancelled():
            _ = task.exception()
        raise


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
