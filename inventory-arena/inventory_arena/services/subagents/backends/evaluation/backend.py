# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a project script with experiment paths and capture its final response.

Each invocation owns a process group and a durable launch record. The script
owns input validation, hashing, output layout, and evaluation semantics. Stdout
becomes the final response on success. Stderr is retained in the execution log
and included in the response on a nonzero exit.
Submitted work is never replayed automatically after restart.
"""

from __future__ import annotations

import asyncio
import os
import re
import signal
import sys
from collections.abc import Awaitable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .....config import EvaluationConfig
from .....helpers import resolve_project_path
from ...errors import SubagentOperationNotSupported
from ...models import SubagentActivityKind, SubagentJob, SubagentJobStatus
from ..protocol import (
    SubagentActivitySink,
    SubagentActivityUpdate,
    SubagentReconciliation,
    SubagentReconciliationAction,
    SubagentSessionContext,
    SubagentStatus,
    SubagentSteeringCapability,
    SubagentSteeringResult,
    SubagentTurnResult,
)
from .contract import EvaluationRequest

_SHUTDOWN_TIMEOUT_SECONDS = 2.0
_NO_STEERING_REASON = "The process evaluator has no ACP session and cannot accept live steering."
_THREAD_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_TaskResult = TypeVar("_TaskResult")


class _ProcessIdentity(BaseModel):
    """Identify one Linux process independently of PID reuse and reboot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pid: int = Field(gt=0)
    boot_id: str
    start_ticks: int = Field(ge=0)


class _ProcessRecord(BaseModel):
    """Persist launch ownership before recording a process or its exit code."""

    model_config = ConfigDict(extra="forbid")

    request: EvaluationRequest
    phase: Literal["launching", "running", "exited", "cancelled", "failed"] = "launching"
    identity: _ProcessIdentity | None = None
    return_code: int | None = None


@dataclass(slots=True)
class EvaluationProcessBackend:
    """Run one project evaluation request through its configured command."""

    name: str = field(default="evaluator", init=False)
    description: str = field(
        default="Run the configured evaluation runner as a managed process.",
        init=False,
    )
    config: EvaluationConfig = field(default_factory=EvaluationConfig)
    _runner: tuple[str, ...] = field(init=False)
    _workspace_root: Path = field(default_factory=Path.cwd)
    _activity_sink: SubagentActivitySink | None = None
    _known_threads: set[str] = field(default_factory=set)
    _active_threads: set[str] = field(default_factory=set)
    _cancelled_threads: set[str] = field(default_factory=set)
    _processes: dict[str, asyncio.subprocess.Process] = field(default_factory=dict)
    _locks: dict[str, asyncio.Lock] = field(default_factory=dict)
    _results: dict[str, SubagentTurnResult] = field(default_factory=dict)
    _closed: bool = False

    def __post_init__(self) -> None:
        """Snapshot runner arguments for this backend's lifetime."""
        self._runner = tuple(self.config.runner)

    @property
    def type(self) -> Literal["process"]:
        """Identify deterministic subprocess execution in service status."""
        return "process"

    @property
    def resumable(self) -> bool:
        """Reject conversation continuation for a single command execution."""
        return False

    @property
    def response_cache(self) -> None:
        """Keep evaluator artifacts in their explicit project locations."""
        return None

    def prepare_request(self, run_dir_path: Path, src_dir_path: Path) -> EvaluationRequest:
        """Snapshot execution paths without inspecting the project's inputs."""
        # Preserve directory aliases so the script can apply its own path rules.
        run_dir = Path(os.path.abspath(self._workspace_root / run_dir_path)).relative_to(self._workspace_root)
        src_dir = Path(os.path.abspath(self._workspace_root / src_dir_path)).relative_to(self._workspace_root)
        request_id = str(uuid4())
        request = EvaluationRequest(
            request_id=request_id,
            run_dir_path=run_dir,
            src_dir_path=src_dir,
            runner=list(self._runner),
            log_path=run_dir / f"evaluation-{request_id}.log",
        )
        self._validate_request(request)
        return request

    async def new(self, context: SubagentSessionContext | None = None) -> str:
        """Allocate an evaluation thread without launching external work.

        The command always runs from the project root, so session context does not apply.
        """
        del context
        if self._closed:
            raise RuntimeError("Evaluation backend is closed.")
        thread_id = f"evaluation-{uuid4()}"
        self._known_threads.add(thread_id)
        return thread_id

    async def resume(self, thread_id: str) -> str:
        """Reject continuation because evaluator commands run exactly once."""
        raise SubagentOperationNotSupported(f"Evaluation thread {thread_id} cannot be resumed.")

    async def release(self, thread_id: str) -> None:
        """Keep evaluation records; a process thread has no session to release."""
        del thread_id

    def steering_capability(self, thread_id: str) -> SubagentSteeringCapability:
        """Report that evaluation commands cannot be steered."""
        del thread_id
        return SubagentSteeringCapability(supported=False, reason=_NO_STEERING_REASON)

    async def steer(self, thread_id: str, text: str) -> SubagentSteeringResult:
        """Reject steering because evaluation has no agent session."""
        del text
        raise SubagentOperationNotSupported(f"Evaluation thread {thread_id} cannot be steered. {_NO_STEERING_REASON}")

    async def invoke(self, job: SubagentJob) -> SubagentTurnResult:
        """Execute the saved process request; conversation history is unused."""
        if job.thread_id is None:
            raise ValueError(f"Subagent job {job.run_id} has no thread ID.")
        return await self.prompt(job.thread_id, job.prompt)

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Validate and execute a JSON request as a managed process group."""
        request = EvaluationRequest.model_validate_json(message)
        self._validate_request(request)
        state_path = self._state_path(thread_id)
        if self._closed:
            raise RuntimeError("Evaluation backend is closed.")
        if thread_id in self._active_threads or state_path.exists():
            raise ValueError(f"Evaluation thread {thread_id} has already been submitted.")

        self._known_threads.add(thread_id)
        self._active_threads.add(thread_id)
        record = _ProcessRecord(request=request)
        try:
            async with self._lock(thread_id):
                # Persist intent before spawning so restart recovery can detect
                # an attempted launch even if the process ID was never saved.
                self._write_record(thread_id, record)
                if thread_id in self._cancelled_threads or self._closed:
                    return self._cancelled_result(thread_id, record)
                await self._launch(thread_id, record)
            self._emit(thread_id, "Evaluation command started")
            return_code = await self._processes[thread_id].wait()
            record.return_code = return_code
            if thread_id in self._cancelled_threads:
                return self._cancelled_result(thread_id, record)
            record.phase = "exited"
            # Save the exit code before publishing stdout as the final message.
            # Recovery can finish this handoff without executing the script twice.
            self._write_record(thread_id, record)
            result = self._completed_result(thread_id, record)
            self._results[thread_id] = result
            self._emit(thread_id, "Evaluation completed" if result.state == "completed" else "Evaluation failed")
            return result
        except asyncio.CancelledError:
            # Persist cancellation before cleanup can yield to another task.
            self._cancelled_threads.add(thread_id)
            self._cancelled_result(thread_id, record)
            raise
        except Exception as error:
            record.phase = "failed"
            self._write_record(thread_id, record)
            result = SubagentTurnResult(
                thread_id=thread_id,
                state="failed",
                output=f"Evaluation command failed: {error}. Log: {request.log_path.as_posix()}",
            )
            self._results[thread_id] = result
            return result
        finally:
            process = self._processes.get(thread_id)
            try:
                if process is not None:
                    # A finished script may leave children behind. Keep ownership
                    # until its entire process group has been cleaned up.
                    cleanup = asyncio.create_task(_stop_process_group(process, record.identity))
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        self._cancelled_threads.add(thread_id)
                        self._cancelled_result(thread_id, record)
                        await _await_cleanup(cleanup)
                        raise
            finally:
                self._processes.pop(thread_id, None)
                self._active_threads.discard(thread_id)

    async def reconcile(self, job: SubagentJob) -> SubagentReconciliation:
        """Clean up proven orphan processes and never replay submitted work."""
        try:
            has_record = job.thread_id is not None and self._state_path(job.thread_id).exists()
        except ValueError:
            has_record = True
        # Only work with no evidence of submission is safe to launch again.
        if job.status is SubagentJobStatus.PENDING and not job.submission_started and not has_record:
            return SubagentReconciliation(
                action=SubagentReconciliationAction.REDISPATCH,
                reason="Evaluation command submission had not started; dispatch is safe.",
                thread_id=job.thread_id,
            )
        reason = "Evaluation command was interrupted after submission and will not be replayed automatically."
        if job.thread_id is not None:
            try:
                # Match the durable sidecar to this job before trusting its PID
                # or saved exit code. The script's input files are irrelevant here.
                record = self._read_record(job.thread_id)
                expected = EvaluationRequest.model_validate_json(job.prompt)
                if record.request != expected:
                    raise ValueError("Saved process request does not match the managed job.")
            except (OSError, ValueError) as error:
                reason += f" Process ownership could not be verified: {error}"
            else:
                # Signal an orphan only when its saved process identity still
                # matches; a reused PID must never receive another job's signal.
                cleanup_detail = await _stop_orphan_group(record.identity) if record.identity is not None else None
                if cleanup_detail is not None:
                    reason += f" {cleanup_detail}"
                if record.phase == "exited":
                    # A recorded zero exit and captured stdout can complete the
                    # service handoff without rerunning any project code.
                    result = self._completed_result(job.thread_id, record)
                    if result.state == "completed":
                        # Keep recovery notices in the reason, leaving the
                        # script's final response intact (it may be JSON).
                        self._results[job.thread_id] = result
                        return SubagentReconciliation(
                            action=SubagentReconciliationAction.COMPLETE,
                            reason=(
                                "Evaluation process exited successfully; its captured response was recovered."
                                + (f" {cleanup_detail}" if cleanup_detail is not None else "")
                            ),
                            thread_id=job.thread_id,
                            result=result,
                        )
                if record.phase == "launching" or (record.phase == "running" and record.identity is None):
                    reason += " Launch ownership is unavailable; any surviving process requires manual cleanup."
                # Preserve an interrupted attempt for review and a fresh dispatch.
                record.phase = "cancelled"
                self._write_record(job.thread_id, record)
        return SubagentReconciliation(
            action=SubagentReconciliationAction.INTERRUPT,
            reason=reason,
            thread_id=job.thread_id,
        )

    async def job_status(self, thread_id: str) -> SubagentJobStatus:
        """Return the local command state maintained for a managed thread."""
        if thread_id in self._active_threads:
            return SubagentJobStatus.RUNNING
        if result := self._results.get(thread_id):
            return {
                "completed": SubagentJobStatus.DONE,
                "cancelled": SubagentJobStatus.CANCELLED,
                "failed": SubagentJobStatus.FAIL,
            }[result.state]
        return SubagentJobStatus.PENDING if thread_id in self._known_threads else SubagentJobStatus.FAIL

    def active_remote_job_id(self, thread_id: str) -> None:
        """Return no remote identifier for a local process."""
        return None

    def restore_active_job(self, thread_id: str, remote_job_id: str) -> None:
        """Reject restoration because local evaluator processes are not resumable."""
        raise SubagentOperationNotSupported(f"Cannot restore evaluation process {remote_job_id} for {thread_id}.")

    async def remote_job_status(self, remote_job_id: str) -> SubagentJobStatus:
        """Reject remote polling for a local evaluator command."""
        raise SubagentOperationNotSupported(f"Evaluation process {remote_job_id} has no remote job.")

    async def remote_job_result(self, thread_id: str, remote_job_id: str) -> SubagentTurnResult:
        """Reject remote result retrieval for a local evaluator command."""
        raise SubagentOperationNotSupported(f"Evaluation process {remote_job_id} for {thread_id} has no remote job.")

    async def cancel_remote_job(self, remote_job_id: str) -> None:
        """Reject remote cancellation for a local evaluator command."""
        raise SubagentOperationNotSupported(f"Evaluation process {remote_job_id} has no remote job.")

    async def stop(self, thread_id: str) -> None:
        """Cancel a thread, including one whose subprocess launch is pending."""
        self._state_path(thread_id)
        self._cancelled_threads.add(thread_id)
        async with self._lock(thread_id):
            process = self._processes.get(thread_id)
            if process is None:
                return
            record = self._read_record(thread_id)
            self._cancelled_result(thread_id, record)
            await _stop_process_group(process, record.identity)

    async def resolve_permission(self, thread_id: str, permission_id: str, option_id: str) -> None:
        """Reject interactive permissions because evaluation has no agent."""
        raise SubagentOperationNotSupported(
            f"Evaluation thread {thread_id} has no permission request {permission_id} for {option_id}."
        )

    async def close(self) -> None:
        """Prevent new launches and stop every owned evaluation process group."""
        self._closed = True
        await asyncio.gather(*(self.stop(thread_id) for thread_id in tuple(self._active_threads)))

    def status(self) -> SubagentStatus:
        """Report command execution without synthesizing agent activity."""
        active = sorted(self._active_threads)
        return SubagentStatus(
            name=self.name,
            type=self.type,
            state="closed" if self._closed else "running" if active else "idle",
            active_thread_id=active[0] if active else None,
            detail=f"{len(active)} evaluation command(s) running" if active else None,
        )

    def set_workspace_root(self, workspace_root: Path) -> None:
        """Set the project boundary for evaluator commands and artifacts."""
        if self._active_threads:
            raise RuntimeError("Cannot change the evaluation workspace while commands are running.")
        self._workspace_root = workspace_root.expanduser().resolve()

    def set_activity_sink(self, sink: SubagentActivitySink | None) -> None:
        """Set the optional callback for command start and completion events."""
        self._activity_sink = sink

    def _validate_request(self, request: EvaluationRequest) -> None:
        """Keep execution paths and captured output inside the project."""
        for path in (request.run_dir_path, request.src_dir_path, request.log_path, request.response_path):
            resolve_project_path(self._workspace_root, path)

    async def _launch(self, thread_id: str, record: _ProcessRecord) -> None:
        """Launch under the thread lock and retain ownership during cancellation."""
        request = record.request
        run_directory = Path(os.path.abspath(self._workspace_root / request.run_dir_path))
        src_directory = Path(os.path.abspath(self._workspace_root / request.src_dir_path))
        argv = [*request.runner, str(run_directory), str(src_directory)]
        environment = {
            **os.environ,
            "ARENA_RUN_DIR": str(run_directory),
            "ARENA_SRC_DIR": str(src_directory),
            "ARENA_EVALUATION_REQUEST_ID": request.request_id,
        }
        log_path = resolve_project_path(self._workspace_root, request.log_path)
        response_path = resolve_project_path(self._workspace_root, request.response_path)
        if log_path.exists() or response_path.exists():
            raise FileExistsError("Process log or response already exists.")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("xb") as log_file, response_path.open("xb") as response_file:
            launch = asyncio.create_task(
                asyncio.create_subprocess_exec(
                    *argv,
                    cwd=self._workspace_root,
                    env=environment,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=response_file,
                    stderr=log_file,
                    start_new_session=True,
                )
            )
            try:
                process = await asyncio.shield(launch)
            except asyncio.CancelledError:
                # The OS may already have created the process. Obtain its handle
                # before propagating cancellation so the caller can stop it.
                self._cancelled_threads.add(thread_id)
                self._cancelled_result(thread_id, record)
                process = await _await_cleanup(launch)
                self._processes[thread_id] = process
                record.identity = _process_identity(process.pid)
                raise
        self._processes[thread_id] = process
        record.identity = _process_identity(process.pid)
        record.phase = "running"
        self._write_record(thread_id, record)

    def _completed_result(self, thread_id: str, record: _ProcessRecord) -> SubagentTurnResult:
        """Return stdout on success, or the exit code and captured stderr on failure."""
        request = record.request
        if record.return_code != 0:
            output = f"Evaluation command exited with code {record.return_code}. Log: {request.log_path.as_posix()}."
            try:
                stderr = resolve_project_path(self._workspace_root, request.log_path).read_text(
                    encoding="utf-8", errors="replace",
                )
            except OSError as error:
                output += f"\n\nCannot read process stderr: {error}"
            else:
                output += f"\n\n{stderr.strip() or 'No stderr output was captured.'}"
            return SubagentTurnResult(
                thread_id=thread_id,
                state="failed",
                output=output,
            )
        response_path = resolve_project_path(self._workspace_root, request.response_path)
        try:
            output = response_path.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            return SubagentTurnResult(
                thread_id=thread_id, state="failed", output=f"Cannot read process response: {error}",
            )
        return SubagentTurnResult(
            thread_id=thread_id,
            state="completed",
            output=output,
        )

    def _cancelled_result(self, thread_id: str, record: _ProcessRecord) -> SubagentTurnResult:
        """Persist cancellation before any asynchronous process cleanup."""
        record.phase = "cancelled"
        self._write_record(thread_id, record)
        result = SubagentTurnResult(
            thread_id=thread_id,
            state="cancelled",
            output=f"Evaluation command was cancelled. Log: {record.request.log_path.as_posix()}.",
        )
        self._results[thread_id] = result
        return result

    def _state_path(self, thread_id: str) -> Path:
        """Resolve a traversal-safe per-thread process ownership record."""
        if not _THREAD_ID_PATTERN.fullmatch(thread_id):
            raise ValueError("Invalid evaluation thread ID.")
        relative = Path(".arena/evaluation-processes") / thread_id / "state.json"
        return resolve_project_path(self._workspace_root, relative)

    def _write_record(self, thread_id: str, record: _ProcessRecord) -> None:
        """Atomically publish a complete process record before continuing."""
        path = self._state_path(thread_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(record.model_dump_json(indent=2))
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def _read_record(self, thread_id: str) -> _ProcessRecord:
        """Read ownership without letting changed inputs prevent process cleanup.

        Only the contained sidecar path is accessed here. Cleanup verifies the
        saved process identity before sending a signal.
        """
        return _ProcessRecord.model_validate_json(self._state_path(thread_id).read_text(encoding="utf-8"))

    def _lock(self, thread_id: str) -> asyncio.Lock:
        """Serialize launch and cancellation for one managed thread."""
        return self._locks.setdefault(thread_id, asyncio.Lock())

    def _emit(self, thread_id: str, message: str) -> None:
        """Publish simple command progress through the common activity sink."""
        if self._activity_sink is not None:
            self._activity_sink(thread_id, SubagentActivityUpdate(kind=SubagentActivityKind.PROGRESS, message=message))


def _process_identity(pid: int) -> _ProcessIdentity | None:
    """Read Linux process birth information when restart-safe identity exists."""
    if sys.platform != "linux":
        return None
    try:
        fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", maxsplit=1)[1].split()
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
        if int(fields[2]) != pid:
            return None
        return _ProcessIdentity(pid=pid, boot_id=boot_id, start_ticks=int(fields[19]))
    except (OSError, ValueError, IndexError):
        return None


def _group_exists(process_group: int) -> bool:
    """Check whether a process group still has members."""
    try:
        os.killpg(process_group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


async def _await_cleanup(awaitable: Awaitable[_TaskResult]) -> _TaskResult:
    """Finish ownership or cleanup work even if cancellation is requested again."""
    task = asyncio.ensure_future(awaitable)
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled():
                raise


async def _terminate_group(process_group: int) -> None:
    """Terminate a known process group and escalate after a bounded grace period."""
    try:
        os.killpg(process_group, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = asyncio.get_running_loop().time() + _SHUTDOWN_TIMEOUT_SECONDS
    while _group_exists(process_group) and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.05)
    if _group_exists(process_group):
        with suppress(ProcessLookupError):
            os.killpg(process_group, signal.SIGKILL)


async def _stop_process_group(process: asyncio.subprocess.Process, identity: _ProcessIdentity | None) -> None:
    """Stop an owned group, including children left after its leader exits."""
    if os.name == "posix":
        current = _process_identity(process.pid)
        if current is None or identity is None or current == identity:
            await _terminate_group(process.pid)
    elif process.returncode is None:
        process.terminate()
    if process.returncode is None:
        try:
            await asyncio.wait_for(process.wait(), timeout=_SHUTDOWN_TIMEOUT_SECONDS)
        except TimeoutError:
            process.kill()
            await process.wait()


async def _stop_orphan_group(identity: _ProcessIdentity) -> str | None:
    """Signal a saved process only when boot, start time, and group still match."""
    if sys.platform == "linux" and _process_identity(identity.pid) == identity:
        try:
            await _terminate_group(identity.pid)
        except PermissionError:
            return "The owned evaluation process group could not be stopped; manual cleanup is required."
        else:
            return None
    if os.name != "posix" or _group_exists(identity.pid):
        return (
            "Saved process identity cannot be verified; no signal was sent. "
            "Any surviving process group requires manual cleanup."
        )
    return None
