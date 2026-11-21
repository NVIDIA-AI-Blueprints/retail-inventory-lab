# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute a project evaluation runner as a managed process.

Each thread owns one process group and a small durable launch record. Submitted
work is never replayed automatically after restart. A matching successful
receipt is accepted only when the record also contains exit code zero. Configured
runners receive the fixed experiment run directory, with attempt provenance in
their environment. Arena passes arguments directly without an agent. Persisted
legacy requests retain their original request/output argument contract.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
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
from ...models import SubagentActivityKind, SubagentJob, SubagentJobStatus
from ..preparation import ExperimentTaskContext, PreparedExperimentTask
from ..protocol import (
    SubagentActivitySink,
    SubagentActivityUpdate,
    SubagentOperationNotSupported,
    SubagentReconciliation,
    SubagentReconciliationAction,
    SubagentStatus,
    SubagentTurnResult,
)
from .contract import (
    EvaluationRequest,
    evaluation_input_hashes,
    validate_evaluation_paths,
    validate_evaluation_result,
    validate_policy_bundle,
)

_SHUTDOWN_TIMEOUT_SECONDS = 2.0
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

    def prepare_experiment_task(
        self,
        context: ExperimentTaskContext,
        *,
        prompt: str | None = None,
        thread_id: str | None = None,
    ) -> PreparedExperimentTask:
        """Bind a fresh evaluation attempt to its candidate and project runner.

        Preparation hashes the current inputs and reserves their receipt paths
        in the returned record updates. It neither writes files nor launches a
        process; the experiment service persists the attempt before dispatch.
        """
        if prompt is not None or thread_id is not None:
            raise ValueError("Evaluator dispatch does not accept a prompt or thread_id.")
        if context.run_dir_path is None or context.report_md_path is None:
            raise ValueError("Experiment must have run and report paths before evaluation.")
        evaluation_path = Path("evaluation")
        if not resolve_project_path(self._workspace_root, evaluation_path).is_dir():
            raise ValueError("Project evaluation directory is missing; initialize evaluation/ before dispatch.")

        # Inspect stored path ancestors before resolution can conceal a link.
        raw_bundle = context.run_dir_path / "policy-bundle"
        if not (self._workspace_root / raw_bundle).is_dir():
            raise ValueError(
                f"Final policy bundle is missing: {raw_bundle}. Complete development before evaluation."
            )
        validate_policy_bundle(self._workspace_root, raw_bundle)
        run_dir = resolve_project_path(self._workspace_root, context.run_dir_path).relative_to(self._workspace_root)
        bundle_path = run_dir / "policy-bundle"
        declared_inputs = {"policy_bundle": bundle_path}
        request_id = str(uuid4())
        result_path = resolve_project_path(
            self._workspace_root, bundle_path / "eval" / request_id / "evaluation.json",
        ).relative_to(self._workspace_root)
        spec = EvaluationRequest(
            request_id=request_id,
            run_dir_path=run_dir,
            evaluation_path=evaluation_path,
            inputs=declared_inputs,
            input_hashes=evaluation_input_hashes(
                self._workspace_root, evaluation_path, declared_inputs, run_dir_path=run_dir,
            ),
            runner=list(self._runner),
            result_path=result_path,
            log_path=run_dir / f"evaluation-{request_id}.log",
        )
        self._validate_request(spec)
        return PreparedExperimentTask(
            task=spec.model_dump_json(),
            launch_metadata={
                "evaluation_request_id": spec.request_id,
                "evaluation_result_path": spec.result_path.as_posix(),
                "evaluation_log_path": spec.log_path.as_posix(),
            },
            record_updates={"evaluation": spec.model_dump(mode="json"), "metrics": {}},
        )

    async def new(self) -> str:
        """Allocate an evaluation thread without launching external work."""
        if self._closed:
            raise RuntimeError("Evaluation backend is closed.")
        thread_id = f"evaluation-{uuid4()}"
        self._known_threads.add(thread_id)
        return thread_id

    async def resume(self, thread_id: str) -> str:
        """Reject continuation because evaluator commands run exactly once."""
        raise SubagentOperationNotSupported(f"Evaluation thread {thread_id} cannot be resumed.")

    async def prompt(self, thread_id: str, message: str) -> SubagentTurnResult:
        """Validate and execute a JSON request as a managed process group."""
        request = EvaluationRequest.model_validate_json(message)
        self._validate_request(request)
        actual_hashes = evaluation_input_hashes(
            self._workspace_root, request.evaluation_path, request.inputs, run_dir_path=request.run_dir_path,
        )
        if actual_hashes != request.input_hashes:
            raise ValueError("Evaluation inputs changed before the runner was launched.")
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
        if job.status is SubagentJobStatus.PENDING and not job.submission_started and not has_record:
            return SubagentReconciliation(
                action=SubagentReconciliationAction.REDISPATCH,
                reason="Evaluation command submission had not started; dispatch is safe.",
                thread_id=job.thread_id,
            )
        reason = "Evaluation command was interrupted after submission and will not be replayed automatically."
        if job.thread_id is not None:
            try:
                record = self._read_record(job.thread_id)
                expected = EvaluationRequest.model_validate_json(job.prompt)
                if record.request != expected:
                    raise ValueError("Saved process request does not match the managed job.")
            except (OSError, ValueError) as error:
                reason += f" Process ownership could not be verified: {error}"
            else:
                cleanup_detail = await _stop_orphan_group(record.identity) if record.identity is not None else None
                if cleanup_detail is not None:
                    reason += f" {cleanup_detail}"
                if record.phase == "exited":
                    result = self._completed_result(job.thread_id, record)
                    if result.state == "completed":
                        if cleanup_detail is not None:
                            result = SubagentTurnResult(
                                thread_id=result.thread_id,
                                state=result.state,
                                output=f"{result.output} {cleanup_detail}",
                            )
                        self._results[job.thread_id] = result
                        return SubagentReconciliation(
                            action=SubagentReconciliationAction.COMPLETE,
                            reason=(
                                "Evaluation exited successfully and published its matching complete receipt."
                                + (f" {cleanup_detail}" if cleanup_detail is not None else "")
                            ),
                            thread_id=job.thread_id,
                            result=result,
                        )
                if record.phase == "launching" or (record.phase == "running" and record.identity is None):
                    reason += " Launch ownership is unavailable; any surviving process requires manual cleanup."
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
        """Validate fixed handoff ownership or the persisted legacy boundary."""
        validate_evaluation_paths(self._workspace_root, request)
        output = resolve_project_path(self._workspace_root, request.result_path.parent)
        result_path = resolve_project_path(self._workspace_root, request.result_path)
        log_path = resolve_project_path(self._workspace_root, request.log_path)
        if result_path.name != "evaluation.json":
            raise ValueError("Evaluation result_path must name evaluation.json.")
        if not result_path.is_relative_to(output):
            raise ValueError("Evaluation result must remain inside its output directory.")
        artifacts = [output, log_path]
        if request.run_dir_path is None:
            artifacts.append(resolve_project_path(self._workspace_root, request.request_path))
        elif not resolve_project_path(self._workspace_root, request.run_dir_path).is_dir():
            raise ValueError("Evaluation run directory must already exist.")
        for index, artifact in enumerate(artifacts):
            for other in artifacts[index + 1 :]:
                if artifact.is_relative_to(other) or other.is_relative_to(artifact):
                    raise ValueError("Evaluation output, log, and legacy request artifacts must have separate paths.")
        for name, path in [("evaluation", request.evaluation_path), *request.inputs.items()]:
            source = resolve_project_path(self._workspace_root, path)
            # New receipts intentionally live below policy-bundle/eval. Its
            # exact ownership is checked above and that subtree is not hashed.
            checked = [log_path] if request.run_dir_path is not None and name == "policy_bundle" else artifacts
            if any(source.is_relative_to(artifact) or artifact.is_relative_to(source) for artifact in checked):
                raise ValueError("Evaluation inputs must be separate from output, log, and request artifacts.")

    async def _launch(self, thread_id: str, record: _ProcessRecord) -> None:
        """Launch under the thread lock and retain ownership during cancellation."""
        request = record.request
        output = resolve_project_path(self._workspace_root, request.result_path.parent)
        if output.exists():
            raise FileExistsError(f"Evaluation output directory already exists: {output}")
        environment = None
        if request.run_dir_path is None:
            # Requests persisted before the fixed handoff keep their launch
            # contract so recovery never silently changes an old attempt.
            request_path = resolve_project_path(self._workspace_root, request.request_path)
            request_path.parent.mkdir(parents=True, exist_ok=True)
            with request_path.open("x", encoding="utf-8") as request_file:
                request_file.write(request.model_dump_json(indent=2) + "\n")
            argv = [*request.runner, str(request_path), str(output)]
        else:
            run_directory = resolve_project_path(self._workspace_root, request.run_dir_path)
            argv = [*request.runner, str(run_directory)]
            canonical_hashes = json.dumps(request.input_hashes, sort_keys=True, separators=(",", ":"))
            environment = {
                **os.environ,
                "ARENA_EVALUATION_REQUEST_ID": request.request_id,
                "ARENA_EVALUATION_INPUT_DIGEST": hashlib.sha256(canonical_hashes.encode("utf-8")).hexdigest(),
                "ARENA_EVALUATION_OUTPUT_DIR": str(output),
            }
        log_path = resolve_project_path(self._workspace_root, request.log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("xb") as log_file:
            launch = asyncio.create_task(
                asyncio.create_subprocess_exec(
                    *argv,
                    cwd=self._workspace_root,
                    env=environment,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=asyncio.subprocess.STDOUT,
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
        """Require both a successful process exit and a matching complete receipt."""
        request = record.request
        artifacts = f"Receipt: {request.result_path.as_posix()}. Log: {request.log_path.as_posix()}."
        if record.return_code != 0:
            return SubagentTurnResult(
                thread_id=thread_id,
                state="failed",
                output=f"Evaluation command exited with code {record.return_code}. {artifacts}",
            )
        try:
            validate_evaluation_result(self._workspace_root, request)
        except (OSError, ValueError) as error:
            return SubagentTurnResult(
                thread_id=thread_id,
                state="failed",
                output=f"Evaluation did not produce a valid complete receipt: {error}. {artifacts}",
            )
        return SubagentTurnResult(thread_id=thread_id, state="completed", output=f"Evaluation completed. {artifacts}")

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

        Only the contained sidecar path is accessed here. Launch and result
        validation enforce request paths separately; cleanup verifies the saved
        process identity before sending a signal.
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
