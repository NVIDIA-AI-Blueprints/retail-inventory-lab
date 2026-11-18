# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise explicit evaluator execution and subprocess ownership boundaries."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import inventory_arena.services.subagents.backends.evaluation as evaluation_module
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessBackend, EvaluationProcessRequest
from inventory_arena.services.subagents.backends.protocol import SubagentReconciliationAction
from inventory_arena.services.subagents.models import SubagentJob, SubagentJobStatus

_WORKER_SOURCE = """
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

arguments = sys.argv[1:]
options = dict(zip(arguments[::2], arguments[1::2]))
output = Path(options['--output'])
mode = options['--scenario']
print('worker ready', flush=True)
if mode == 'wait':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])
    (output.parent / 'child.pid').write_text(str(child.pid))
    print('child ready', flush=True)
    while True:
        time.sleep(1)
output.mkdir()
if mode != 'missing':
    receipt = {
        'request_id': 'another-request' if mode == 'wrong-request' else options['--request-id'],
        'status': 'failed' if mode == 'failed-receipt' else 'complete',
    }
    (output / 'evaluation.json').write_text('{' if mode == 'malformed' else json.dumps(receipt))
print('worker finished', flush=True)
raise SystemExit(7 if mode == 'nonzero' else 0)
"""


def _request(mode: str = "success") -> EvaluationProcessRequest:
    """Build the same fixed CLI envelope used by experiment dispatch."""
    return EvaluationProcessRequest(
        argv=[
            "uv", "run", "python", "-m", "inventory_lab.evaluation",
            "--bundle", "policy", "--scenario", mode, "--protocol", "protocol.yaml",
            "--horizon", "10", "--output", "evaluation-result", "--request-id", "request-1",
        ],
        result_path=Path("evaluation-result/evaluation.json"),
        log_path=Path("evaluation.log"),
        request_id="request-1",
    )


def _backend(root: Path) -> EvaluationProcessBackend:
    """Create a backend constrained to the test's project directory."""
    backend = EvaluationProcessBackend()
    backend.set_workspace_root(root)
    return backend


def _install_worker(monkeypatch: pytest.MonkeyPatch) -> list[tuple[tuple[str, ...], dict[str, Any]]]:
    """Replace only the evaluator executable while keeping real process semantics."""
    real_spawn = asyncio.create_subprocess_exec
    calls: list[tuple[tuple[str, ...], dict[str, Any]]] = []

    async def spawn(*argv: str, **kwargs: Any) -> asyncio.subprocess.Process:
        """Capture the fixed command and execute a tiny deterministic worker."""
        calls.append((argv, kwargs))
        assert argv[:5] == ("uv", "run", "python", "-m", "inventory_lab.evaluation")
        return await real_spawn(sys.executable, "-c", _WORKER_SOURCE, *argv[5:], **kwargs)

    monkeypatch.setattr(evaluation_module.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(evaluation_module, "_SHUTDOWN_TIMEOUT_SECONDS", 0.1)
    return calls


async def _wait_for(predicate: Callable[[], bool]) -> None:
    """Allow the worker to reach a boundary without unbounded test sleeps."""
    async with asyncio.timeout(5):
        while not predicate():
            await asyncio.sleep(0.01)


def _running_request_ready(root: Path) -> bool:
    """Recognize the worker's child-process readiness marker in its log."""
    log = root / "evaluation.log"
    return log.exists() and "child ready" in log.read_text(encoding="utf-8")


def _process_running(pid: int) -> bool:
    """Treat unreaped Linux zombies as stopped processes for cleanup checks."""
    if sys.platform == "linux":
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", maxsplit=1)[1].split()
            return fields[0] != "Z"
        except FileNotFoundError:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_evaluation_backend_executes_fixed_cli_and_saves_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Success requires a real zero exit and the matching complete receipt."""
    calls = _install_worker(monkeypatch)
    backend = _backend(tmp_path)

    async def run() -> tuple[str, str]:
        """Run one command and inspect its final service status."""
        thread_id = await backend.new()
        result = await backend.prompt(thread_id, _request().model_dump_json())
        assert await backend.job_status(thread_id) is SubagentJobStatus.DONE
        assert backend.status().state == "idle"
        return thread_id, result.state

    thread_id, state = asyncio.run(run())

    assert state == "completed"
    assert backend.type == "process"
    assert backend.resumable is False
    assert backend.response_cache is None
    assert len(calls) == 1
    assert calls[0][1]["cwd"] == tmp_path
    assert calls[0][1]["stdin"] == asyncio.subprocess.DEVNULL
    assert calls[0][1]["stderr"] == asyncio.subprocess.STDOUT
    assert calls[0][1]["start_new_session"] is True
    assert "shell" not in calls[0][1]
    assert "worker finished" in (tmp_path / "evaluation.log").read_text()
    record_path = tmp_path / ".arena/evaluation-processes" / thread_id / "state.json"
    record = json.loads(record_path.read_text())
    assert record["phase"] == "exited"
    assert record["return_code"] == 0


@pytest.mark.parametrize("mode", ["nonzero", "missing", "malformed", "wrong-request", "failed-receipt"])
def test_evaluation_backend_rejects_failed_or_unproven_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Neither a zero exit alone nor a receipt alone proves completion."""
    _install_worker(monkeypatch)
    backend = _backend(tmp_path)

    async def run() -> None:
        """Check that every invalid completion becomes a failed managed job."""
        thread_id = await backend.new()
        result = await backend.prompt(thread_id, _request(mode).model_dump_json())
        assert result.state == "failed"
        assert "evaluation.log" in result.output
        assert await backend.job_status(thread_id) is SubagentJobStatus.FAIL

    asyncio.run(run())


@pytest.mark.parametrize("field", ["argv", "result_path", "log_path", "bundle", "output", "request_id", "option"])
def test_evaluation_backend_rejects_unsafe_request_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    """Command substitution and project path escapes never reach subprocess creation."""
    calls = _install_worker(monkeypatch)
    backend = _backend(tmp_path)
    request = _request().model_dump()
    argv = request["argv"]
    if field == "argv":
        request["argv"] = [sys.executable, "-c", "print('unexpected')"]
    elif field in {"result_path", "log_path"}:
        request[field] = tmp_path.parent / "escaped-file"
    elif field == "bundle":
        argv[argv.index("--bundle") + 1] = "../outside-policy"
    elif field == "output":
        argv[argv.index("--output") + 1] = "different-output"
    elif field == "request_id":
        request["request_id"] = "different-request"
    else:
        argv.extend(["--unknown-command", "arbitrary"])

    async def run() -> None:
        """Assert validation rejects the request before any child can start."""
        with pytest.raises(ValueError):
            await backend.prompt(await backend.new(), EvaluationProcessRequest(**request).model_dump_json())

    asyncio.run(run())
    assert calls == []


def test_evaluation_backend_rejects_preexisting_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Old matching output cannot substitute for a new evaluator execution."""
    calls = _install_worker(monkeypatch)
    backend = _backend(tmp_path)
    output = tmp_path / "evaluation-result"
    output.mkdir()
    (output / "evaluation.json").write_text(json.dumps({"status": "complete", "request_id": "request-1"}))

    async def run() -> None:
        """Fail safely before subprocess launch when the output already exists."""
        result = await backend.prompt(await backend.new(), _request().model_dump_json())
        assert result.state == "failed"
        assert "already exists" in result.output

    asyncio.run(run())
    assert calls == []


@pytest.mark.skipif(os.name != "posix", reason="Process groups require POSIX.")
@pytest.mark.parametrize("operation", ["stop", "close", "cancel"])
def test_evaluation_backend_stops_worker_and_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    """Cancellation and service shutdown terminate the entire owned process group."""
    _install_worker(monkeypatch)
    backend = _backend(tmp_path)

    async def run() -> None:
        """Stop a SIGTERM-resistant worker after it has launched a child."""
        thread_id = await backend.new()
        task = asyncio.create_task(backend.prompt(thread_id, _request("wait").model_dump_json()))
        await _wait_for(lambda: _running_request_ready(tmp_path))
        process = backend._processes[thread_id]
        child_pid = int((tmp_path / "child.pid").read_text())
        if operation == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await (backend.close() if operation == "close" else backend.stop(thread_id))
            assert (await task).state == "cancelled"
        await _wait_for(lambda: not _process_running(process.pid) and not _process_running(child_pid))
        assert not backend._processes
        assert await backend.job_status(thread_id) is SubagentJobStatus.CANCELLED
        record = backend._read_record(thread_id)
        assert record.phase == "cancelled"

    asyncio.run(run())


@pytest.mark.parametrize("operation", ["stop", "cancel", "cancel-twice"])
def test_evaluation_backend_stop_during_launch_keeps_process_owned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    """A stop queued while OS process creation is pending still cancels that process."""
    _install_worker(monkeypatch)
    real_spawn = evaluation_module.asyncio.create_subprocess_exec
    backend = _backend(tmp_path)

    async def run() -> None:
        """Hold process creation until cancellation has entered the launch boundary."""
        entered = asyncio.Event()
        release = asyncio.Event()

        async def delayed_spawn(*argv: str, **kwargs: Any) -> asyncio.subprocess.Process:
            """Pause the real process launch at the backend's asynchronous boundary."""
            entered.set()
            await release.wait()
            return await real_spawn(*argv, **kwargs)

        monkeypatch.setattr(evaluation_module.asyncio, "create_subprocess_exec", delayed_spawn)
        thread_id = await backend.new()
        task = asyncio.create_task(backend.prompt(thread_id, _request("wait").model_dump_json()))
        await entered.wait()
        if operation == "stop":
            stop = asyncio.create_task(backend.stop(thread_id))
            await _wait_for(lambda: thread_id in backend._cancelled_threads)
        else:
            task.cancel()
            await _wait_for(lambda: backend._read_record(thread_id).phase == "cancelled")
            if operation == "cancel-twice":
                task.cancel()
        release.set()
        if operation == "stop":
            await stop
            assert (await task).state == "cancelled"
        else:
            with pytest.raises(asyncio.CancelledError):
                await task
        assert not backend._processes
        record = backend._read_record(thread_id)
        assert record.phase == "cancelled"
        if record.identity is not None:
            assert not _process_running(record.identity.pid)

    asyncio.run(run())


@pytest.mark.parametrize("recorded_exit", [True, False])
def test_evaluation_backend_reconcile_does_not_replay_submitted_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded_exit: bool
) -> None:
    """Restart completes proven success and interrupts commands without a saved zero exit."""
    calls = _install_worker(monkeypatch)
    backend = _backend(tmp_path)
    request = _request()

    async def run() -> None:
        """Simulate recovery after a finished process but before service completion."""
        thread_id = await backend.new()
        await backend.prompt(thread_id, request.model_dump_json())
        if not recorded_exit:
            record = backend._read_record(thread_id)
            record.phase = "running"
            record.return_code = None
            backend._write_record(thread_id, record)
        restarted = _backend(tmp_path)
        decision = await restarted.reconcile(
            SubagentJob(
                subagent="evaluator",
                thread_id=thread_id,
                status=SubagentJobStatus.RUNNING,
                submission_started=True,
                prompt=request.model_dump_json(),
            )
        )
        expected = SubagentReconciliationAction.COMPLETE if recorded_exit else SubagentReconciliationAction.INTERRUPT
        assert decision.action is expected

    asyncio.run(run())
    assert len(calls) == 1


def test_evaluation_backend_reconcile_redispatches_only_unsubmitted_job(tmp_path: Path) -> None:
    """A durably unsubmitted command can be dispatched for the first time after restart."""
    backend = _backend(tmp_path)
    job = SubagentJob(
        subagent="evaluator",
        status=SubagentJobStatus.PENDING,
        submission_started=False,
        prompt=_request().model_dump_json(),
    )

    decision = asyncio.run(backend.reconcile(job))

    assert decision.action is SubagentReconciliationAction.REDISPATCH


def test_evaluation_backend_reconcile_does_not_replay_existing_launch_record(tmp_path: Path) -> None:
    """Durable launch evidence overrides inconsistent unsubmitted registry state."""
    backend = _backend(tmp_path)

    async def run() -> None:
        """Recover conservatively when a sidecar already records an attempted launch."""
        thread_id = await backend.new()
        request = _request()
        backend._write_record(thread_id, evaluation_module._ProcessRecord(request=request))
        decision = await backend.reconcile(
            SubagentJob(
                subagent="evaluator", thread_id=thread_id, status=SubagentJobStatus.PENDING,
                submission_started=False, prompt=request.model_dump_json(),
            )
        )
        assert decision.action is SubagentReconciliationAction.INTERRUPT
        assert "manual cleanup" in decision.reason

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "linux", reason="Restart process identity requires Linux /proc.")
def test_evaluation_backend_reconcile_kills_only_matching_process_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A verified live orphan is stopped during recovery without replaying the command."""
    _install_worker(monkeypatch)
    backend = _backend(tmp_path)

    async def run() -> None:
        """Recover a running worker through a fresh backend instance."""
        thread_id = await backend.new()
        request = _request("wait")
        task = asyncio.create_task(backend.prompt(thread_id, request.model_dump_json()))
        await _wait_for(lambda: _running_request_ready(tmp_path))
        process = backend._processes[thread_id]
        restarted = _backend(tmp_path)
        decision = await restarted.reconcile(
            SubagentJob(
                subagent="evaluator", thread_id=thread_id, status=SubagentJobStatus.RUNNING,
                prompt=request.model_dump_json(), submission_started=True,
            )
        )
        assert decision.action is SubagentReconciliationAction.INTERRUPT
        await task
        assert not _process_running(process.pid)

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "linux", reason="Restart process identity requires Linux /proc.")
def test_evaluation_backend_reconcile_never_signals_reused_process_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live PID with different birth information is left alone with a clear recovery note."""
    _install_worker(monkeypatch)
    backend = _backend(tmp_path)

    async def run() -> None:
        """Simulate stale PID ownership while keeping a real worker alive for the assertion."""
        thread_id = await backend.new()
        request = _request("wait")
        task = asyncio.create_task(backend.prompt(thread_id, request.model_dump_json()))
        await _wait_for(lambda: _running_request_ready(tmp_path))
        process = backend._processes[thread_id]
        record = backend._read_record(thread_id)
        assert record.identity is not None
        record.identity = record.identity.model_copy(update={"start_ticks": record.identity.start_ticks + 1})
        backend._write_record(thread_id, record)
        try:
            decision = await _backend(tmp_path).reconcile(
                SubagentJob(
                    subagent="evaluator", thread_id=thread_id, status=SubagentJobStatus.RUNNING,
                    prompt=request.model_dump_json(), submission_started=True,
                )
            )
            assert decision.action is SubagentReconciliationAction.INTERRUPT
            assert "manual cleanup" in decision.reason
            assert _process_running(process.pid)
        finally:
            # Restore actual identity so the owning backend can clean up the
            # deliberately mismatched recovery fixture safely.
            record.identity = evaluation_module._process_identity(process.pid)
            backend._write_record(thread_id, record)
            await backend.stop(thread_id)
            await task

    asyncio.run(run())
