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

import inventory_arena.services.subagents.backends.evaluation.backend as evaluation_module
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessBackend
from inventory_arena.services.subagents.backends.evaluation.contract import EvaluationRequest
from inventory_arena.services.subagents.backends.protocol import SubagentReconciliationAction, SubagentTurnResult
from inventory_arena.services.subagents.models import SubagentJob, SubagentJobStatus

_RUNNER_SOURCE = """
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

run_directory = Path(sys.argv[-2])
src_directory = Path(sys.argv[-1])
assert run_directory.is_absolute() and src_directory.is_absolute()
assert os.environ['ARENA_RUN_DIR'] == str(run_directory)
assert os.environ['ARENA_SRC_DIR'] == str(src_directory)
mode = json.loads(Path('evaluation/settings.json').read_text())['mode']
Path('runner-invocation.json').write_text(json.dumps({
    'run_dir': str(run_directory),
    'src_dir': str(src_directory),
    'request_id': os.environ['ARENA_EVALUATION_REQUEST_ID'],
    'arguments': sys.argv[1:-2],
    'cwd': str(Path.cwd()),
}))
print('worker ready', file=sys.stderr, flush=True)
if mode == 'wait':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])
    Path('child.pid').write_text(str(child.pid))
    print('child ready', file=sys.stderr, flush=True)
    while True:
        time.sleep(1)
print('worker finished', file=sys.stderr, flush=True)
result = {
    'status': 'complete',
    'request_id': os.environ['ARENA_EVALUATION_REQUEST_ID'],
    'metrics': {'score': 3.25},
    'schema_version': 'runner-owned',
}
if mode == 'wrong_request':
    result['request_id'] = 'older-request'
if mode == 'incomplete':
    result['status'] = 'running'
if mode == 'nonfinite':
    result['metrics'] = {'score': float('nan')}
if mode == 'text_metric':
    result['metrics'] = {'score': '3.25'}
print('arbitrary output' if mode == 'text' else json.dumps(result), flush=True)
raise SystemExit(7 if mode == 'nonzero' else 0)
"""


def _request(root: Path, mode: str = "success", *, runner: list[str] | None = None) -> EvaluationRequest:
    """Describe a command without declaring or validating its evaluation inputs."""
    evaluation = root / "evaluation"
    evaluation.mkdir(exist_ok=True)
    (evaluation / "settings.json").write_text(json.dumps({"mode": mode}), encoding="utf-8")
    (root / "input.txt").write_text("Toy dataset", encoding="utf-8")
    (evaluation / "runner.py").write_text(_RUNNER_SOURCE, encoding="utf-8")
    return EvaluationRequest(
        request_id="request-1",
        run_dir_path=Path("runs/model"),
        src_dir_path=Path("src/model"),
        log_path=Path("evaluation.log"),
        runner=[sys.executable, "evaluation/runner.py"] if runner is None else runner,
    )


def _backend(root: Path) -> EvaluationProcessBackend:
    """Create a backend constrained to the test's project directory."""
    backend = EvaluationProcessBackend()
    backend.set_workspace_root(root)
    return backend


def _install_worker(monkeypatch: pytest.MonkeyPatch) -> list[tuple[tuple[str, ...], dict[str, Any]]]:
    """Capture generic runner launches while keeping real process semantics."""
    real_spawn = asyncio.create_subprocess_exec
    calls: list[tuple[tuple[str, ...], dict[str, Any]]] = []

    async def spawn(*argv: str, **kwargs: Any) -> asyncio.subprocess.Process:
        """Run the project script with experiment directories."""
        calls.append((argv, kwargs))
        assert argv[:2] == (sys.executable, "evaluation/runner.py")
        return await real_spawn(*argv, **kwargs)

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
        except (FileNotFoundError, ProcessLookupError):
            # The child may exit after opening its proc entry but before reading it.
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_evaluation_backend_executes_generic_runner_and_saves_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A successful process returns stdout and retains stderr in its log."""
    calls = _install_worker(monkeypatch)
    backend = _backend(tmp_path)

    async def run() -> tuple[str, str]:
        """Run one command and inspect its final service status."""
        thread_id = await backend.new()
        result = await backend.prompt(thread_id, _request(tmp_path).model_dump_json())
        assert result.metrics == {"score": 3.25}
        assert backend.status().state == "idle"
        return thread_id, result.state

    thread_id, state = asyncio.run(run())

    assert state == "completed"
    assert backend.type == "process"
    assert backend.resumable is False
    assert backend.isolated is False
    assert backend.arena_mcp is None
    assert backend.response_cache is None
    assert len(calls) == 1
    assert calls[0][1]["cwd"] == tmp_path
    assert calls[0][1]["stdin"] == asyncio.subprocess.DEVNULL
    assert calls[0][1]["stderr"] is not calls[0][1]["stdout"]
    assert calls[0][1]["start_new_session"] is True
    assert "shell" not in calls[0][1]
    assert "worker finished" in (tmp_path / "evaluation.log").read_text()
    record_path = tmp_path / ".arena/evaluation-processes" / thread_id / "state.json"
    record = json.loads(record_path.read_text())
    assert record["phase"] == "exited"
    assert record["return_code"] == 0


def test_evaluation_backend_passes_absolute_paths_and_literal_arguments(tmp_path: Path) -> None:
    """A configured runner receives run and source paths as arguments and environment variables."""
    literal_argument = "literal; $(touch unexpected-file)"
    request = _request(tmp_path, runner=[sys.executable, "evaluation/runner.py", literal_argument])
    backend = _backend(tmp_path)

    async def run() -> str:
        """Launch the real runner without replacing subprocess creation."""
        thread_id = await backend.new()
        result = await backend.prompt(thread_id, request.model_dump_json())
        assert result.state == "completed"
        return thread_id

    thread_id = asyncio.run(run())

    invocation = json.loads((tmp_path / "runner-invocation.json").read_text())
    assert invocation["run_dir"] == str(tmp_path / request.run_dir_path)
    assert invocation["src_dir"] == str(tmp_path / request.src_dir_path)
    assert invocation["request_id"] == request.request_id
    assert invocation["arguments"] == [literal_argument]
    assert invocation["cwd"] == str(tmp_path)
    assert not (tmp_path / "unexpected-file").exists()
    assert "worker finished" in (tmp_path / "evaluation.log").read_text()
    assert backend._read_record(thread_id).request.runner == request.runner


def test_successful_evaluation_returns_its_exact_output_and_metrics(tmp_path: Path) -> None:
    """A complete result for the request completes the turn with its finite metrics."""
    backend = _backend(tmp_path)
    request = _request(tmp_path)

    result = asyncio.run(_run_request(backend, request))

    assert result.state == "completed"
    assert result.metrics == {"score": 3.25}
    # Runner-owned fields stay in the saved response.
    assert json.loads(result.output)["schema_version"] == "runner-owned"
    assert json.loads(result.output)["request_id"] == request.request_id


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        ("text", "stdout is not a complete JSON evaluation result"),
        ("incomplete", "status: Input should be 'complete'"),
        ("wrong_request", "the result is for request 'older-request', not 'request-1'"),
        ("nonfinite", "Metric values must be finite JSON numbers"),
        ("text_metric", "Metric values must be finite JSON numbers"),
    ],
)
def test_successful_exit_with_an_invalid_result_fails_the_turn(tmp_path: Path, mode: str, reason: str) -> None:
    """Only a complete result for this request with finite numeric metrics completes the turn."""
    backend = _backend(tmp_path)

    result = asyncio.run(_run_request(backend, _request(tmp_path, mode)))

    assert result.state == "failed"
    assert result.metrics is None
    assert result.output.startswith("Evaluation command exited successfully, but ")
    assert reason in result.output
    assert "Log: evaluation.log." in result.output
    # The script's stdout follows the reason for diagnosis.
    assert ("arbitrary output" if mode == "text" else '"status"') in result.output


def test_nonzero_exit_fails_with_its_code_and_stderr(tmp_path: Path) -> None:
    """A failed command reports its exit code and log without interpreting stdout."""
    result = asyncio.run(_run_request(_backend(tmp_path), _request(tmp_path, "nonzero")))

    assert result.state == "failed"
    assert result.metrics is None
    assert "code 7" in result.output
    assert "worker ready\nworker finished" in result.output
    assert '"score"' not in result.output


async def _run_request(backend: EvaluationProcessBackend, request: EvaluationRequest) -> SubagentTurnResult:
    """Run one request on a fresh evaluation thread."""
    return await backend.prompt(await backend.new(), request.model_dump_json())


@pytest.mark.parametrize("field", ["run_dir_path", "src_dir_path", "log_path"])
def test_process_rejects_paths_outside_project(tmp_path: Path, field: str) -> None:
    """Execution metadata cannot direct API-owned file access outside the project."""
    backend = _backend(tmp_path)
    request = _request(tmp_path).model_copy(update={field: Path("../outside")})

    async def run() -> None:
        with pytest.raises(ValueError):
            await backend.prompt(await backend.new(), request.model_dump_json())

    asyncio.run(run())
    assert not (tmp_path / "runner-invocation.json").exists()


@pytest.mark.parametrize("artifact", ["log_path", "response_path"])
def test_process_preserves_existing_capture_files(tmp_path: Path, artifact: str) -> None:
    """An attempt cannot overwrite stdout or logs left by another execution."""
    backend = _backend(tmp_path)
    request = _request(tmp_path)
    path = tmp_path / getattr(request, artifact)
    path.write_text("existing artifact")

    async def run() -> None:
        result = await backend.prompt(await backend.new(), request.model_dump_json())
        assert result.state == "failed"
        assert "already exists" in result.output

    asyncio.run(run())
    assert path.read_text() == "existing artifact"
    assert not (tmp_path / "runner-invocation.json").exists()


@pytest.mark.skipif(os.name != "posix", reason="Process groups require POSIX.")
def test_evaluation_backend_stops_configured_runner_and_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A script and its local child processes share the managed cancellation boundary."""
    monkeypatch.setattr(evaluation_module, "_SHUTDOWN_TIMEOUT_SECONDS", 0.1)
    backend = _backend(tmp_path)
    request = _request(tmp_path, "wait", runner=[sys.executable, "evaluation/runner.py"])

    async def run() -> None:
        """Cancel a real script after its child has started and verify both stop."""
        thread_id = await backend.new()
        task = asyncio.create_task(backend.prompt(thread_id, request.model_dump_json()))
        await _wait_for(lambda: _running_request_ready(tmp_path))
        process = backend._processes[thread_id]
        child_pid = int((tmp_path / "child.pid").read_text())
        await backend.stop(thread_id)
        assert (await task).state == "cancelled"
        await _wait_for(lambda: not _process_running(process.pid) and not _process_running(child_pid))
        assert backend._read_record(thread_id).request.runner == request.runner

    asyncio.run(run())


def test_evaluation_backend_recovers_configured_runner_without_replaying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A completed runner keeps its exact command and can finalize after service restart."""
    backend = _backend(tmp_path)
    request = _request(tmp_path, runner=[sys.executable, "evaluation/runner.py"])

    async def run() -> None:
        """Recover the durable successful exit without starting another script."""
        thread_id = await backend.new()
        assert (await backend.prompt(thread_id, request.model_dump_json())).state == "completed"

        async def fail_spawn(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
            """Reject replay while keeping the frozen evaluation program intact."""
            raise AssertionError("Recovery must not launch the evaluation program again.")

        async def cleanup_notice(identity: object) -> str:
            """Keep recovery diagnostics separate from the captured JSON response."""
            return "Saved process identity could not be verified."

        monkeypatch.setattr(evaluation_module.asyncio, "create_subprocess_exec", fail_spawn)
        monkeypatch.setattr(evaluation_module, "_stop_orphan_group", cleanup_notice)
        decision = await _backend(tmp_path).reconcile(
            SubagentJob(
                subagent="evaluator", thread_id=thread_id, status=SubagentJobStatus.RUNNING,
                submission_started=True, prompt=request.model_dump_json(),
            )
        )
        assert decision.action is SubagentReconciliationAction.COMPLETE
        assert decision.result is not None
        assert decision.result.state == "completed"
        assert decision.result.metrics == {"score": 3.25}
        assert json.loads(decision.result.output)["metrics"] == {"score": 3.25}
        assert "Saved process identity could not be verified" in decision.reason

    asyncio.run(run())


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
        task = asyncio.create_task(backend.prompt(thread_id, _request(tmp_path, "wait").model_dump_json()))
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
        record = backend._read_record(thread_id)
        assert record.phase == "cancelled"

    asyncio.run(run())


@pytest.mark.skipif(os.name != "posix", reason="Process groups require POSIX.")
@pytest.mark.parametrize("operation", ["stop", "close"])
@pytest.mark.parametrize("changed_path", ["input", "evaluation"])
def test_evaluation_backend_stops_owned_process_after_input_path_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str, changed_path: str
) -> None:
    """Input symlink changes cannot prevent cancellation of an already owned process."""
    _install_worker(monkeypatch)
    backend = _backend(tmp_path)
    request = _request(tmp_path, "wait")

    async def run() -> None:
        """Mutate a frozen input path, then stop the real worker and its child."""
        thread_id = await backend.new()
        task = asyncio.create_task(backend.prompt(thread_id, request.model_dump_json()))
        try:
            await _wait_for(lambda: _running_request_ready(tmp_path))
            process = backend._processes[thread_id]
            child_pid = int((tmp_path / "child.pid").read_text())
            path = tmp_path / ("input.txt" if changed_path == "input" else "evaluation")
            path.rename(path.with_name(f"{path.name}-original"))
            path.symlink_to(tmp_path.parent / f"outside-{changed_path}")

            await (backend.close() if operation == "close" else backend.stop(thread_id))

            assert (await task).state == "cancelled"
            await _wait_for(lambda: not _process_running(process.pid) and not _process_running(child_pid))
            assert backend._read_record(thread_id).phase == "cancelled"
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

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
        task = asyncio.create_task(backend.prompt(thread_id, _request(tmp_path, "wait").model_dump_json()))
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
    request = _request(tmp_path)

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


@pytest.mark.parametrize("mode", ["nonzero", "text"])
def test_evaluation_backend_recovers_a_failed_exit_as_its_failed_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    """A recorded failure is recovered with its reason instead of becoming an interruption."""
    backend = _backend(tmp_path)
    request = _request(tmp_path, mode)

    async def run() -> None:
        thread_id = await backend.new()
        assert (await backend.prompt(thread_id, request.model_dump_json())).state == "failed"
        decision = await _backend(tmp_path).reconcile(
            SubagentJob(
                subagent="evaluator", thread_id=thread_id, status=SubagentJobStatus.RUNNING,
                submission_started=True, prompt=request.model_dump_json(),
            )
        )
        assert decision.action is SubagentReconciliationAction.COMPLETE
        assert decision.result is not None
        assert decision.result.state == "failed"
        assert decision.result.metrics is None

    asyncio.run(run())


def test_evaluation_backend_reconcile_does_not_replay_existing_launch_record(tmp_path: Path) -> None:
    """A launch that saved its intent but no process is interrupted and left for manual cleanup."""
    backend = _backend(tmp_path)

    async def run() -> None:
        """Recover conservatively when a sidecar records an attempted launch without its process."""
        thread_id = await backend.new()
        request = _request(tmp_path)
        backend._write_record(thread_id, evaluation_module._ProcessRecord(request=request))
        decision = await backend.reconcile(
            SubagentJob(
                subagent="evaluator", thread_id=thread_id, status=SubagentJobStatus.RUNNING,
                submission_started=True, prompt=request.model_dump_json(),
            )
        )
        assert decision.action is SubagentReconciliationAction.INTERRUPT
        assert "manual cleanup" in decision.reason

    asyncio.run(run())


def test_evaluation_backend_interrupts_submitted_legacy_request(tmp_path: Path) -> None:
    """An older native CLI request cannot be interpreted or replayed as a generic runner."""
    backend = _backend(tmp_path)
    legacy_request = {
        "argv": ["uv", "run", "python", "-m", "inventory_lab.evaluation"],
        "request_id": "legacy-request",
        "result_path": "legacy/evaluation.json",
        "log_path": "legacy.log",
    }

    async def run() -> None:
        """Retain the interruption boundary when a saved sidecar uses the old schema."""
        thread_id = await backend.new()
        state_path = backend._state_path(thread_id)
        state_path.parent.mkdir(parents=True)
        state_path.write_text(json.dumps({"request": legacy_request, "phase": "running"}), encoding="utf-8")
        decision = await backend.reconcile(
            SubagentJob(
                subagent="evaluator", thread_id=thread_id, status=SubagentJobStatus.RUNNING,
                submission_started=True, prompt=json.dumps(legacy_request),
            )
        )
        assert decision.action is SubagentReconciliationAction.INTERRUPT
        assert "ownership could not be verified" in decision.reason
        assert not backend._processes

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
        request = _request(tmp_path, "wait")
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
@pytest.mark.parametrize("changed_path", ["input", "evaluation"])
def test_evaluation_backend_reconcile_stops_orphan_after_input_path_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed_path: str
) -> None:
    """Restart cleanup relies on saved process ownership when current inputs are unsafe."""
    _install_worker(monkeypatch)
    backend = _backend(tmp_path)
    request = _request(tmp_path, "wait")

    async def run() -> None:
        """Recover a proven live process after one input path leaves the project."""
        thread_id = await backend.new()
        task = asyncio.create_task(backend.prompt(thread_id, request.model_dump_json()))
        try:
            await _wait_for(lambda: _running_request_ready(tmp_path))
            process = backend._processes[thread_id]
            child_pid = int((tmp_path / "child.pid").read_text())
            path = tmp_path / ("input.txt" if changed_path == "input" else "evaluation")
            path.rename(path.with_name(f"{path.name}-original"))
            path.symlink_to(tmp_path.parent / f"outside-{changed_path}")

            decision = await _backend(tmp_path).reconcile(SubagentJob(
                subagent="evaluator", thread_id=thread_id, status=SubagentJobStatus.RUNNING,
                submission_started=True, prompt=request.model_dump_json(),
            ))

            assert decision.action is SubagentReconciliationAction.INTERRUPT
            await task
            await _wait_for(lambda: not _process_running(process.pid) and not _process_running(child_pid))
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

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
        request = _request(tmp_path, "wait")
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
            record.identity = evaluation_module.process_identity(process.pid)
            backend._write_record(thread_id, record)
            await backend.stop(thread_id)
            await task

    asyncio.run(run())


@pytest.mark.skipif(os.name != "posix", reason="Process groups require POSIX.")
def test_ended_evaluations_keep_no_thread_bookkeeping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cancelled and finished threads drop their locks and flags, and stopping an idle thread records nothing."""
    _install_worker(monkeypatch)
    backend = _backend(tmp_path)

    async def run() -> None:
        cancelled = await backend.new()
        task = asyncio.create_task(backend.prompt(cancelled, _request(tmp_path, "wait").model_dump_json()))
        await _wait_for(lambda: _running_request_ready(tmp_path))
        await backend.stop(cancelled)
        assert (await task).state == "cancelled"
        finished = await backend.new()
        request = _request(tmp_path).model_copy(update={"log_path": Path("evaluation-2.log")})
        assert (await backend.prompt(finished, request.model_dump_json())).state == "completed"
        await backend.stop(finished)

        assert (backend._locks, backend._cancelled_threads, backend._active_threads) == ({}, set(), set())

    asyncio.run(run())
