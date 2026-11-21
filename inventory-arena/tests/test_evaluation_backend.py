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
from inventory_arena.services.subagents.backends.evaluation.contract import EvaluationRequest, evaluation_input_hashes
from inventory_arena.services.subagents.backends.protocol import SubagentReconciliationAction
from inventory_arena.services.subagents.models import SubagentJob, SubagentJobStatus

_RUNNER_SOURCE = """
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

request_path = Path(sys.argv[-2])
output = Path(sys.argv[-1])
request = json.loads(request_path.read_text())
assert request_path.is_absolute()
assert output.is_absolute()
assert not output.exists()
mode = json.loads((Path(request['evaluation_path']) / 'settings.json').read_text())['mode']
Path('runner-invocation.json').write_text(json.dumps({
    'request': request,
    'request_path': str(request_path),
    'output_path': str(output),
    'arguments': sys.argv[1:-2],
    'cwd': str(Path.cwd()),
}))
print('worker ready', flush=True)
if mode == 'wait':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])
    (output.parent / 'child.pid').write_text(str(child.pid))
    print('child ready', flush=True)
    while True:
        time.sleep(1)
output.mkdir()
(output / 'details.txt').write_text('Toy evaluator details')
if mode != 'missing':
    receipt = {
        'schema_version': 1,
        'request_id': 'another-request' if mode == 'wrong-request' else request['request_id'],
        'status': 'failed' if mode == 'failed-receipt' else 'complete',
        'input_hashes': {} if mode == 'wrong-hashes' else request['input_hashes'],
        'metrics': {'quality': 'high' if mode == 'invalid-metrics' else 3.25},
        'artifacts': {'details': 'absent.txt' if mode == 'missing-artifact' else 'details.txt'},
        'metadata': {'evaluator': 'toy'},
    }
    (output / 'evaluation.json').write_text('{' if mode == 'malformed' else json.dumps(receipt))
if mode == 'changed-input':
    Path(request['inputs']['dataset']).write_text('changed after launch')
if mode == 'changed-evaluation':
    (Path(request['evaluation_path']) / 'constants.py').write_text('THRESHOLD = 0.9')
print('worker finished', flush=True)
raise SystemExit(7 if mode == 'nonzero' else 0)
"""


def _request(root: Path, mode: str = "success", *, runner: list[str] | None = None) -> EvaluationRequest:
    """Freeze a complete toy evaluation program and its declared dataset."""
    evaluation = root / "evaluation"
    evaluation.mkdir(exist_ok=True)
    config = evaluation / "settings.json"
    config.write_text(json.dumps({"mode": mode}), encoding="utf-8")
    dataset = root / "input.txt"
    if not dataset.exists():
        dataset.write_text("Toy dataset", encoding="utf-8")
    script = evaluation / "runner.py"
    if not script.exists():
        script.write_text(_RUNNER_SOURCE, encoding="utf-8")
    inputs = {"dataset": Path("input.txt")}
    return EvaluationRequest(
        evaluation_path=Path("evaluation"),
        inputs=inputs,
        input_hashes=evaluation_input_hashes(root, Path("evaluation"), inputs),
        result_path=Path("evaluation-result/evaluation.json"),
        log_path=Path("evaluation.log"),
        request_id="request-1",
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
        """Run the project script with its request and output arguments."""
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
    """Success requires a real zero exit and the matching complete receipt."""
    calls = _install_worker(monkeypatch)
    backend = _backend(tmp_path)

    async def run() -> tuple[str, str]:
        """Run one command and inspect its final service status."""
        thread_id = await backend.new()
        result = await backend.prompt(thread_id, _request(tmp_path).model_dump_json())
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


def test_evaluation_backend_runs_configured_script_with_request_and_output(tmp_path: Path) -> None:
    """A configured runner receives the JSON contract as two literal absolute paths."""
    literal_argument = "literal; $(touch unexpected-file)"
    request = _request(tmp_path, runner=[sys.executable, "evaluation/runner.py", literal_argument])
    backend = _backend(tmp_path)

    async def run() -> str:
        """Launch the real runner without replacing subprocess creation."""
        thread_id = await backend.new()
        result = await backend.prompt(thread_id, request.model_dump_json())
        assert result.state == "completed"
        assert await backend.job_status(thread_id) is SubagentJobStatus.DONE
        return thread_id

    thread_id = asyncio.run(run())

    invocation = json.loads((tmp_path / "runner-invocation.json").read_text())
    assert invocation["request"] == request.model_dump(mode="json")
    assert invocation["request_path"] == str(tmp_path / request.request_path)
    assert invocation["output_path"] == str(tmp_path / request.result_path.parent)
    assert invocation["arguments"] == [literal_argument]
    assert invocation["cwd"] == str(tmp_path)
    assert not (tmp_path / "unexpected-file").exists()
    assert "worker finished" in (tmp_path / "evaluation.log").read_text()
    assert backend._read_record(thread_id).request.runner == request.runner


@pytest.mark.parametrize(
    "mode",
    ["nonzero", "missing", "malformed", "wrong-request", "failed-receipt", "wrong-hashes", "invalid-metrics",
     "missing-artifact", "changed-input", "changed-evaluation"],
)
def test_evaluation_backend_requires_valid_receipt_from_configured_runner(tmp_path: Path, mode: str) -> None:
    """Custom execution still requires a matching complete receipt and zero exit."""
    backend = _backend(tmp_path)
    request = _request(tmp_path, mode, runner=[sys.executable, "evaluation/runner.py"])

    async def run() -> None:
        """Reject unproven success regardless of which runner executed the command."""
        result = await backend.prompt(await backend.new(), request.model_dump_json())
        assert result.state == "failed"
        assert "evaluation.log" in result.output

    asyncio.run(run())


@pytest.mark.parametrize("runner", [[], [""], ["   "], ["bash", ""], ["bash", "bad\x00argument"]])
def test_evaluation_request_rejects_invalid_runner_arguments(tmp_path: Path, runner: list[str]) -> None:
    """Runner configuration must identify explicit arguments that subprocess accepts."""
    with pytest.raises(ValueError):
        _request(tmp_path, runner=runner)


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
        result = await backend.prompt(thread_id, _request(tmp_path, mode).model_dump_json())
        assert result.state == "failed"
        assert "evaluation.log" in result.output
        assert await backend.job_status(thread_id) is SubagentJobStatus.FAIL

    asyncio.run(run())


@pytest.mark.parametrize(
    "field",
    ["result_path", "log_path", "evaluation_path", "input", "hashes", "output-name", "input-output",
     "evaluation-changed", "evaluation-log"],
)
def test_evaluation_backend_rejects_unsafe_request_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    """Escaping paths, changed inputs, and artifact collisions cannot launch work."""
    calls = _install_worker(monkeypatch)
    backend = _backend(tmp_path)
    request = _request(tmp_path).model_dump()
    if field in {"result_path", "log_path", "evaluation_path"}:
        request[field] = tmp_path.parent / "escaped-file"
    elif field == "input":
        request["inputs"] = {"dataset": Path("../outside-input")}
    elif field == "hashes":
        request["input_hashes"] = {}
    elif field == "output-name":
        request["result_path"] = Path("evaluation-result/wrong.json")
    elif field == "evaluation-changed":
        (tmp_path / "evaluation/constants.py").write_text("THRESHOLD = 0.9", encoding="utf-8")
    elif field == "evaluation-log":
        request["log_path"] = Path("evaluation/worker.log")
    else:
        request["inputs"] = {"dataset": Path(".")}

    async def run() -> None:
        """Assert validation rejects the request before any child can start."""
        with pytest.raises(ValueError):
            await backend.prompt(await backend.new(), EvaluationRequest(**request).model_dump_json())

    asyncio.run(run())
    assert calls == []


@pytest.mark.parametrize("artifact", ["request", "log"])
def test_evaluation_backend_preserves_existing_runner_artifacts(tmp_path: Path, artifact: str) -> None:
    """A runner cannot overwrite a request or log left by an earlier attempt."""
    request = _request(tmp_path, runner=[sys.executable, "evaluation/runner.py"])
    artifact_path = tmp_path / (request.request_path if artifact == "request" else request.log_path)
    artifact_path.write_text("existing artifact", encoding="utf-8")
    backend = _backend(tmp_path)

    async def run() -> None:
        """Fail the managed job before the runner can create its readiness marker."""
        result = await backend.prompt(await backend.new(), request.model_dump_json())
        assert result.state == "failed"
        assert "File exists" in result.output

    asyncio.run(run())

    assert artifact_path.read_text(encoding="utf-8") == "existing artifact"
    assert not (tmp_path / "runner-invocation.json").exists()
    assert not (tmp_path / request.result_path.parent).exists()


@pytest.mark.parametrize("escape", [False, True])
def test_evaluation_backend_rejects_runner_request_path_conflicts(tmp_path: Path, escape: bool) -> None:
    """Request files must neither alias the log nor follow a symlink outside the project."""
    backend = _backend(tmp_path)
    request = _request(tmp_path, runner=["bash", "runner.sh"])
    if escape:
        (tmp_path / request.request_path).symlink_to(tmp_path.parent / "outside-request.json")
    else:
        request = request.model_copy(update={"log_path": request.request_path})

    async def run() -> None:
        """Reject conflicting artifact paths before creating a process ownership record."""
        with pytest.raises(ValueError):
            await backend.prompt(await backend.new(), request.model_dump_json())

    asyncio.run(run())


def test_evaluation_backend_rejects_preexisting_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Old matching output cannot substitute for a new evaluator execution."""
    calls = _install_worker(monkeypatch)
    backend = _backend(tmp_path)
    output = tmp_path / "evaluation-result"
    output.mkdir()
    (output / "evaluation.json").write_text(json.dumps({"status": "complete", "request_id": "request-1"}))

    async def run() -> None:
        """Fail safely before subprocess launch when the output already exists."""
        result = await backend.prompt(await backend.new(), _request(tmp_path).model_dump_json())
        assert result.state == "failed"
        assert "already exists" in result.output

    asyncio.run(run())
    assert calls == []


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

        monkeypatch.setattr(evaluation_module.asyncio, "create_subprocess_exec", fail_spawn)
        decision = await _backend(tmp_path).reconcile(
            SubagentJob(
                subagent="evaluator", thread_id=thread_id, status=SubagentJobStatus.RUNNING,
                submission_started=True, prompt=request.model_dump_json(),
            )
        )
        assert decision.action is SubagentReconciliationAction.COMPLETE
        assert decision.result is not None
        assert decision.result.state == "completed"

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
        assert await backend.job_status(thread_id) is SubagentJobStatus.CANCELLED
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


def test_evaluation_backend_reconcile_redispatches_only_unsubmitted_job(tmp_path: Path) -> None:
    """A durably unsubmitted command can be dispatched for the first time after restart."""
    backend = _backend(tmp_path)
    job = SubagentJob(
        subagent="evaluator",
        status=SubagentJobStatus.PENDING,
        submission_started=False,
        prompt=_request(tmp_path).model_dump_json(),
    )

    decision = asyncio.run(backend.reconcile(job))

    assert decision.action is SubagentReconciliationAction.REDISPATCH


def test_evaluation_backend_reconcile_does_not_replay_existing_launch_record(tmp_path: Path) -> None:
    """Durable launch evidence overrides inconsistent unsubmitted registry state."""
    backend = _backend(tmp_path)

    async def run() -> None:
        """Recover conservatively when a sidecar already records an attempted launch."""
        thread_id = await backend.new()
        request = _request(tmp_path)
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


def test_evaluation_backend_recovers_completed_configuration_file_request(tmp_path: Path) -> None:
    """Persisted config_path records still finalize using their original file snapshot."""
    backend = _backend(tmp_path)
    request = _request(tmp_path)
    legacy_path = Path("evaluation/settings.json")
    legacy = request.model_dump(mode="json")
    legacy.pop("evaluation_path")
    legacy["config_path"] = legacy_path.as_posix()
    legacy["input_hashes"] = evaluation_input_hashes(tmp_path, legacy_path, request.inputs)
    output = tmp_path / request.result_path.parent
    output.mkdir()
    (output / "evaluation.json").write_text(json.dumps({
        "schema_version": 1, "status": "complete", "request_id": request.request_id,
        "input_hashes": legacy["input_hashes"], "metrics": {"quality": 3.25},
    }), encoding="utf-8")

    async def run() -> None:
        """Recover an already successful legacy process without executing it again."""
        thread_id = await backend.new()
        state_path = backend._state_path(thread_id)
        state_path.parent.mkdir(parents=True)
        state_path.write_text(json.dumps({
            "request": legacy, "phase": "exited", "return_code": 0,
        }), encoding="utf-8")
        decision = await backend.reconcile(SubagentJob(
            subagent="evaluator", thread_id=thread_id, status=SubagentJobStatus.RUNNING,
            submission_started=True, prompt=json.dumps(legacy),
        ))
        assert decision.action is SubagentReconciliationAction.COMPLETE
        assert backend._read_record(thread_id).request.evaluation_path == legacy_path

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
            record.identity = evaluation_module._process_identity(process.pid)
            backend._write_record(thread_id, record)
            await backend.stop(thread_id)
            await task

    asyncio.run(run())
