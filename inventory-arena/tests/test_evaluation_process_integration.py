# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise interchangeable evaluators through real managed processes."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from inventory_arena.config import EvaluationConfig
from inventory_arena.services.experiments.conversation import ConversationMessage
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import SubagentJob, SubagentJobStatus, SubagentService, SubagentTurnResult
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessBackend
from inventory_arena.services.subagents.backends.evaluation.contract import EvaluationRequest

_RUNNER_SOURCE = '''\
"""Evaluate a numeric candidate using an independent project's scoring rule."""

import hashlib
import json
import os
import sys
from pathlib import Path

SCALE = EVALUATION_SCALE
FAIL_AFTER_RECEIPT = EVALUATION_FAIL_AFTER_RECEIPT


def main():
    """Compute actual input identities and publish the standard result envelope."""
    assert len(sys.argv) == 3
    run_directory = Path(sys.argv[1])
    source_directory = Path(sys.argv[2])
    assert run_directory.is_absolute() and source_directory.is_absolute()
    assert str(run_directory) == os.environ["ARENA_RUN_DIR"]
    assert str(source_directory) == os.environ["ARENA_SRC_DIR"]
    output_directory = run_directory / "results" / os.environ["ARENA_EVALUATION_REQUEST_ID"]
    root = Path.cwd()
    evaluation_path = root / "evaluation"
    bundle = run_directory / "policy-bundle"
    candidate = bundle / "candidate.txt"
    numbers = [float(value) for value in candidate.read_text().split()]
    score = SCORE_EXPRESSION * SCALE
    files = {*bundle.rglob("*"), *evaluation_path.rglob("*")}
    hashes = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
        if path.is_file() and not path.is_relative_to(bundle / "eval")
        and "__pycache__" not in path.parts
    }
    output_directory.mkdir(parents=True, exist_ok=False)
    (output_directory / "summary.txt").write_text(str(score), encoding="utf-8")
    receipt = {
        "schema_version": 1,
        "request_id": os.environ["ARENA_EVALUATION_REQUEST_ID"],
        "status": "complete",
        "input_hashes": hashes,
        "metrics": {"score": score},
        "artifacts": {"summary": "summary.txt"},
        "metadata": {"evaluator": Path(__file__).name},
    }
    (output_directory / "evaluation.json").write_text(json.dumps(receipt), encoding="utf-8")
    print("Project evaluator completed.", file=sys.stderr, flush=True)
    print(json.dumps(receipt), flush=True)
    if FAIL_AFTER_RECEIPT:
        raise SystemExit(9)


if __name__ == "__main__":
    main()
'''
_RUN_DIR = Path("runs/candidate")
_SRC_DIR = Path("src/candidate")


def _write_runner(
    root: Path,
    name: str,
    expression: str,
    *,
    scale: int = 1,
    failure: str | None = None,
) -> list[str]:
    """Install an independent evaluator without an Arena or Inventory Lab import."""
    evaluation = root / "evaluation"
    evaluation.mkdir(exist_ok=True)
    path = evaluation / name
    source = (
        _RUNNER_SOURCE.replace("SCORE_EXPRESSION", expression)
        .replace("EVALUATION_SCALE", str(scale))
        .replace("EVALUATION_FAIL_AFTER_RECEIPT", str(failure == "fail_after_receipt"))
    )
    path.write_text(source, encoding="utf-8")
    return [sys.executable, path.relative_to(root).as_posix()]


def _write_candidate(root: Path, run_dir: Path = _RUN_DIR) -> Path:
    """Publish a small numeric candidate in the fixed policy handoff."""
    bundle = root / run_dir / "policy-bundle"
    bundle.mkdir(parents=True)
    (bundle / "candidate.txt").write_text("1 2 3\n", encoding="utf-8")
    return bundle


def _service(root: Path, backend: EvaluationProcessBackend) -> SubagentService:
    """Build a subagent service whose evaluator runs real project processes."""
    return SubagentService(
        backends={"evaluator": backend},
        registry=Registry(root / "jobs", record_type=SubagentJob, key=lambda job: job.run_id),
        workspace_root=root,
    )


async def _dispatch(subagents: SubagentService, *, run_dir: Path = _RUN_DIR) -> SubagentJob:
    """Dispatch the evaluator with the same inputs as every other experiment stage."""
    return subagents.dispatch(
        "evaluator",
        messages=[ConversationMessage(author="user", content="Evaluate the exported candidate.")],
        experiment_id="experiment-1",
        run_dir=run_dir,
        src_dir=_SRC_DIR,
        report_path=run_dir / "report.md",
        plan_path=run_dir / "plan.md",
    )


async def _wait_for_completion(subagents: SubagentService, run_id: str) -> SubagentJob:
    """Wait for the service to persist the real subprocess's terminal status."""
    async with asyncio.timeout(10):
        while True:
            job = subagents.get_job(run_id)
            if job.finished_at is not None:
                return job
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("failure", [None, "fail_after_receipt"])
def test_project_evaluator_runs_without_inventory_lab(tmp_path: Path, failure: str | None) -> None:
    """Custom tools consume the fixed policy handoff and return metrics through the evaluator job."""
    runner = _write_runner(tmp_path, "custom evaluator.py", "sum(numbers)", scale=2, failure=failure)
    _write_candidate(tmp_path)

    async def run_test() -> None:
        subagents = _service(tmp_path, EvaluationProcessBackend(config=EvaluationConfig(runner=runner)))
        try:
            job = await _dispatch(subagents)
            finished = await _wait_for_completion(subagents, job.run_id)
        finally:
            await subagents.stop_all()

        request = EvaluationRequest.model_validate_json(finished.prompt)
        assert request.runner == runner
        assert (request.run_dir_path, request.src_dir_path) == (_RUN_DIR, _SRC_DIR)
        assert finished.launch_metadata["experiment_id"] == "experiment-1"
        assert finished.launch_metadata["evaluation_request_id"] == request.request_id
        assert finished.launch_metadata["evaluation_log_path"] == request.log_path.as_posix()
        assert "Project evaluator completed." in (tmp_path / request.log_path).read_text(encoding="utf-8")
        assert finished.return_code == (9 if failure else 0)
        if failure:
            assert finished.status is SubagentJobStatus.FAIL
            assert finished.metrics is None
            assert finished.response is not None and "code 9" in finished.response
        else:
            assert finished.status is SubagentJobStatus.DONE, finished.response
            assert finished.metrics == {"score": 12.0}
            assert json.loads(finished.response or "")["request_id"] == request.request_id

    asyncio.run(run_test())


def test_a_restart_recovers_an_evaluation_whose_exit_was_saved(tmp_path: Path) -> None:
    """The job keeps the exit code, so a restart finishes the run from its captured output without rerunning it."""
    runner = _write_runner(tmp_path, "recovered_evaluator.py", "sum(numbers)", scale=2)
    _write_candidate(tmp_path)
    config = EvaluationConfig(runner=runner)

    async def run_test() -> None:
        subagents = _service(tmp_path, EvaluationProcessBackend(config=config))
        try:
            finished = await _wait_for_completion(subagents, (await _dispatch(subagents)).run_id)
        finally:
            await subagents.stop_all()
        # Arena stopped after the process exited, before the job's ending was saved.
        interrupted = finished.model_copy(update={
            "status": SubagentJobStatus.RUNNING, "finished_at": None, "response": None, "metrics": None,
        })
        Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda job: job.run_id).save(interrupted)

        restarted = _service(tmp_path, EvaluationProcessBackend(config=config))
        await restarted.reconcile()

        recovered = restarted.get_job(finished.run_id)
        assert recovered.status is SubagentJobStatus.DONE
        assert recovered.metrics == {"score": 12.0}
        assert recovered.response == finished.response

    asyncio.run(run_test())


def test_evaluator_invocation_starts_after_dispatch_returns(tmp_path: Path) -> None:
    """The caller can persist the accepted attempt before the process launches."""
    runner = _write_runner(tmp_path, "observed_evaluator.py", "sum(numbers)")
    _write_candidate(tmp_path)
    caller_saved: list[str] = []
    observed: list[str] = []

    class ObservedEvaluationBackend(EvaluationProcessBackend):
        """Inspect the caller's state at the execution boundary."""

        async def invoke(self, job: SubagentJob) -> SubagentTurnResult:
            """Require the caller's save of this exact attempt before launching."""
            assert caller_saved == [EvaluationRequest.model_validate_json(job.prompt).request_id]
            observed.append(job.run_id)
            return await super().invoke(job)

    async def run_test() -> None:
        subagents = _service(tmp_path, ObservedEvaluationBackend(config=EvaluationConfig(runner=runner)))
        try:
            job = await _dispatch(subagents)
            # No await separates scheduling from the caller's own save.
            caller_saved.append(str(job.launch_metadata["evaluation_request_id"]))
            finished = await _wait_for_completion(subagents, job.run_id)
        finally:
            await subagents.stop_all()

        assert finished.status is SubagentJobStatus.DONE, finished.response
        assert observed == [job.run_id]

    asyncio.run(run_test())


def test_stopping_an_accepted_evaluation_before_it_starts_launches_nothing(tmp_path: Path) -> None:
    """A caller that cannot save the accepted attempt stops it before any process runs."""
    runner = _write_runner(tmp_path, "cancelled_evaluator.py", "sum(numbers)")
    bundle = _write_candidate(tmp_path)
    invoked: list[str] = []

    class ObservedEvaluationBackend(EvaluationProcessBackend):
        """Record whether execution passes the invocation boundary."""

        async def invoke(self, job: SubagentJob) -> SubagentTurnResult:
            invoked.append(job.run_id)
            return await super().invoke(job)

    async def run_test() -> None:
        subagents = _service(tmp_path, ObservedEvaluationBackend(config=EvaluationConfig(runner=runner)))
        try:
            job = await _dispatch(subagents)
            await subagents.stop_run(job.run_id)
            await asyncio.sleep(0)

            assert subagents.get_job(job.run_id).status is SubagentJobStatus.CANCELLED
            assert invoked == []
            assert not (bundle.parent / "results").exists()
            assert not list(bundle.parent.glob("evaluation-*.log"))
        finally:
            await subagents.stop_all()

    asyncio.run(run_test())


def test_evaluator_still_cancels_owned_process_after_bundle_becomes_symlink(tmp_path: Path) -> None:
    """Input validation cannot prevent cleanup of an already running evaluator."""
    runner = _write_runner(tmp_path, "waiting_evaluator.py", "sum(numbers)")
    script = tmp_path / "evaluation/waiting_evaluator.py"
    script.write_text(
        "from pathlib import Path\nimport time\n"
        "Path('worker-ready').touch()\n"
        "while True:\n    time.sleep(0.01)\n",
        encoding="utf-8",
    )
    _write_candidate(tmp_path)
    request = EvaluationRequest(
        request_id="process-attempt",
        run_dir_path=_RUN_DIR,
        src_dir_path=_SRC_DIR,
        runner=runner,
        log_path=_RUN_DIR / "evaluation-process-attempt.log",
    )

    async def run_test() -> None:
        """Introduce a forbidden link during execution and stop the owned process."""
        backend = EvaluationProcessBackend()
        backend.set_workspace_root(tmp_path)
        thread_id = await backend.new()
        task = asyncio.create_task(backend.prompt(thread_id, request.model_dump_json()))
        try:
            async with asyncio.timeout(5):
                while not (tmp_path / "worker-ready").exists():
                    await asyncio.sleep(0.01)
            bundle = tmp_path / request.run_dir_path / "policy-bundle"
            actual = tmp_path / "stored-model"
            bundle.rename(actual)
            bundle.symlink_to(actual, target_is_directory=True)

            await backend.stop(thread_id)

            result = await task
            assert result.state == "cancelled"
            assert result.metrics is None
            assert backend.status().state == "idle"
        finally:
            await backend.close()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run_test())


def test_each_evaluation_snapshots_its_configured_runner_in_a_fresh_request(tmp_path: Path) -> None:
    """Changing only the configured runner selects another implementation; earlier attempts are kept."""
    runners = [
        _write_runner(tmp_path, "sum_evaluator.py", "sum(numbers)"),
        _write_runner(tmp_path, "max_evaluator.py", "max(numbers)"),
    ]
    _write_candidate(tmp_path)

    async def run_test() -> None:
        finished = []
        for runner in runners:
            subagents = _service(tmp_path, EvaluationProcessBackend(config=EvaluationConfig(runner=runner)))
            try:
                job = await _dispatch(subagents)
                finished.append(await _wait_for_completion(subagents, job.run_id))
            finally:
                await subagents.stop_all()

        requests = [EvaluationRequest.model_validate_json(job.prompt) for job in finished]
        assert [request.runner for request in requests] == runners
        assert requests[0].request_id != requests[1].request_id
        assert requests[0].log_path != requests[1].log_path
        assert [job.metrics for job in finished] == [{"score": 6.0}, {"score": 3.0}]
        # Each attempt keeps its own job and evidence.
        assert {job.run_id for job in _service(tmp_path, EvaluationProcessBackend()).list_jobs()} == {
            job.run_id for job in finished
        }

    asyncio.run(run_test())


@pytest.mark.parametrize("response_kind", ["valid", "invalid_json", "wrong_attempt"])
def test_custom_runner_controls_inputs_and_returns_json(tmp_path: Path, response_kind: str) -> None:
    """A runner can use source and run files and return metrics without any policy bundle."""
    script = tmp_path / "custom_runner.py"
    script.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "run, src = map(Path, sys.argv[-2:])\n"
        "assert run.is_absolute() and src.is_absolute()\n"
        "assert str(run) == os.environ['ARENA_RUN_DIR']\n"
        "assert str(src) == os.environ['ARENA_SRC_DIR']\n"
        "assert not (run / 'policy-bundle').exists()\n"
        "score = int((src / 'input.txt').read_text()) + int((run / 'model.txt').read_text())\n"
        "request_id = os.environ['ARENA_EVALUATION_REQUEST_ID']\n"
        "if sys.argv[1] == 'wrong_attempt': request_id = 'older-attempt'\n"
        "print('Evaluating custom files', file=sys.stderr)\n"
        "print('invalid' if sys.argv[1] == 'invalid_json' else json.dumps({\n"
        "    'status': 'complete', 'request_id': request_id, 'metrics': {'score': score},\n"
        "}))\n",
    )
    (tmp_path / _SRC_DIR).mkdir(parents=True)
    (tmp_path / _SRC_DIR / "input.txt").write_text("4")
    (tmp_path / _RUN_DIR).mkdir(parents=True)
    (tmp_path / _RUN_DIR / "model.txt").write_text("5")

    async def run_test() -> None:
        runner = [sys.executable, str(script), response_kind]
        subagents = _service(tmp_path, EvaluationProcessBackend(config=EvaluationConfig(runner=runner)))
        try:
            job = await _dispatch(subagents)
            finished = await _wait_for_completion(subagents, job.run_id)
        finally:
            await subagents.stop_all()

        request = EvaluationRequest.model_validate_json(finished.prompt)
        assert "Evaluating custom files" in (tmp_path / request.log_path).read_text(encoding="utf-8")
        if response_kind == "valid":
            assert finished.status is SubagentJobStatus.DONE
            assert finished.metrics == {"score": 9.0}
            assert '"score": 9' in (finished.response or "")
        else:
            assert finished.status is SubagentJobStatus.FAIL
            assert finished.metrics is None
            reason = "older-attempt" if response_kind == "wrong_attempt" else "not a complete JSON evaluation result"
            assert reason in (finished.response or "")

    asyncio.run(run_test())
