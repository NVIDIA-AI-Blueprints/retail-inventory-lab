# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise interchangeable evaluators through real managed processes."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from inventory_arena.config import EvaluationConfig, MetricCatalog, MetricDefinition
from inventory_arena.services.experiments import (
    Experiment,
    ExperimentActionRejectedError,
    ExperimentService,
    ExperimentStatus,
)
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import SubagentJob, SubagentJobStatus, SubagentService, SubagentTurnResult
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessBackend
from inventory_arena.services.subagents.backends.evaluation.contract import EvaluationRequest
from inventory_arena.services.subagents.events import JobEnd
from inventory_arena.services.subagents.runner import job_event_payload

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


def _metric_catalog() -> MetricCatalog:
    """Choose a metric unrelated to inventory simulation."""
    return MetricCatalog(metrics=[MetricDefinition(
        key="score", label="Score", format="number", direction="maximize", display_order=0, leaderboard_priority=1,
    )])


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


async def _advance(experiments: ExperimentService, job: SubagentJob) -> None:
    """Apply Arena's progression to a finished evaluation.

    These services configure no judge or developer, so a valid result waits in
    a blocked Judge stage with provisional metrics, and an invalid one is
    blocked on its way back to development.
    """
    experiments.start_progression()
    await experiments.handle_events(JobEnd(job_event_payload(job)))


async def _wait_for_completion(subagents: SubagentService, run_id: str) -> SubagentJob:
    """Wait for the service to persist the real subprocess's terminal status."""
    async with asyncio.timeout(10):
        while True:
            job = subagents.get_job(run_id)
            if job.finished_at is not None:
                return job
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("failure", [None, "fail_after_receipt"])
def test_project_evaluator_runs_without_inventory_lab(
    tmp_path: Path, failure: str | None,
) -> None:
    """Custom tools consume the fixed policy handoff and produce managed results."""
    runner = _write_runner(tmp_path, "custom evaluator.py", "sum(numbers)", scale=2, failure=failure)

    async def run_test() -> None:
        """Drive evaluation and finalization through the owning services."""
        subagents = SubagentService(
            backends={},
            registry=Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda job: job.run_id),
            workspace_root=tmp_path,
            evaluation_config=EvaluationConfig(runner=runner),
        )
        experiments = ExperimentService(
            registry=Registry(tmp_path / "experiments", record_type=Experiment, key=lambda experiment: experiment.id),
            repo_root=tmp_path,
            subagents=subagents,
            metric_catalog=_metric_catalog(),
        )
        experiment = experiments.create(name="Custom evaluation", slug="custom-evaluation")
        experiments.set_status(experiment.id, ExperimentStatus.DEVELOP)
        assert experiment.run_dir_path is not None
        bundle = experiments.artifact_path(experiment.run_dir_path / "policy-bundle")
        bundle.mkdir()
        (bundle / "candidate.txt").write_text("1 2 3\n", encoding="utf-8")
        assert experiment.report_md_path is not None
        report = experiments.artifact_path(experiment.report_md_path)
        report.write_text("# Frozen candidate\n", encoding="utf-8")
        original_report = report.read_bytes()
        try:
            job = await experiments.dispatch(
                experiment.id, "evaluator",
            )
            finished = await _wait_for_completion(subagents, job.run_id)
            spec = experiments.get(experiment.id).evaluation
            assert spec is not None
            expected_status = SubagentJobStatus.FAIL if failure else SubagentJobStatus.DONE
            assert finished.status is expected_status, finished.response
            assert finished.subagent == "evaluator"
            request = spec.model_dump(mode="json")
            assert request["runner"] == runner
            assert request["run_dir_path"] == str(experiment.run_dir_path)
            assert request["src_dir_path"] == str(experiment.src_dir_path)
            assert "input_hashes" not in request
            assert "Project evaluator completed." in experiments.artifact_path(spec.log_path).read_text()
            assert report.read_bytes() == original_report
            message = experiments.get_messages(experiment.id)[-1]
            assert message.author == "evaluator"
            assert message.run_id == finished.run_id
            if failure:
                assert message.content.startswith("The evaluation failed:\n\n```text\n")
                assert "Project evaluator completed." in message.content
                await _advance(experiments, finished)
                current = experiments.get(experiment.id)
                assert current.provisional_metrics == {}
                assert current.block is not None and current.block.retry_role == "developer"
                with pytest.raises(ExperimentActionRejectedError, match="valid evaluation pending review"):
                    experiments.finalize(experiment.id, status=ExperimentStatus.SUCCESS)
            else:
                assert message.content == (
                    "The evaluation completed successfully:\n\n```json\n"
                    + json.dumps(json.loads(finished.response or ""), indent=2)
                    + "\n```"
                )
                await _advance(experiments, finished)
                assert experiments.get(experiment.id).provisional_metrics == {"score": 12}
                completed = experiments.finalize(experiment.id, status=ExperimentStatus.SUCCESS)
                assert completed.status is ExperimentStatus.SUCCESS
                assert completed.metrics == {"score": 12}
        finally:
            await subagents.stop_all()

    asyncio.run(run_test())


def test_evaluator_invocation_observes_persisted_experiment_attempt(tmp_path: Path) -> None:
    """Scheduled execution starts after the caller persists its accepted attempt."""
    runner = _write_runner(tmp_path, "observed_evaluator.py", "sum(numbers)")
    observed_run_ids: list[str] = []

    class ObservedEvaluationBackend(EvaluationProcessBackend):
        """Inspect durable experiment state at the execution boundary."""

        async def invoke(self, job: SubagentJob) -> SubagentTurnResult:
            """Require the exact request and lifecycle state before launching."""
            request = EvaluationRequest.model_validate_json(job.prompt)
            stored = Registry(
                tmp_path / "experiments", record_type=Experiment, key=lambda record: record.id,
            ).get(experiment.id)
            assert stored is not None
            assert stored.status is ExperimentStatus.EVALUATE
            assert stored.evaluation == request
            assert job.launch_metadata["experiment_id"] == experiment.id
            assert job.launch_metadata["run_dir"] == experiment.run_dir_path.as_posix()
            assert job.launch_metadata["evaluation_request_id"] == request.request_id
            assert request.src_dir_path == experiment.src_dir_path
            observed_run_ids.append(job.run_id)
            return await super().invoke(job)

    async def run_test() -> None:
        """Use the real scheduler and process runner to exercise task ordering."""
        try:
            job = await experiments.dispatch(experiment.id, "evaluator")
            finished = await _wait_for_completion(subagents, job.run_id)

            assert finished.status is SubagentJobStatus.DONE, finished.response
            assert observed_run_ids == [job.run_id]
        finally:
            await subagents.stop_all()

    backend = ObservedEvaluationBackend(config=EvaluationConfig(runner=runner))
    subagents = SubagentService(
        backends={"evaluator": backend},
        registry=Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda job: job.run_id),
        workspace_root=tmp_path,
    )
    experiments = ExperimentService(
        registry=Registry(tmp_path / "experiments", record_type=Experiment, key=lambda record: record.id),
        repo_root=tmp_path,
        subagents=subagents,
        metric_catalog=_metric_catalog(),
    )
    experiment = experiments.create(name="Observed evaluation", slug="observed-evaluation")
    experiments.set_status(experiment.id, ExperimentStatus.DEVELOP)
    assert experiment.run_dir_path is not None
    bundle = experiments.artifact_path(experiment.run_dir_path / "policy-bundle")
    bundle.mkdir()
    (bundle / "candidate.txt").write_text("1 2 3\n", encoding="utf-8")
    asyncio.run(run_test())


def test_failed_attempt_persistence_cancels_evaluation_before_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scheduled evaluator cannot execute without its experiment receipt pointer."""
    runner = _write_runner(tmp_path, "cancelled_evaluator.py", "sum(numbers)")
    invoked_run_ids: list[str] = []

    class ObservedEvaluationBackend(EvaluationProcessBackend):
        """Record whether execution passes the invocation boundary."""

        async def invoke(self, job: SubagentJob) -> SubagentTurnResult:
            """Expose a launch that would outlive a failed experiment update."""
            invoked_run_ids.append(job.run_id)
            return await super().invoke(job)

    def fail_attempt_save(record: Experiment) -> None:
        """Leave the job store writable while failing the experiment update."""
        if record.status is ExperimentStatus.EVALUATE:
            raise OSError("experiment write failed")
        save_experiment(record)

    async def run_test() -> None:
        """Allow scheduled tasks to run after the failed dispatch is handled."""
        try:
            with pytest.raises(OSError, match="experiment write failed"):
                await experiments.dispatch(experiment.id, "evaluator")
            await asyncio.sleep(0)

            jobs = subagents.list_jobs()
            assert len(jobs) == 1
            assert jobs[0].status is SubagentJobStatus.CANCELLED
            assert invoked_run_ids == []
            assert experiments.get(experiment.id) == before
            assert not (bundle / "eval").exists()
            assert not list(bundle.parent.glob("evaluation-*.log"))
        finally:
            await subagents.stop_all()

    backend = ObservedEvaluationBackend(config=EvaluationConfig(runner=runner))
    subagents = SubagentService(
        backends={"evaluator": backend},
        registry=Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda job: job.run_id),
        workspace_root=tmp_path,
    )
    registry = Registry(tmp_path / "experiments", record_type=Experiment, key=lambda record: record.id)
    experiments = ExperimentService(registry=registry, repo_root=tmp_path, subagents=subagents)
    experiment = experiments.create(name="Cancelled evaluation", slug="cancelled-evaluation")
    experiments.set_status(experiment.id, ExperimentStatus.DEVELOP)
    before = experiments.get(experiment.id)
    assert experiment.run_dir_path is not None
    bundle = experiments.artifact_path(experiment.run_dir_path / "policy-bundle")
    bundle.mkdir()
    (bundle / "candidate.txt").write_text("1 2 3\n", encoding="utf-8")
    save_experiment = registry.save
    monkeypatch.setattr(registry, "save", fail_attempt_save)
    asyncio.run(run_test())


def _fixed_backend_request(root: Path, runner: list[str]) -> EvaluationRequest:
    """Freeze a small real bundle for direct process boundary checks."""
    run_dir = Path("runs/candidate")
    bundle_path = run_dir / "policy-bundle"
    bundle = root / bundle_path
    bundle.mkdir(parents=True)
    (bundle / "candidate.txt").write_text("1 2 3\n", encoding="utf-8")
    return EvaluationRequest(
        request_id="process-attempt",
        run_dir_path=run_dir,
        src_dir_path=Path("src/candidate"),
        runner=runner,
        log_path=run_dir / "evaluation-process-attempt.log",
    )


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
    request = _fixed_backend_request(tmp_path, runner)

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
            assert await backend.job_status(thread_id) is SubagentJobStatus.CANCELLED
            assert backend.status().state == "idle"
        finally:
            await backend.close()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run_test())


def test_replacing_evaluator_preserves_previous_attempt(tmp_path: Path) -> None:
    """Changing only the configured runner selects another implementation."""
    runners = [
        _write_runner(tmp_path, "sum_evaluator.py", "sum(numbers)"),
        _write_runner(tmp_path, "max_evaluator.py", "max(numbers)"),
    ]

    async def run_test() -> None:
        """Use the same project and registry with two unrelated evaluator commands."""
        subagent_services = []
        registry = Registry(tmp_path / "experiments", record_type=Experiment, key=lambda experiment: experiment.id)
        previous_id = None
        specs = []
        try:
            for index, runner in enumerate(runners):
                subagents = SubagentService(
                    backends={},
                    registry=Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda job: job.run_id),
                    workspace_root=tmp_path,
                    evaluation_config=EvaluationConfig(runner=runner),
                )
                subagent_services.append(subagents)
                experiments = ExperimentService(
                    registry=registry, repo_root=tmp_path, subagents=subagents,
                    metric_catalog=_metric_catalog(),
                )
                experiment = experiments.create(name=f"Tool {index}", slug=f"tool-{index}", parent_id=previous_id)
                previous_id = experiment.id
                experiments.set_status(experiment.id, ExperimentStatus.DEVELOP)
                assert experiment.run_dir_path is not None
                bundle = experiments.artifact_path(experiment.run_dir_path / "policy-bundle")
                bundle.mkdir()
                (bundle / "candidate.txt").write_text("1 2 3\n", encoding="utf-8")
                assert experiment.report_md_path is not None
                experiments.artifact_path(experiment.report_md_path).write_text("# Candidate\n", encoding="utf-8")
                job = await experiments.dispatch(
                    experiment.id, "evaluator",
                )
                finished = await _wait_for_completion(subagents, job.run_id)
                assert finished.status is SubagentJobStatus.DONE, finished.response
                spec = experiments.get(experiment.id).evaluation
                assert spec is not None
                specs.append(spec)
                score = 6 if index == 0 else 3
                await _advance(experiments, finished)
                completed = experiments.finalize(experiment.id, status=ExperimentStatus.SUCCESS)
                assert completed.metrics == {"score": score}
            assert [spec.runner for spec in specs] == runners
            assert specs[0].request_id != specs[1].request_id
        finally:
            for subagents in subagent_services:
                await subagents.stop_all()

    asyncio.run(run_test())


@pytest.mark.parametrize("response_kind", ["valid", "invalid_json", "wrong_attempt"])
def test_custom_runner_controls_inputs_and_returns_json(tmp_path: Path, response_kind: str) -> None:
    """A runner can use source/run files and return metrics without any policy bundle."""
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

    async def run_test() -> None:
        subagents = SubagentService(
            backends={},
            registry=Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda job: job.run_id),
            workspace_root=tmp_path,
            evaluation_config=EvaluationConfig(runner=[sys.executable, str(script), response_kind]),
        )
        experiments = ExperimentService(
            registry=Registry(tmp_path / "experiments", record_type=Experiment, key=lambda item: item.id),
            repo_root=tmp_path, subagents=subagents, metric_catalog=_metric_catalog(),
        )
        experiment = experiments.create(name="Custom tool", slug="custom-tool")
        assert experiment.run_dir_path is not None and experiment.report_md_path is not None
        experiments.artifact_path(experiment.src_dir_path / "input.txt").write_text("4")
        experiments.artifact_path(experiment.run_dir_path / "model.txt").write_text("5")
        experiments.artifact_path(experiment.report_md_path).write_text("# Evaluated custom model\n")
        experiments.set_status(experiment.id, ExperimentStatus.DEVELOP)
        try:
            job = await experiments.dispatch(experiment.id, "evaluator")
            finished = await _wait_for_completion(subagents, job.run_id)
            assert finished.status is SubagentJobStatus.DONE
            spec = experiments.get(experiment.id).evaluation
            assert spec is not None
            assert "Evaluating custom files" in experiments.artifact_path(spec.log_path).read_text()
            await _advance(experiments, finished)
            if response_kind == "valid":
                assert finished.response is not None
                assert '"score": 9' in finished.response
                completed = experiments.finalize(experiment.id, status=ExperimentStatus.SUCCESS)
                assert completed.metrics == {"score": 9}
            else:
                current = experiments.get(experiment.id)
                assert current.provisional_metrics == {}
                assert current.block is not None and "invalid result" in current.block.reason
                with pytest.raises(ExperimentActionRejectedError, match="valid evaluation pending review"):
                    experiments.finalize(experiment.id, status=ExperimentStatus.SUCCESS)
        finally:
            await subagents.stop_all()

    asyncio.run(run_test())
