# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise interchangeable evaluators through real managed processes."""

from __future__ import annotations

import asyncio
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
from inventory_arena.services.subagents.backends.evaluation.contract import EvaluationRequest, evaluation_input_hashes

_RUNNER_SOURCE = '''\
"""Evaluate a numeric candidate using an independent project's scoring rule."""

import hashlib
import json
import os
import sys
from pathlib import Path

SCALE = EVALUATION_SCALE
WRONG_INPUTS = EVALUATION_WRONG_INPUTS
FAIL_AFTER_RECEIPT = EVALUATION_FAIL_AFTER_RECEIPT


def main():
    """Compute actual input identities and publish the standard result envelope."""
    assert len(sys.argv) == 2
    run_directory = Path(sys.argv[1])
    output_directory = Path(os.environ["ARENA_EVALUATION_OUTPUT_DIR"])
    assert run_directory.is_absolute() and output_directory.is_absolute()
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
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == os.environ["ARENA_EVALUATION_INPUT_DIGEST"]
    output_directory.mkdir(parents=True, exist_ok=False)
    (output_directory / "summary.txt").write_text(str(score), encoding="utf-8")
    receipt = {
        "schema_version": 1,
        "request_id": os.environ["ARENA_EVALUATION_REQUEST_ID"],
        "status": "complete",
        "input_hashes": {} if WRONG_INPUTS else hashes,
        "metrics": {"score": score},
        "artifacts": {"summary": "summary.txt"},
        "metadata": {"evaluator": Path(__file__).name},
    }
    (output_directory / "evaluation.json").write_text(json.dumps(receipt), encoding="utf-8")
    print("Project evaluator completed.", flush=True)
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
        .replace("EVALUATION_WRONG_INPUTS", str(failure == "wrong_inputs"))
        .replace("EVALUATION_FAIL_AFTER_RECEIPT", str(failure == "fail_after_receipt"))
    )
    path.write_text(source, encoding="utf-8")
    return [sys.executable, path.relative_to(root).as_posix()]


async def _wait_for_completion(subagents: SubagentService, run_id: str) -> SubagentJob:
    """Wait for the service to persist the real subprocess's terminal status."""
    async with asyncio.timeout(10):
        while True:
            job = subagents.get_job(run_id)
            if job.finished_at is not None:
                return job
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("failure", [None, "fail_after_receipt", "wrong_inputs"])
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
            assert not experiments.artifact_path(spec.request_path).exists()
            request = spec.model_dump(mode="json")
            assert request["runner"] == runner
            assert request["inputs"] == {"policy_bundle": f"{experiment.run_dir_path}/policy-bundle"}
            assert request["evaluation_path"] == "evaluation"
            assert "config_path" not in request
            assert "argv" not in request
            assert "Project evaluator completed." in experiments.artifact_path(spec.log_path).read_text()
            assert report.read_bytes() == original_report
            if failure:
                with pytest.raises(ExperimentActionRejectedError, match="Invalid evaluation evidence"):
                    experiments.finalize(experiment.id, status=ExperimentStatus.SUCCESS, metrics={"score": 12})
                assert experiments.get(experiment.id).status is ExperimentStatus.EVALUATE
            else:
                completed = experiments.finalize(experiment.id, status=ExperimentStatus.SUCCESS, metrics={"score": 12})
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
            assert job.launch_metadata["evaluation_result_path"] == request.result_path.as_posix()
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


@pytest.mark.parametrize("failed_save", ["pointer", "status"])
def test_failed_attempt_persistence_cancels_evaluation_before_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_save: str,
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
        if record.evaluation is not None and (
            failed_save == "pointer" or record.status is ExperimentStatus.EVALUATE
        ):
            raise OSError(f"evaluation {failed_save} write failed")
        save_experiment(record)

    async def run_test() -> None:
        """Allow scheduled tasks to run after the failed dispatch is handled."""
        try:
            with pytest.raises(OSError, match=f"evaluation {failed_save} write failed"):
                await experiments.dispatch(experiment.id, "evaluator")
            await asyncio.sleep(0)

            jobs = subagents.list_jobs()
            assert len(jobs) == 1
            assert jobs[0].status is SubagentJobStatus.CANCELLED
            assert invoked_run_ids == []
            current = experiments.get(experiment.id)
            assert current.status is ExperimentStatus.DEVELOP
            if failed_save == "pointer":
                assert current.evaluation is None
            else:
                assert current.evaluation == EvaluationRequest.model_validate_json(jobs[0].prompt)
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
    inputs = {"policy_bundle": bundle_path}
    return EvaluationRequest(
        request_id="portable-bundle",
        run_dir_path=run_dir,
        inputs=inputs,
        input_hashes=evaluation_input_hashes(root, Path("evaluation"), inputs, run_dir_path=run_dir),
        runner=runner,
        result_path=bundle_path / "eval/portable-bundle/evaluation.json",
        log_path=run_dir / "evaluation-portable-bundle.log",
    )


@pytest.mark.parametrize("link", ["bundle", "ancestor", "file"])
def test_evaluator_rejects_bundle_symlink_added_before_process_launch(tmp_path: Path, link: str) -> None:
    """A frozen request is checked again before any subprocess or output is created."""
    runner = _write_runner(tmp_path, "custom evaluator.py", "sum(numbers)")
    request = _fixed_backend_request(tmp_path, runner)
    bundle = tmp_path / request.inputs["policy_bundle"]
    if link in {"bundle", "ancestor"}:
        linked_path = bundle if link == "bundle" else bundle.parent
        actual = tmp_path / "stored-model"
        linked_path.rename(actual)
        linked_path.symlink_to(actual, target_is_directory=True)
    else:
        (bundle / "linked-candidate.txt").symlink_to("candidate.txt")

    async def run_test() -> None:
        """Bypass dispatch to verify the managed process backend owns its checks."""
        backend = EvaluationProcessBackend()
        backend.set_workspace_root(tmp_path)
        thread_id = await backend.new()
        try:
            with pytest.raises(ValueError, match="must not contain symlinks"):
                await backend.prompt(thread_id, request.model_dump_json())
            assert backend.status().state == "idle"
            assert not (tmp_path / request.result_path).exists()
            assert not (tmp_path / request.log_path).exists()
        finally:
            await backend.close()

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
            bundle = tmp_path / request.inputs["policy_bundle"]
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
                completed = experiments.finalize(
                    experiment.id, status=ExperimentStatus.SUCCESS, metrics={"score": score},
                )
                assert completed.metrics == {"score": score}
            assert [spec.runner for spec in specs] == runners
            assert specs[0].request_id != specs[1].request_id
        finally:
            for subagents in subagent_services:
                await subagents.stop_all()

    asyncio.run(run_test())
