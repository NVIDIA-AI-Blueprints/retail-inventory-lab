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
from inventory_arena.services.subagents import SubagentJob, SubagentJobStatus, SubagentService

_RUNNER_SOURCE = '''\
"""Evaluate a numeric candidate using an independent project's scoring rule."""

import hashlib
import json
import sys
from pathlib import Path

SCALE = EVALUATION_SCALE
WRONG_INPUTS = EVALUATION_WRONG_INPUTS
FAIL_AFTER_RECEIPT = EVALUATION_FAIL_AFTER_RECEIPT


def main():
    """Compute actual input identities and publish the standard result envelope."""
    request_path, output_directory = map(Path, sys.argv[-2:])
    assert request_path.is_absolute() and output_directory.is_absolute()
    request = json.loads(request_path.read_text(encoding="utf-8"))
    evaluation_path = Path(request["evaluation_path"])
    candidate = Path(request["inputs"]["candidate"])
    numbers = [float(value) for value in candidate.read_text().split()]
    score = SCORE_EXPRESSION * SCALE
    files = {candidate, *evaluation_path.rglob("*")}
    hashes = {
        path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files if path.is_file() and "__pycache__" not in path.parts
    }
    output_directory.mkdir(parents=True, exist_ok=False)
    (output_directory / "summary.txt").write_text(str(score), encoding="utf-8")
    receipt = {
        "schema_version": 1,
        "request_id": request["request_id"],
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
def test_project_evaluator_runs_without_inventory_lab(tmp_path: Path, failure: str | None) -> None:
    """Custom tools use project constants, named inputs, and managed results."""
    runner = _write_runner(tmp_path, "custom evaluator.py", "sum(numbers)", scale=2, failure=failure)
    (tmp_path / "candidate.txt").write_text("1 2 3\n", encoding="utf-8")

    async def run_test() -> None:
        """Drive evaluation and finalization through the owning services."""
        subagents = SubagentService(
            backends={},
            registry=Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda job: job.run_id),
            workspace_root=tmp_path,
        )
        experiments = ExperimentService(
            registry=Registry(tmp_path / "experiments", record_type=Experiment, key=lambda experiment: experiment.id),
            repo_root=tmp_path,
            subagents=subagents,
            metric_catalog=_metric_catalog(),
            evaluation_config=EvaluationConfig(runner=runner),
        )
        experiment = experiments.create(name="Custom evaluation", slug="custom-evaluation")
        experiments.set_status(experiment.id, ExperimentStatus.DEVELOP)
        assert experiment.report_md_path is not None
        report = experiments.artifact_path(experiment.report_md_path)
        report.write_text("# Frozen candidate\n", encoding="utf-8")
        original_report = report.read_bytes()
        try:
            job = await experiments.dispatch(
                experiment.id, "evaluator", inputs={"candidate": "candidate.txt"},
            )
            finished = await _wait_for_completion(subagents, job.run_id)
            spec = experiments.get(experiment.id).evaluation
            assert spec is not None
            expected_status = SubagentJobStatus.FAIL if failure else SubagentJobStatus.DONE
            assert finished.status is expected_status, finished.response
            assert finished.subagent == "evaluator"
            request = json.loads(experiments.artifact_path(spec.request_path).read_text(encoding="utf-8"))
            assert request["runner"] == runner
            assert request["inputs"] == {"candidate": "candidate.txt"}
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


def test_replacing_evaluator_preserves_previous_attempt(tmp_path: Path) -> None:
    """Changing only the configured runner selects another implementation."""
    (tmp_path / "candidate.txt").write_text("1 2 3\n", encoding="utf-8")
    runners = [
        _write_runner(tmp_path, "sum_evaluator.py", "sum(numbers)"),
        _write_runner(tmp_path, "max_evaluator.py", "max(numbers)"),
    ]

    async def run_test() -> None:
        """Use the same project and registry with two unrelated evaluator commands."""
        subagents = SubagentService(
            backends={},
            registry=Registry(tmp_path / "jobs", record_type=SubagentJob, key=lambda job: job.run_id),
            workspace_root=tmp_path,
        )
        registry = Registry(tmp_path / "experiments", record_type=Experiment, key=lambda experiment: experiment.id)
        previous_id = None
        specs = []
        try:
            for index, runner in enumerate(runners):
                experiments = ExperimentService(
                    registry=registry, repo_root=tmp_path, subagents=subagents,
                    evaluation_config=EvaluationConfig(runner=runner), metric_catalog=_metric_catalog(),
                )
                experiment = experiments.create(name=f"Tool {index}", slug=f"tool-{index}", parent_id=previous_id)
                previous_id = experiment.id
                experiments.set_status(experiment.id, ExperimentStatus.DEVELOP)
                assert experiment.report_md_path is not None
                experiments.artifact_path(experiment.report_md_path).write_text("# Candidate\n", encoding="utf-8")
                job = await experiments.dispatch(
                    experiment.id, "evaluator", inputs={"candidate": "candidate.txt"},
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
            await subagents.stop_all()

    asyncio.run(run_test())
