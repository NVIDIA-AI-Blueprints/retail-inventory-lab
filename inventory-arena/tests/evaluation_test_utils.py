# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluation evidence fixtures for tests of downstream Arena behavior."""

from __future__ import annotations

import json
from pathlib import Path

from inventory_arena.services.experiments import Experiment, ExperimentService, ExperimentStatus
from inventory_arena.services.experiments.models import MetricValue
from inventory_arena.services.registry import Registry
from inventory_arena.services.subagents import SubagentJob, SubagentJobStatus
from inventory_arena.services.subagents.backends.evaluation.contract import EvaluationRequest


def record_evaluation(
    service: ExperimentService,
    registry: Registry[Experiment],
    experiment_id: str,
    metrics: dict[str, MetricValue],
    *,
    jobs: dict[str, SubagentJob],
) -> EvaluationRequest:
    """Seed a valid evaluation pending review without running a simulator or worker.

    API and metric integration tests exercise consumers of completed evaluations.
    The caller retains the fixture registry so setup can persist worker evidence
    without exposing production registry access or mocking finalization checks.
    The experiment waits in Judge with the metrics as provisional, so finalizing
    SUCCESS promotes them.
    """
    experiment = service.get(experiment_id)
    assert experiment.run_dir_path is not None
    candidate = experiment.run_dir_path / "fixture-candidate.txt"
    evaluation_path = Path("evaluation")
    evaluation = service.artifact_path(evaluation_path)
    evaluation.mkdir(exist_ok=True)
    service.artifact_path(candidate).write_text("candidate\n", encoding="utf-8")
    (evaluation / "run.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    result_path = experiment.run_dir_path / "fixture-evaluation" / "evaluation.json"
    assert experiment.src_dir_path is not None
    spec = EvaluationRequest(
        request_id=f"fixture-{experiment_id}",
        run_dir_path=experiment.run_dir_path,
        src_dir_path=experiment.src_dir_path,
        runner=["fixture-evaluator"],
        log_path=result_path.parent.with_suffix(".log"),
    )
    receipt = {
        "status": "complete",
        "request_id": spec.request_id,
        "schema_version": 1,
        "metrics": metrics,
    }
    result_path = service.artifact_path(result_path)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(receipt), encoding="utf-8")
    experiment.evaluation = spec
    experiment.provisional_metrics = dict(metrics)
    registry.save(experiment)
    service.set_status(experiment_id, ExperimentStatus.JUDGE)
    job = SubagentJob(
        subagent="evaluator",
        status=SubagentJobStatus.DONE,
        prompt=spec.model_dump_json(),
        response=json.dumps(receipt),
        launch_metadata={
            "experiment_id": experiment_id,
            "experiment_job_role": "evaluator",
            "evaluation_request_id": spec.request_id,
        },
    )
    jobs[job.run_id] = job
    return spec
