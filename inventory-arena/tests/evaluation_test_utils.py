# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluation evidence fixtures for tests of downstream Arena behavior."""

from __future__ import annotations

import json
from pathlib import Path

from inventory_arena.services.experiments import Experiment, ExperimentService, ExperimentStatus
from inventory_arena.services.experiments.evaluation import (
    EvaluationSpec,
    evaluation_input_hashes,
    file_sha256,
)
from inventory_arena.services.experiments.models import MetricValue
from inventory_arena.services.registry import Registry


def record_evaluation(
    service: ExperimentService,
    registry: Registry[Experiment],
    experiment_id: str,
    metrics: dict[str, MetricValue],
) -> EvaluationSpec:
    """Seed completed evaluation evidence without running a simulator or worker.

    API and metric integration tests exercise consumers of completed evaluations.
    The caller retains the fixture registry so setup can persist worker evidence
    without exposing production registry access or mocking finalization checks.
    """
    experiment = service.get(experiment_id)
    assert experiment.run_dir_path is not None
    root = service.artifact_path(Path("."))
    bundle = experiment.run_dir_path / "fixture-policy"
    protocol = experiment.run_dir_path / "fixture-protocol.yaml"
    service.artifact_path(bundle).mkdir(parents=True, exist_ok=True)
    service.artifact_path(bundle / "bundle.json").write_text("{}\n", encoding="utf-8")
    service.artifact_path(protocol).write_text("seeds: [1]\n", encoding="utf-8")
    spec = EvaluationSpec(
        request_id=f"fixture-{experiment_id}",
        policy_bundle=bundle,
        scenario="fixture/scenario",
        evaluation_protocol=protocol,
        horizon=2,
        result_path=experiment.run_dir_path / "fixture-evaluation" / "evaluation.json",
        input_hashes=evaluation_input_hashes(root, bundle, protocol, None),
    )
    receipt = {
        "status": "complete",
        "request_id": spec.request_id,
        "scenario_reference": spec.scenario,
        "protocol_sha256": file_sha256(service.artifact_path(protocol)),
        "execution": {
            "horizon": spec.horizon,
            "device": spec.device,
            "num_envs": spec.num_envs,
            "policy_seed": spec.policy_seed,
        },
        "metrics": metrics,
    }
    result_path = service.artifact_path(spec.result_path)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(receipt), encoding="utf-8")
    experiment.evaluation = spec
    registry.save(experiment)
    service.set_status(experiment_id, ExperimentStatus.EVALUATE)
    return spec
