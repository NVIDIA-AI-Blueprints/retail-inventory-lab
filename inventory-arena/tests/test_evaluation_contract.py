# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate execution metadata and numeric results without examining input files."""

from pathlib import Path

import pytest

from inventory_arena.services.subagents.backends.evaluation.contract import parse_evaluation_metrics
from inventory_arena.services.subagents.models import EvaluationRequest, EvaluationResult


@pytest.mark.parametrize("runner", [[], [""], ["   "], ["bash", ""], ["bash", "bad\x00argument"]])
def test_request_rejects_invalid_command_arguments(runner: list[str]) -> None:
    """Command arguments must be usable directly by subprocess execution."""
    with pytest.raises(ValueError):
        EvaluationRequest(
            request_id="attempt", run_dir_path=Path("runs/model"), src_dir_path=Path("src/model"),
            runner=runner, log_path=Path("runs/model/evaluation.log"),
        )


@pytest.mark.parametrize("value", [True, "12.5", float("nan"), float("inf"), 10**1000])
def test_result_requires_finite_numeric_metrics(value: object) -> None:
    """User-facing metrics cannot silently coerce strings, booleans, or infinities."""
    with pytest.raises(ValueError):
        EvaluationResult(status="complete", request_id="attempt", metrics={"score": value})


def test_result_does_not_require_policy_bundle_or_hashes() -> None:
    """A custom tool can report metrics without the default adapter's provenance format."""
    result = EvaluationResult(status="complete", request_id="attempt", metrics={"accuracy": 0.95})

    assert result.metrics == {"accuracy": 0.95}
    assert set(result.model_dump()) == {"status", "request_id", "metrics"}


def test_experiment_result_leaves_other_fields_to_runner() -> None:
    """Project-specific output fields have no Arena-imposed provenance schema."""
    result = EvaluationResult.model_validate_json(
        '{"status": "complete", "request_id": "attempt", "metrics": {"score": 2}, '
        '"schema_version": "custom-v2", "artifacts": ["report.txt"], '
        '"input_hashes": {"algorithm": "custom", "files": []}}'
    )

    assert result.model_dump() == {"status": "complete", "request_id": "attempt", "metrics": {"score": 2}}


def test_parse_evaluation_metrics_returns_the_metrics_of_a_matching_result() -> None:
    """A complete result for the request yields its metrics as floats."""
    metrics = parse_evaluation_metrics(
        '{"status": "complete", "request_id": "attempt", "metrics": {"score": 2, "cost": 1.5}}', "attempt",
    )

    assert metrics == {"score": 2.0, "cost": 1.5}


@pytest.mark.parametrize(
    ("output", "reason"),
    [
        ("Evaluation finished.", "stdout is not a complete JSON evaluation result"),
        ('{"status": "failed", "request_id": "attempt", "metrics": {}}', "status"),
        ('{"status": "complete", "request_id": "attempt"}', "metrics: Field required"),
        ('{"status": "complete", "request_id": "attempt", "metrics": {"score": true}}', "metrics.score"),
        ('{"status": "complete", "request_id": "older", "metrics": {}}', "for request 'older', not 'attempt'"),
    ],
)
def test_parse_evaluation_metrics_explains_invalid_results(output: str, reason: str) -> None:
    """Anything but a complete, matching result with finite metrics is rejected with a short reason."""
    with pytest.raises(ValueError, match=reason):
        parse_evaluation_metrics(output, "attempt")
