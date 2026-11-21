# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate execution metadata and numeric results without examining input files."""

from pathlib import Path

import pytest

from inventory_arena.services.subagents.backends.evaluation.contract import EvaluationRequest, EvaluationResult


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
    assert result.input_hashes == {}
