# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run dependency-free behavior tests for the Dashboard."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from inventory_arena.services.experiments.service import experiment_statuses


@pytest.mark.parametrize(
    "filename",
    [
        "dashboard_metrics.test.cjs", "dashboard_confirmation.test.cjs", "dashboard_evaluation.test.cjs",
        "dashboard_move.test.cjs", "dashboard_board.test.cjs", "dashboard_activity.test.cjs",
        "dashboard_sandbox.test.cjs",
    ],
)
def test_dashboard_javascript(filename: str) -> None:
    """Dashboard rendering and action confirmations pass their Node behavior tests."""
    test_path = Path(__file__).with_name(filename)

    completed = subprocess.run(
        ["node", "--test", str(test_path)],
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_dashboard_stage_fixture_matches_the_stage_table() -> None:
    """The Node tests' status list is what Arena serves for its stages; regenerate the file when they change."""
    fixture = json.loads(Path(__file__).with_name("dashboard_stages.json").read_text(encoding="utf-8"))

    assert fixture == [status.model_dump(mode="json") for status in experiment_statuses()]
