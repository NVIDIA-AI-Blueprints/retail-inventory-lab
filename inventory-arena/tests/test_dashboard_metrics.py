# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run dependency-free behavior tests for the Dashboard."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "filename",
    [
        "dashboard_metrics.test.cjs", "dashboard_confirmation.test.cjs", "dashboard_evaluation.test.cjs",
        "dashboard_dispatch.test.cjs", "dashboard_board.test.cjs", "dashboard_activity.test.cjs",
        "dashboard_judge_steering.test.cjs",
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
