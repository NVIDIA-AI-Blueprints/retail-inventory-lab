# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run dependency-free behavior tests for Dashboard metric rendering."""

from __future__ import annotations

import subprocess
from pathlib import Path


def test_dashboard_metric_javascript() -> None:
    """Configured metric formatting and ranking pass their Node behavior tests."""
    test_path = Path(__file__).with_name("dashboard_metrics.test.cjs")

    completed = subprocess.run(
        ["node", "--test", str(test_path)],
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
