# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The maintained terminal CLIs accept only caller-owned Inventory Lab inputs."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment.pop("AGENT_ROOT", None)
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    "script", ["examples/ss/evaluate.py", "examples/mlp/train.py", "examples/mlp/evaluate.py"]
)
def test_standalone_cli_help_has_no_experiment_or_run_spec(script: str) -> None:
    output = _run(script, "--help").stdout
    assert "--experiment" not in output
    assert "run-spec" not in output.lower()


def test_standalone_validate_only_uses_strict_separate_inputs(tmp_path: Path) -> None:
    _run(
        "examples/ss/evaluate.py",
        "--scenario", "baseline",
        "--policy-config", "examples/configs/policies/baseline_ss_cpu_smoke.yaml",
        "--device", "cpu",
        "--num-envs", "2",
        "--world-size", "1",
        "--horizon", "2",
        "--base-seed", "42",
        "--evaluation-protocol", "examples/configs/evaluation/cpu_smoke.yaml",
        "--output-dir", str(tmp_path / "ss"),
        "--validate-only",
    )
    _run(
        "examples/mlp/train.py",
        "--scenario", "baseline",
        "--policy-config", "examples/configs/policies/mlp_cpu_smoke.yaml",
        "--device", "cpu",
        "--num-envs", "2",
        "--world-size", "1",
        "--horizon", "2",
        "--base-seed", "42",
        "--training-protocol", "examples/configs/training/cpu_smoke.yaml",
        "--post-training-evaluation-protocol", "examples/configs/evaluation/cpu_smoke.yaml",
        "--tracking-config", "examples/configs/tracking/cpu_smoke.yaml",
        "--output-dir", str(tmp_path / "mlp"),
        "--validate-only",
    )
    assert list(tmp_path.iterdir()) == []


def test_standalone_sources_do_not_import_assistant() -> None:
    for relative in (
        "examples/ss/evaluate.py",
        "examples/mlp/train.py",
        "examples/mlp/evaluate.py",
    ):
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert "inventory_lab_assistant" not in source
        assert "AGENT_ROOT" not in source
