"""Smoke coverage for the standalone CPU/GPU benchmark script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from scripts import benchmark_cpu_gpu as benchmark


def test_cpu_only_benchmark_emits_raw_measurements(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[2]
    output = tmp_path / "benchmark.json"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/benchmark_cpu_gpu.py",
            "--scenario=baseline",
            "--cpu-only",
            "--batch-sizes=1",
            "--horizon=2",
            "--cycles-per-sample=1",
            "--warmups=1",
            "--repeats=2",
            "--cpu-threads=1",
            f"--output={output}",
        ],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )

    report = json.loads(result.stdout)
    assert json.loads(output.read_text(encoding="utf-8")) == report
    assert report["scenario"]["name"] == "baseline"
    assert report["runtime"]["cuda"] is None

    [batch] = report["batches"]
    assert batch["cuda"] is None
    assert batch["median_cuda_speedup_vs_cpu"] is None
    assert len(batch["cpu"]["elapsed_seconds"]) == 2
    assert batch["cpu"]["median_environment_steps_per_second"] > 0


def test_median_speedup_is_cpu_time_divided_by_cuda_time() -> None:
    assert benchmark._median_speedup([8.0, 10.0, 12.0], [2.0, 2.5, 3.0]) == 4.0


def test_cuda_device_selection_rejects_cpu() -> None:
    with pytest.raises(ValueError, match="must name a CUDA device"):
        benchmark._resolve_cuda_device("cpu")


def test_cuda_unavailable_error_points_to_cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(benchmark.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="use --cpu-only"):
        benchmark._resolve_cuda_device("cuda:0")
