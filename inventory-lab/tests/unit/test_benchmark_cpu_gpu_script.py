"""Focused coverage for the standalone CPU/GPU benchmark script."""

from __future__ import annotations

import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest
import torch
from scripts import benchmark_cpu_gpu as benchmark


def test_cpu_only_benchmark_runs_full_public_workflow(tmp_path: Path) -> None:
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
    assert report["scope"] == "warm_cache_full_public_scenario_evaluation"
    assert report["scenario"]["name"] == "baseline"
    assert report["scenario"]["components_digest"]
    assert report["runtime"]["cuda"] is None
    assert report["workload"]["retain_rollout_results"] is False
    assert report["workload"]["include_node_sku_records"] is True

    [batch] = report["batches"]
    assert batch["cuda"] is None
    assert batch["median_cuda_speedup_vs_cpu"] is None
    assert batch["headline_eligible"] is False
    assert batch["repeat_measurement_orders"] == [["cpu"], ["cpu"]]
    assert len(batch["cpu"]["elapsed_seconds"]) == 2
    assert batch["cpu"]["median_environment_steps_per_second"] > 0
    assert "GPU speedup over CPU: not measured" in result.stderr


def test_median_speedup_is_cpu_time_divided_by_cuda_time() -> None:
    assert benchmark._median_speedup([8.0, 10.0, 12.0], [2.0, 2.5, 3.0]) == 4.0


@pytest.mark.parametrize(
    ("eligible", "message"),
    [
        (True, "Final GPU speedup over CPU at batch 32: 3.250x"),
        (
            False,
            "No headline GPU speedup: every comparison has a short median sample.",
        ),
    ],
)
def test_final_gpu_speedup_respects_short_sample_guard(
    eligible: bool,
    message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = {
        "batches": [
            {
                "batch_size": 32,
                "cuda": {"elapsed_seconds": [2.0]},
                "median_cuda_speedup_vs_cpu": 3.25,
                "headline_eligible": eligible,
            }
        ]
    }

    benchmark._print_gpu_speedup(report)

    assert capsys.readouterr().err.strip() == message


def test_cpu_and_cuda_measurement_order_alternates_each_repeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    scenario_metadata = {"name": "baseline", "digest": "same"}
    monkeypatch.setattr(
        benchmark,
        "_resolve_cuda_device",
        lambda _device: torch.device("cuda:0"),
    )
    monkeypatch.setattr(benchmark.torch, "set_num_threads", lambda _count: None)

    def warm(
        _scenario: str,
        device: torch.device,
        _args: Namespace,
        _batch_size: int,
        _seeds: list[int],
    ) -> dict[str, str]:
        events.append(f"warm:{device}")
        return scenario_metadata

    def measure(
        _scenario: str,
        device: torch.device,
        _args: Namespace,
        _batch_size: int,
        _seeds: list[int],
    ) -> tuple[float, dict[str, str]]:
        events.append(f"measure:{device}")
        return (2.0 if device.type == "cpu" else 1.0), scenario_metadata

    monkeypatch.setattr(benchmark, "_warm_device", warm)
    monkeypatch.setattr(benchmark, "_measure_sample", measure)
    monkeypatch.setattr(benchmark, "_git_metadata", lambda: {})
    monkeypatch.setattr(benchmark, "_runtime_metadata", lambda _device: {})

    report = benchmark._benchmark(
        Namespace(
            scenario="baseline",
            batch_sizes=[1],
            cpu_only=False,
            cuda_device="cuda:0",
            cpu_threads=1,
            cycles_per_sample=1,
            horizon=2,
            warmups=1,
            repeats=4,
        )
    )

    assert events == [
        "warm:cpu",
        "warm:cuda:0",
        "measure:cpu",
        "measure:cuda:0",
        "measure:cuda:0",
        "measure:cpu",
        "measure:cpu",
        "measure:cuda:0",
        "measure:cuda:0",
        "measure:cpu",
    ]
    [batch] = report["batches"]
    assert batch["repeat_measurement_orders"] == [
        ["cpu", "cuda:0"],
        ["cuda:0", "cpu"],
        ["cpu", "cuda:0"],
        ["cuda:0", "cpu"],
    ]
    assert batch["median_cuda_speedup_vs_cpu"] == 2.0
    assert batch["headline_eligible"] is True


def test_cuda_device_selection_rejects_cpu() -> None:
    with pytest.raises(ValueError, match="must name a CUDA device"):
        benchmark._resolve_cuda_device("cpu")


def test_cuda_unavailable_error_points_to_cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(benchmark.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="use --cpu-only"):
        benchmark._resolve_cuda_device("cuda:0")
