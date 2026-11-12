# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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

from tests.scenario_fixtures import load_test_scenario_components


def test_cpu_only_benchmark_runs_full_public_workflow(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[2]
    output = tmp_path / "benchmark.json"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/benchmark_cpu_gpu.py",
            "--scenario=constrained_economic_sku_classes",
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
    assert report["scope"] == (
        "warm_cache_full_public_scenario_evaluation_with_cpu_replay"
    )
    assert report["scenario"]["name"] == "constrained_economic_sku_classes"
    assert report["scenario"]["components_digest"]
    assert report["runtime"]["cuda"] is None
    assert report["workload"]["retain_rollout_results"] is False
    assert report["workload"]["include_node_sku_records"] is True
    assert report["workload"]["exogenous_inputs"] == "pre_generated_cpu_replay"

    [batch] = report["batches"]
    assert batch["cuda"] is None
    assert batch["median_cuda_speedup_vs_cpu"] is None
    assert batch["headline_eligible"] is False
    assert batch["repeat_measurement_orders"] == [["cpu"], ["cpu"]]
    assert len(batch["cpu"]["elapsed_seconds"]) == 2
    assert batch["cpu"]["median_environment_steps_per_second"] > 0
    assert batch["exogenous_replay"]["source_device"] == "cpu"
    assert batch["exogenous_replay"]["device_staging_included_in_sample_timing"]
    assert "GPU speedup over CPU: not measured" in result.stderr


@pytest.mark.parametrize(
    ("scenario", "lead_time_shape"),
    [("baseline", (8, 2, 7, 10)), ("retail_18n_100sku_v1", (8, 2, 32))],
)
def test_cpu_replay_exactly_matches_online_cpu_generation(
    scenario: str,
    lead_time_shape: tuple[int, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(benchmark, "load_scenario_components", load_test_scenario_components)
    seeds = list(range(4))
    args = Namespace(horizon=4)
    replay = benchmark._generate_exogenous_replay(
        scenario, batch_size=2, horizon=args.horizon, seeds=seeds
    )
    original_demand = replay.demand.clone()
    original_lead_times = (
        replay.lead_times.clone() if replay.lead_times is not None else None
    )

    online, _ = benchmark._run_once(
        scenario, torch.device("cpu"), args, 2, seeds
    )
    components = benchmark.load_scenario_components(scenario, device="cpu")

    def unexpected_sample(*_args: object, **_kwargs: object) -> torch.Tensor:
        raise AssertionError("native sampling should be replaced by replay")

    monkeypatch.setattr(components.demand_sampler, "sample", unexpected_sample)
    monkeypatch.setattr(components.lead_time_module, "sample", unexpected_sample)
    monkeypatch.setattr(
        benchmark, "load_scenario_components", lambda *_args, **_kwargs: components
    )
    replayed, _ = benchmark._run_once(
        scenario, torch.device("cpu"), args, 2, seeds, replay
    )

    assert online.episode_records == replayed.episode_records
    assert online.node_sku_records == replayed.node_sku_records
    assert online.summary == replayed.summary
    assert torch.equal(replay.demand, original_demand)
    assert replay.lead_times is not None and original_lead_times is not None
    assert replay.lead_times.shape == lead_time_shape
    assert torch.equal(replay.lead_times, original_lead_times)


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
        _replay: benchmark._ExogenousReplay,
    ) -> dict[str, str]:
        events.append(f"warm:{device}")
        return scenario_metadata

    def measure(
        _scenario: str,
        device: torch.device,
        _args: Namespace,
        _batch_size: int,
        _seeds: list[int],
        _replay: benchmark._ExogenousReplay,
    ) -> tuple[float, dict[str, str]]:
        events.append(f"measure:{device}")
        return (2.0 if device.type == "cpu" else 1.0), scenario_metadata

    monkeypatch.setattr(benchmark, "_warm_device", warm)
    monkeypatch.setattr(benchmark, "_measure_sample", measure)
    monkeypatch.setattr(
        benchmark,
        "_generate_exogenous_replay",
        lambda *_args, **_kwargs: benchmark._ExogenousReplay(
            torch.zeros(2, 1, 1, 1), None
        ),
    )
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
