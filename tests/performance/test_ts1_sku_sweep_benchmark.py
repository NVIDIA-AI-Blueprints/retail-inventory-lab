"""Focused validation for the TS1 SKU sweep benchmark tooling."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import scripts.benchmark_ts1_ss_sku_sweep as benchmark_runner
from scripts.generate_ts1_sku_sweep import generate_sku_sweep

from inventory_lab.config.experiment import load_experiment, validate_experiment_consistency
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.policies.ss_policy import SSPolicy
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.rollout import RolloutResult, run_rollout
from inventory_lab.sim.state import build_initial_inventory_fn


@pytest.fixture(scope="module")
def generated_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output_dir = tmp_path_factory.mktemp("ts1_sku_sweep") / "generated"
    generate_sku_sweep(output_dir, [50, 250, 500], argv=["pytest-generate-ts1-sku-sweep"])
    return output_dir


def _cuda_device_params() -> list[pytest.ParameterSet]:
    try:
        import torch

        if torch.cuda.is_available():
            return [
                pytest.param(f"cuda:{idx}", id=f"cuda-{idx}")
                for idx in range(torch.cuda.device_count())
            ]
    except ImportError:
        pass
    return [
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skip(reason="CUDA not available"),
            id="cuda-unavailable",
        )
    ]


def _experiment_path(generated_dir: Path, sku_count: int) -> Path:
    return (
        generated_dir
        / f"k_{sku_count:03d}"
        / "experiments"
        / f"ts1_experiment_k{sku_count:03d}.yaml"
    )


def _load_generated_experiment(repo_root: Path, generated_dir: Path, sku_count: int):
    exp = load_experiment(_experiment_path(generated_dir, sku_count), base_dir=repo_root)
    graph = compile_graph(exp.network, device="cpu")
    errors = validate_experiment_consistency(exp, graph)
    return exp, graph, errors


@pytest.mark.parametrize(
    ("sku_count", "expected_actions"),
    [(50, 625), (250, 2500), (500, 4785)],
)
def test_generated_variants_compile_and_match_expected_dimensions(
    repo_root: Path,
    generated_dir: Path,
    sku_count: int,
    expected_actions: int,
) -> None:
    exp, graph, errors = _load_generated_experiment(repo_root, generated_dir, sku_count)

    assert errors == []
    assert exp.network == (generated_dir / f"k_{sku_count:03d}" / "network").resolve()
    assert graph.num_nodes == 18
    assert graph.num_edges == 25
    assert graph.num_skus == sku_count
    assert graph.num_actions == expected_actions

    sku_map_path = generated_dir / f"k_{sku_count:03d}" / "sku_template_map.csv"
    with sku_map_path.open(newline="") as handle:
        sku_map_rows = list(csv.DictReader(handle))
    assert len(sku_map_rows) == sku_count
    assert sku_map_rows[0] == {"generated_sku_id": "1001", "template_sku_id": "1001"}

    file_hashes = json.loads(
        (generated_dir / f"k_{sku_count:03d}" / "file_hashes.json").read_text()
    )
    assert "network/compiled_edge_skus.csv" in file_hashes
    assert f"experiments/ts1_experiment_k{sku_count:03d}.yaml" in file_hashes


def test_generated_demand_and_policy_only_reference_serviceable_skus(
    repo_root: Path,
    generated_dir: Path,
) -> None:
    exp, graph, errors = _load_generated_experiment(repo_root, generated_dir, 500)
    assert errors == []

    serviceable = graph.serviceable_skus_by_node()
    for node_name, node_params in exp.demand.target_nodes.items():
        assert node_params.per_sku is not None
        assert set(node_params.per_sku).issubset(serviceable[node_name])

    for node_name, node_params in exp.policy.parameters.items():
        assert node_params.per_sku is not None
        assert set(node_params.per_sku).issubset(serviceable[node_name])


@pytest.mark.smoke
def test_tiny_cpu_rollout_on_generated_variant(repo_root: Path, generated_dir: Path) -> None:
    exp, graph, errors = _load_generated_experiment(repo_root, generated_dir, 50)
    assert errors == []

    device = "cpu"
    policy = SSPolicy(exp.policy, graph)
    cost_module = CostModule(exp.cost, graph, device=device)
    demand_sampler = DemandSampler(exp.demand, graph, device=device)
    lead_time_module = LeadTimeModule(exp.lead_time, graph, device=device)
    initial_inventory_fn = build_initial_inventory_fn(
        exp.simulator,
        graph,
        device,
        policy_config=exp.policy,
    )

    result = run_rollout(
        num_envs=2,
        episode_horizon=2,
        device=device,
        graph=graph,
        policy=policy,
        cost_module=cost_module,
        demand_sampler=demand_sampler,
        lead_time_module=lead_time_module,
        num_episodes=2,
        seeds=[0, 1],
        store_trajectories=False,
        initial_inventory_fn=initial_inventory_fn,
    )

    assert isinstance(result, RolloutResult)
    assert result.num_episodes == 2
    assert result.horizon == 2
    assert result.episode_kpis


def test_benchmark_runner_writes_summary_and_manifest(
    repo_root: Path,
    generated_dir: Path,
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "results"
    runner = repo_root / "scripts" / "benchmark_ts1_ss_sku_sweep.py"

    subprocess.run(
        [
            sys.executable,
            str(runner),
            "--generated-dir",
            str(generated_dir),
            "--output-dir",
            str(output_dir),
            "--execution-mode",
            "cpu_single_process",
            "--sku-counts",
            "50",
            "--episode-counts",
            "2",
            "--episode-horizon",
            "2",
            "--warmups",
            "0",
            "--repeats",
            "1",
            "--num-envs",
            "2",
            "--force",
        ],
        cwd=repo_root,
        check=True,
    )

    rows = [
        json.loads(line)
        for line in (output_dir / "timing_rows.jsonl").read_text().splitlines()
    ]
    assert [row["phase"] for row in rows] == ["timed"]
    assert (output_dir / "rank_timing_rows.jsonl").read_text() == ""

    summary = json.loads((output_dir / "summary.json").read_text())
    assert summary == [
        {
            **summary[0],
            "sku_count": 50,
            "num_episodes": 2,
            "execution_mode": "cpu_single_process_vs_gpu_8x_concurrent",
            "num_actions": 625,
            "cpu_successful_repeats": 1,
            "gpu_successful_repeats": 0,
            "failure_count": 0,
            "status": "partial",
            "cpu_num_envs": 2,
            "gpu_global_num_envs": None,
            "gpu_world_size": None,
            "gpu_per_rank_num_envs": None,
        }
    ]
    assert summary[0]["cpu_median_seconds"] is not None

    with (output_dir / "summary.csv").open(newline="") as handle:
        summary_csv = list(csv.DictReader(handle))
    assert len(summary_csv) == 1
    assert summary_csv[0]["sku_count"] == "50"

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["benchmark_settings"]["cpu_num_envs"] == 2
    assert manifest["row_counts"]["cpu_single_process:timed:success"] == 1
    assert str(output_dir / "rank_timing_rows.jsonl") in manifest["result_file_hashes"]
    assert str(output_dir / "summary.json") in manifest["result_file_hashes"]
    assert "hardware_metadata" in manifest


def test_summary_rolls_up_concurrent_gpu_rows() -> None:
    rows = [
        {
            "sku_count": 50,
            "num_episodes": 1000,
            "num_actions": 625,
            "execution_mode": "cpu_single_process",
            "phase": "timed",
            "status": "success",
            "num_envs": 64,
            "wall_clock_seconds": 10.0,
            "episodes_per_second": 100.0,
        },
        {
            "sku_count": 50,
            "num_episodes": 1000,
            "num_actions": 625,
            "execution_mode": "gpu_8x_concurrent",
            "phase": "timed",
            "status": "success",
            "global_num_envs": 196608,
            "world_size": 8,
            "per_rank_num_envs": 24576,
            "wall_clock_seconds": 2.0,
            "episodes_per_second": 500.0,
            "gpu_peak_memory_bytes": 123,
        },
    ]

    assert benchmark_runner._build_summary_rows(rows) == [
        {
            "sku_count": 50,
            "num_episodes": 1000,
            "execution_mode": "cpu_single_process_vs_gpu_8x_concurrent",
            "num_actions": 625,
            "cpu_successful_repeats": 1,
            "gpu_successful_repeats": 1,
            "cpu_num_envs": 64,
            "gpu_global_num_envs": 196608,
            "gpu_world_size": 8,
            "gpu_per_rank_num_envs": 24576,
            "cpu_median_seconds": 10.0,
            "gpu_median_seconds": 2.0,
            "gpu_speedup": 5.0,
            "cpu_median_episodes_per_second": 100.0,
            "gpu_median_episodes_per_second": 500.0,
            "gpu_peak_memory_bytes_max": 123,
            "failure_count": 0,
            "status": "complete",
        }
    ]


@pytest.mark.gpu
def test_benchmark_runner_cuda_smoke_when_visible(
    repo_root: Path,
    generated_dir: Path,
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("distributed CUDA smoke requires at least two visible GPUs")

    output_dir = tmp_path / "cuda_results_distributed"
    runner = repo_root / "scripts" / "benchmark_ts1_ss_sku_sweep.py"

    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            str(runner),
            "--generated-dir",
            str(generated_dir),
            "--output-dir",
            str(output_dir),
            "--execution-mode",
            "gpu_8x_concurrent",
            "--sku-counts",
            "50",
            "--episode-counts",
            "2",
            "--episode-horizon",
            "2",
            "--warmups",
            "0",
            "--repeats",
            "1",
            "--global-num-envs",
            "2",
            "--world-size",
            "2",
            "--force",
        ],
        cwd=repo_root,
        check=True,
    )

    rows = [
        json.loads(line)
        for line in (output_dir / "timing_rows.jsonl").read_text().splitlines()
    ]
    assert rows[-1]["phase"] == "timed"
    assert rows[-1]["status"] == "success"
    assert rows[-1]["device_type"] == "cuda"
    assert rows[-1]["execution_mode"] == "gpu_8x_concurrent"
    assert rows[-1]["world_size"] == 2
    assert rows[-1]["per_rank_num_envs"] == 1
    assert rows[-1]["gpu_peak_memory_bytes"] is not None

    rank_rows = [
        json.loads(line)
        for line in (output_dir / "rank_timing_rows.jsonl").read_text().splitlines()
        if line.strip()
    ]
    timed_rank_rows = [row for row in rank_rows if row["phase"] == "timed"]
    assert len(timed_rank_rows) == 2
