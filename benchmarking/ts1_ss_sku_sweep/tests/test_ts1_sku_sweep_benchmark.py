"""Focused validation for the TS1 SKU sweep benchmark tooling."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

import benchmarking.ts1_ss_sku_sweep.benchmark_ts1_ss_sku_sweep as benchmark_runner
from benchmarking.ts1_ss_sku_sweep.generate_ts1_sku_sweep import generate_sku_sweep
from inventory_lab.config.experiment import load_experiment, validate_experiment_consistency
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.policies.ss_policy import SSPolicy
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.rollout import RolloutResult, run_rollout
from inventory_lab.sim.state import build_initial_inventory_fn


@pytest.fixture
def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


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
    runner = repo_root / "benchmarking" / "ts1_ss_sku_sweep" / "benchmark_ts1_ss_sku_sweep.py"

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
        json.loads(line) for line in (output_dir / "timing_rows.jsonl").read_text().splitlines()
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


def test_generated_validation_helper_writes_passed_artifact(
    repo_root: Path,
    generated_dir: Path,
    tmp_path: Path,
) -> None:
    output = tmp_path / "generated_validation.json"
    helper = repo_root / "benchmarking" / "ts1_ss_sku_sweep" / "validate_ts1_sku_sweep_generated.py"

    subprocess.run(
        [
            sys.executable,
            str(helper),
            "--generated-dir",
            str(generated_dir),
            "--sku-counts",
            "50",
            "--output",
            str(output),
            "--rollout-episodes",
            "1",
            "--rollout-horizon",
            "1",
            "--rollout-num-envs",
            "1",
        ],
        cwd=repo_root,
        check=True,
    )

    data = json.loads(output.read_text())
    assert data["passed"] is True
    assert data["variants"][0]["checks"]


def test_cpu_tuning_helper_selects_passing_configuration(
    repo_root: Path,
    generated_dir: Path,
    tmp_path: Path,
) -> None:
    output = tmp_path / "cpu_tuning_preflight.json"
    helper = repo_root / "benchmarking" / "ts1_ss_sku_sweep" / "tune_ts1_sku_sweep_cpu.py"

    subprocess.run(
        [
            sys.executable,
            str(helper),
            "--generated-dir",
            str(generated_dir),
            "--output",
            str(output),
            "--work-dir",
            str(tmp_path / "cpu_tuning"),
            "--sku-counts",
            "50",
            "--probe-episode-count",
            "1",
            "--episode-horizon",
            "1",
            "--num-env-candidates",
            "128",
            "256",
            "--thread-candidates",
            "1",
            "2",
            "--warmups",
            "0",
            "--repeats",
            "1",
            "--candidate-timeout-seconds",
            "180",
        ],
        cwd=repo_root,
        check=True,
    )

    data = json.loads(output.read_text())
    assert data["passed"] is True
    assert data["selected_configurations"]["50"]["num_envs"] in {128, 256}
    assert data["selected_configurations"]["50"]["threads"] in {1, 2}


def test_semantic_smoke_helper_cpu_only(
    repo_root: Path,
    generated_dir: Path,
    tmp_path: Path,
) -> None:
    output = tmp_path / "semantic_smoke.json"
    helper = repo_root / "benchmarking" / "ts1_ss_sku_sweep" / "validate_ts1_sku_sweep_semantics.py"

    subprocess.run(
        [
            sys.executable,
            str(helper),
            "--generated-dir",
            str(generated_dir),
            "--sku-counts",
            "50",
            "--episode-counts",
            "1",
            "--episode-horizon",
            "1",
            "--devices",
            "cpu",
            "--num-envs",
            "1",
            "--output",
            str(output),
        ],
        cwd=repo_root,
        check=True,
    )

    data = json.loads(output.read_text())
    assert data["passed"] is True
    assert data["workloads"][0]["finite_kpis"] is True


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
    runner = repo_root / "benchmarking" / "ts1_ss_sku_sweep" / "benchmark_ts1_ss_sku_sweep.py"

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
        json.loads(line) for line in (output_dir / "timing_rows.jsonl").read_text().splitlines()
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


def test_result_validation_helper_accepts_complete_fake_run(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    _write_fake_complete_run(run_dir)
    output = run_dir / "results" / "result_validation.json"
    helper = repo_root / "benchmarking" / "ts1_ss_sku_sweep" / "validate_ts1_sku_sweep_results.py"

    subprocess.run(
        [
            sys.executable,
            str(helper),
            "--run-dir",
            str(run_dir),
            "--sku-counts",
            "50",
            "250",
            "500",
            "--episode-counts",
            "1000",
            "5000",
            "10000",
            "--require-complete",
            "--output",
            str(output),
        ],
        cwd=repo_root,
        check=True,
    )

    data = json.loads(output.read_text())
    assert data["passed"] is True


def test_analysis_helper_writes_review_and_figures(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    _write_fake_complete_run(run_dir)
    output = run_dir / "results" / "result_validation.json"
    output.write_text(json.dumps({"passed": True}) + "\n")
    helper = repo_root / "benchmarking" / "ts1_ss_sku_sweep" / "analyze_ts1_sku_sweep_results.py"

    subprocess.run(
        [
            sys.executable,
            str(helper),
            "--run-dir",
            str(run_dir),
            "--summary",
            str(run_dir / "results" / "summary.csv"),
            "--timing-rows",
            str(run_dir / "results" / "timing_rows.jsonl"),
            "--rank-timing-rows",
            str(run_dir / "results" / "rank_timing_rows.jsonl"),
            "--semantic-smoke",
            str(run_dir / "results" / "semantic_smoke.json"),
            "--distributed-semantic-smoke",
            str(run_dir / "results" / "distributed_semantic_smoke.json"),
            "--cpu-tuning",
            str(run_dir / "results" / "cpu_tuning_preflight.json"),
            "--validation",
            str(output),
            "--output-dir",
            str(run_dir / "results" / "analysis"),
            "--bootstrap-samples",
            "100",
        ],
        cwd=repo_root,
        check=True,
    )

    assert (run_dir / "results" / "analysis" / "results_review.md").exists()
    assert (run_dir / "results" / "analysis" / "figures" / "throughput_ratio_curve.png").exists()


def _write_fake_complete_run(run_dir: Path) -> None:
    results_dir = run_dir / "results"
    logs_dir = run_dir / "logs"
    diagnostic_dir = results_dir / "diagnostics" / "cpu_num_envs_128"
    results_dir.mkdir(parents=True)
    logs_dir.mkdir(parents=True)
    diagnostic_dir.mkdir(parents=True)
    sku_counts = [50, 250, 500]
    episode_counts = [1000, 5000, 10000]
    cpu_thread_env = {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "torch_num_threads": 1,
    }
    summary_rows = []
    timing_rows = []
    rank_rows = []
    expected_global = {1000: 1024, 5000: 5120, 10000: 10240}
    for sku_count in sku_counts:
        for episode_count in episode_counts:
            global_num_envs = expected_global[episode_count]
            per_rank_num_envs = global_num_envs // 8
            summary_rows.append(
                {
                    "sku_count": sku_count,
                    "num_episodes": episode_count,
                    "execution_mode": "cpu_single_process_vs_gpu_8x_concurrent",
                    "num_actions": 625,
                    "cpu_successful_repeats": 10,
                    "gpu_successful_repeats": 10,
                    "cpu_num_envs": 128,
                    "gpu_global_num_envs": global_num_envs,
                    "gpu_world_size": 8,
                    "gpu_per_rank_num_envs": per_rank_num_envs,
                    "cpu_median_seconds": 10.0,
                    "gpu_median_seconds": 1.0,
                    "gpu_speedup": 10.0,
                    "cpu_median_episodes_per_second": 100.0,
                    "gpu_median_episodes_per_second": 1000.0,
                    "gpu_peak_memory_bytes_max": 1024,
                    "failure_count": 0,
                    "status": "complete",
                }
            )
            for repeat in range(10):
                timing_rows.append(
                    _fake_timing_row(
                        sku_count,
                        episode_count,
                        "cpu_single_process",
                        repeat,
                        10.0,
                        128,
                        128,
                        1,
                        1,
                        cpu_thread_env,
                    )
                )
                timing_rows.append(
                    _fake_timing_row(
                        sku_count,
                        episode_count,
                        "gpu_8x_concurrent",
                        repeat,
                        1.0,
                        global_num_envs,
                        global_num_envs,
                        per_rank_num_envs,
                        8,
                        cpu_thread_env,
                        gpu_memory=1024,
                    )
                )
                for rank in range(8):
                    rank_row = _fake_timing_row(
                        sku_count,
                        episode_count,
                        "gpu_8x_concurrent",
                        repeat,
                        1.0,
                        per_rank_num_envs,
                        global_num_envs,
                        per_rank_num_envs,
                        8,
                        cpu_thread_env,
                        gpu_memory=1024,
                    )
                    rank_row["rank"] = rank
                    rank_rows.append(rank_row)
    _write_summary(results_dir / "summary.csv", summary_rows)
    (results_dir / "summary.json").write_text(json.dumps(summary_rows) + "\n")
    _write_jsonl(results_dir / "timing_rows.jsonl", timing_rows)
    _write_jsonl(results_dir / "rank_timing_rows.jsonl", rank_rows)
    _write_jsonl(diagnostic_dir / "timing_rows.jsonl", timing_rows[:90])
    (diagnostic_dir / "rank_timing_rows.jsonl").write_text("")
    (diagnostic_dir / "summary.json").write_text(json.dumps(summary_rows) + "\n")
    (results_dir / "cpu_tuning_preflight.json").write_text(
        json.dumps(
            {
                "passed": True,
                "selected_configurations": {
                    str(sku): {"num_envs": 128, "thread_env": cpu_thread_env} for sku in sku_counts
                },
            }
        )
        + "\n"
    )
    for name in (
        "generated_validation.json",
        "semantic_smoke.json",
        "distributed_semantic_smoke.json",
    ):
        (results_dir / name).write_text(json.dumps({"passed": True}) + "\n")
    for name in ("timing_environment.txt", "gpu_environment.csv", "gpu_process_snapshot.txt"):
        (logs_dir / name).write_text("fake\n")
    _write_jsonl(logs_dir / "benchmark.log", [{"command": ["benchmark"], "execution_mode": "test"}])
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {"hardware_metadata": {"cuda_device_count": 8}, "result_file_hashes": {"x": "y"}}
        )
        + "\n"
    )


def _fake_timing_row(
    sku_count: int,
    episode_count: int,
    mode: str,
    repeat: int,
    seconds: float,
    num_envs: int,
    global_num_envs: int,
    per_rank_num_envs: int,
    world_size: int,
    cpu_thread_env: dict[str, object],
    *,
    gpu_memory: int | None = None,
) -> dict[str, object]:
    return {
        "sku_count": sku_count,
        "num_episodes": episode_count,
        "execution_mode": mode,
        "phase": "timed",
        "status": "success",
        "repeat": repeat,
        "num_envs": num_envs,
        "global_num_envs": global_num_envs,
        "per_rank_num_envs": per_rank_num_envs,
        "world_size": world_size,
        "wall_clock_seconds": seconds,
        "episodes_per_second": episode_count / seconds,
        "result_num_episodes": episode_count,
        "cpu_thread_env": cpu_thread_env,
        "gpu_peak_memory_bytes": gpu_memory,
    }


def _write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
