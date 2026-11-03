# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark the full public evaluation path on CPU and one CUDA device.

Demand and stochastic lead times are generated once on CPU. Each timed sample
stages and replays those values through the full public evaluation workflow.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from inventory_lab.config import (
    EvaluationProtocol,
    RuntimeConfig,
    ScenarioComponents,
    load_scenario_components,
)
from inventory_lab.evaluation import MonteCarloResult, run_scenario_evaluation
from inventory_lab.policies import BaselineSSPolicy
from inventory_lab.sim.randomness import derive_rollout_group_seed, make_named_generator

SCHEMA_VERSION = 3
MIN_SAMPLE_SECONDS = 0.5
REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_METRICS = [
    "total_cost",
    "holding_cost",
    "fill_rate",
    "lost_sales_units",
    "lost_sales_cost",
    "stockout_events",
    "service_level",
    "inventory_turns",
    "var_95",
    "cvar_95",
]


@dataclass(frozen=True)
class _ExogenousReplay:
    """CPU-generated demand and compact stochastic lead-time realizations."""

    demand: torch.Tensor  # (period batches, batch, retailers, skus)
    lead_times: torch.Tensor | None  # (..., edges) or (..., edges, skus)


def _replay_samples(
    samples: torch.Tensor,
    *,
    copy_to_out: bool = False,
    expand_skus: int | None = None,
) -> Any:
    """Return a sampler function that consumes one stored period per call."""
    position = 0

    def sample(
        batch_size: int,
        generator: torch.Generator | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        nonlocal position
        del generator
        expected_batch = samples.shape[1]
        if batch_size != expected_batch:
            raise RuntimeError(f"replay batch size mismatch: expected {expected_batch}, got {batch_size}")
        if position >= samples.shape[0]:
            raise RuntimeError("exogenous replay was exhausted")
        value = samples[position]
        position += 1
        if expand_skus is not None:
            value = value.unsqueeze(-1).expand(batch_size, -1, expand_skus)
        if not copy_to_out:
            return value
        if out is None:
            return value.clone()
        if out.shape != value.shape or out.dtype != value.dtype:
            raise RuntimeError("replay output buffer does not match the stored values")
        return out.copy_(value)

    return sample


def _generate_exogenous_replay(
    scenario: str,
    *,
    batch_size: int,
    horizon: int,
    seeds: list[int],
) -> _ExogenousReplay:
    """Generate final demand and lead-time values once using CPU RNG."""
    if len(seeds) % batch_size:
        raise ValueError("replay requires complete rollout groups")

    components = load_scenario_components(scenario, device="cpu")
    lead_config = components.scenario.lead_time
    demand_batches: list[torch.Tensor] = []
    lead_time_batches: list[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, len(seeds), batch_size):
            group_seeds = seeds[start : start + batch_size]
            group_seed = derive_rollout_group_seed(group_seeds, batch_size)
            lead_generator = make_named_generator(group_seed, "actual_lead_time", "cpu")
            demand_generator = make_named_generator(group_seed, "demand", "cpu")
            for _ in range(horizon):
                if lead_config.mode != "fixed":
                    if lead_config.sampling_scope == "edge_day":
                        realized, _ = components.lead_time_module.sample_edge_day(batch_size, generator=lead_generator)
                    else:
                        realized = components.lead_time_module.sample(batch_size, generator=lead_generator)
                    lead_time_batches.append(realized)
                demand_batches.append(components.demand_sampler.sample(batch_size, generator=demand_generator))

    return _ExogenousReplay(
        demand=torch.stack(demand_batches),
        lead_times=(torch.stack(lead_time_batches) if lead_time_batches else None),
    )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return parsed


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare matched CPU and CUDA public evaluation workflows."
    )
    parser.add_argument("--scenario", default="constrained_economic_sku_classes")
    parser.add_argument("--cuda-device", default="cuda:0")
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Run only the CPU side, primarily for smoke testing without CUDA.",
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=_positive_int,
        default=[1, 8, 32, 128, 512],
    )
    parser.add_argument("--horizon", type=_positive_int, default=365)
    parser.add_argument(
        "--cycles-per-sample",
        type=_positive_int,
        default=3,
        help="Complete evaluation cycles per environment in each timed sample.",
    )
    parser.add_argument("--warmups", type=_positive_int, default=2)
    parser.add_argument("--repeats", type=_positive_int, default=10)
    parser.add_argument(
        "--cpu-threads",
        type=_positive_int,
        default=torch.get_num_threads(),
        help="PyTorch CPU intra-op threads to use and report.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON output path. JSON is always printed to stdout.",
    )
    return parser.parse_args()


def _resolve_cuda_device(raw_device: str) -> torch.device:
    device = torch.device(raw_device)
    if device.type != "cuda":
        raise ValueError(f"--cuda-device must name a CUDA device, got {raw_device!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --cpu-only for a CPU smoke run")
    index = torch.cuda.current_device() if device.index is None else device.index
    if index < 0 or index >= torch.cuda.device_count():
        raise ValueError(
            f"CUDA device index {index} is unavailable; "
            f"detected {torch.cuda.device_count()} device(s)"
        )
    return torch.device("cuda", index)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _run_once(
    scenario: str,
    device: torch.device,
    args: argparse.Namespace,
    batch_size: int,
    seeds: list[int],
    replay: _ExogenousReplay | None = None,
) -> tuple[MonteCarloResult, ScenarioComponents]:
    """Build and execute one complete public evaluation workflow."""
    device_name = str(device)
    components = load_scenario_components(scenario, device=device_name)
    if replay is not None:
        components.demand_sampler.sample = _replay_samples(  # type: ignore[method-assign]
            replay.demand.to(device), copy_to_out=True
        )
        if replay.lead_times is not None:
            staged_lead_times = replay.lead_times.to(device)
            components.lead_time_module.sample = _replay_samples(  # type: ignore[method-assign]
                staged_lead_times,
                expand_skus=(components.graph.num_skus if staged_lead_times.ndim == 3 else None),
            )
    result = run_scenario_evaluation(
        scenario_components=components,
        policy=BaselineSSPolicy(components.graph),
        runtime=RuntimeConfig(device=device_name, num_envs=batch_size, world_size=1),
        evaluation_protocol=EvaluationProtocol(
            num_episodes=len(seeds),
            episode_seeds=seeds,
            metrics=BENCHMARK_METRICS,
        ),
        horizon=args.horizon,
        store_trajectories=False,
        retain_rollout_results=False,
        include_node_sku_records=True,
    )
    return result, components


def _validate_result(result: MonteCarloResult, args: argparse.Namespace, seeds: list[int]) -> None:
    if len(result.episode_records) != len(seeds):
        raise RuntimeError("evaluation returned an incomplete episode result")
    if [int(record["rollout_seed"]) for record in result.episode_records] != seeds:
        raise RuntimeError("evaluation returned different episode seed identities")
    if not result.node_sku_records or not result.summary:
        raise RuntimeError("evaluation did not materialize all public KPI results")
    if result.rollout_results:
        raise RuntimeError("benchmark unexpectedly retained internal rollout results")
    if result.metadata.get("episode_horizon") != args.horizon:
        raise RuntimeError("evaluation returned a different horizon")


def _scenario_metadata(
    result: MonteCarloResult,
    components: ScenarioComponents,
) -> dict[str, Any]:
    return {
        "name": components.scenario.reference.id,
        "digest": components.scenario.digest,
        "components_digest": result.execution_identity.execution_digest,
        "num_nodes": components.graph.num_nodes,
        "num_edges": components.graph.num_edges,
        "num_skus": components.graph.num_skus,
        "num_actions": components.graph.num_actions,
    }


def _median_speedup(cpu_elapsed: list[float], cuda_elapsed: list[float]) -> float:
    """Return GPU acceleration as CPU median time divided by CUDA median time."""
    return statistics.median(cpu_elapsed) / statistics.median(cuda_elapsed)


def _warm_device(
    scenario: str,
    device: torch.device,
    args: argparse.Namespace,
    batch_size: int,
    seeds: list[int],
    replay: _ExogenousReplay,
) -> dict[str, Any]:
    print(f"Warming {device}: batch={batch_size}, runs={args.warmups}", file=sys.stderr)
    metadata: dict[str, Any] | None = None
    for _ in range(args.warmups):
        result, components = _run_once(scenario, device, args, batch_size, seeds, replay)
        _synchronize(device)
        _validate_result(result, args, seeds)
        metadata = _scenario_metadata(result, components)
        del result, components
    if metadata is None:
        raise RuntimeError("benchmark did not execute a warmup")
    return metadata


def _measure_sample(
    scenario: str,
    device: torch.device,
    args: argparse.Namespace,
    batch_size: int,
    seeds: list[int],
    replay: _ExogenousReplay,
) -> tuple[float, dict[str, Any]]:
    _synchronize(device)
    started_ns = time.perf_counter_ns()
    result, components = _run_once(scenario, device, args, batch_size, seeds, replay)
    _synchronize(device)
    elapsed = (time.perf_counter_ns() - started_ns) / 1_000_000_000.0
    _validate_result(result, args, seeds)
    metadata = _scenario_metadata(result, components)
    del result, components
    return elapsed, metadata


def _summarize_measurements(
    device: torch.device,
    args: argparse.Namespace,
    batch_size: int,
    seeds: list[int],
    elapsed: list[float],
) -> dict[str, Any]:
    median_elapsed = statistics.median(elapsed)
    short_sample = median_elapsed < MIN_SAMPLE_SECONDS
    if short_sample:
        print(
            f"Warning: median {device} sample at batch={batch_size} is below "
            f"{MIN_SAMPLE_SECONDS:.1f}s; increase --cycles-per-sample for a "
            "headline result.",
            file=sys.stderr,
        )
    return {
        "elapsed_seconds": elapsed,
        "median_elapsed_seconds": median_elapsed,
        "median_environment_steps_per_second": (
            len(seeds) * args.horizon / median_elapsed
        ),
        "short_sample": short_sample,
    }


def _git_metadata() -> dict[str, Any]:
    def command(*arguments: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *arguments],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return result.stdout.strip()

    status = command("status", "--porcelain")
    return {
        "commit": command("rev-parse", "HEAD"),
        "dirty": None if status is None else bool(status),
    }


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _available_cpu_count() -> int | None:
    get_affinity = getattr(os, "sched_getaffinity", None)
    if get_affinity is not None:
        try:
            return len(get_affinity(0))
        except OSError:
            pass
    return os.cpu_count()


def _runtime_metadata(cuda_device: torch.device | None) -> dict[str, Any]:
    cuda: dict[str, Any] | None = None
    if cuda_device is not None:
        properties = torch.cuda.get_device_properties(cuda_device)
        cuda = {
            "device": str(cuda_device),
            "name": properties.name,
            "compute_capability": f"{properties.major}.{properties.minor}",
            "total_memory_bytes": properties.total_memory,
        }
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pytorch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "cpu": {
            "model": _cpu_model(),
            "available_logical_count": _available_cpu_count(),
            "torch_intraop_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
        },
        "cuda": cuda,
    }


def _benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if len(set(args.batch_sizes)) != len(args.batch_sizes):
        raise ValueError("batch sizes must be unique")
    batch_sizes = sorted(args.batch_sizes)
    cuda_device = None if args.cpu_only else _resolve_cuda_device(args.cuda_device)
    torch.set_num_threads(args.cpu_threads)
    available_cpus = _available_cpu_count()
    if available_cpus is not None and args.cpu_threads > available_cpus:
        print(
            f"Warning: --cpu-threads={args.cpu_threads} exceeds the "
            f"{available_cpus} CPUs available to this process.",
            file=sys.stderr,
        )

    devices = [torch.device("cpu")]
    if cuda_device is not None:
        devices.append(cuda_device)

    scenario_metadata: dict[str, Any] | None = None

    def record_scenario(metadata: dict[str, Any]) -> None:
        nonlocal scenario_metadata
        if scenario_metadata is None:
            scenario_metadata = metadata
        elif metadata != scenario_metadata:
            raise RuntimeError("CPU and CUDA resolved different scenarios")

    batches: list[dict[str, Any]] = []
    for batch_index, batch_size in enumerate(batch_sizes):
        seeds = list(range(batch_size * args.cycles_per_sample))
        replay_started = time.perf_counter()
        replay = _generate_exogenous_replay(
            args.scenario,
            batch_size=batch_size,
            horizon=args.horizon,
            seeds=seeds,
        )
        replay_generation_seconds = time.perf_counter() - replay_started
        initial_order = devices if batch_index % 2 == 0 else list(reversed(devices))

        for device in initial_order:
            record_scenario(
                _warm_device(
                    args.scenario, device, args, batch_size, seeds, replay
                )
            )

        elapsed_by_device: dict[str, list[float]] = {
            str(device): [] for device in devices
        }
        repeat_orders: list[list[str]] = []
        for repeat in range(args.repeats):
            order = initial_order if repeat % 2 == 0 else list(reversed(initial_order))
            repeat_orders.append([str(device) for device in order])
            for device in order:
                elapsed, metadata = _measure_sample(
                    args.scenario, device, args, batch_size, seeds, replay
                )
                record_scenario(metadata)
                elapsed_by_device[str(device)].append(elapsed)
                print(
                    f"Measured {device}: batch={batch_size}, "
                    f"sample={repeat + 1}/{args.repeats}, elapsed={elapsed:.6f}s",
                    file=sys.stderr,
                )

        cpu = _summarize_measurements(
            torch.device("cpu"), args, batch_size, seeds, elapsed_by_device["cpu"]
        )
        cuda = None
        speedup = None
        if cuda_device is not None:
            cuda = _summarize_measurements(
                cuda_device,
                args,
                batch_size,
                seeds,
                elapsed_by_device[str(cuda_device)],
            )
            speedup = _median_speedup(
                cpu["elapsed_seconds"], cuda["elapsed_seconds"]
            )
        batches.append(
            {
                "batch_size": batch_size,
                "episodes_per_sample": len(seeds),
                "environment_steps_per_sample": len(seeds) * args.horizon,
                "exogenous_replay": {
                    "source_device": "cpu",
                    "generation_seconds": replay_generation_seconds,
                    "generation_included_in_sample_timing": False,
                    "device_staging_included_in_sample_timing": True,
                    "storage_bytes": sum(
                        value.numel() * value.element_size()
                        for value in (replay.demand, replay.lead_times)
                        if value is not None
                    ),
                    "demand_shape": list(replay.demand.shape),
                    "lead_time_shape": (
                        None
                        if replay.lead_times is None
                        else list(replay.lead_times.shape)
                    ),
                },
                "warmup_order": [str(device) for device in initial_order],
                "repeat_measurement_orders": repeat_orders,
                "cpu": cpu,
                "cuda": cuda,
                "median_cuda_speedup_vs_cpu": speedup,
                "headline_eligible": (
                    cuda is not None
                    and not cpu["short_sample"]
                    and not cuda["short_sample"]
                ),
            }
        )

    if scenario_metadata is None:
        raise RuntimeError("benchmark did not execute any samples")
    return {
        "schema_version": SCHEMA_VERSION,
        "scope": "warm_cache_full_public_scenario_evaluation_with_cpu_replay",
        "git": _git_metadata(),
        "scenario": scenario_metadata,
        "workload": {
            "policy": "baseline_ss",
            "horizon": args.horizon,
            "cycles_per_sample": args.cycles_per_sample,
            "warmups": args.warmups,
            "repeats": args.repeats,
            "seed_start": 0,
            "exogenous_inputs": "pre_generated_cpu_replay",
            "store_trajectories": False,
            "retain_rollout_results": False,
            "include_node_sku_records": True,
        },
        "runtime": _runtime_metadata(cuda_device),
        "batches": batches,
    }


def _print_gpu_speedup(report: dict[str, Any]) -> None:
    compared = [batch for batch in report["batches"] if batch["cuda"] is not None]
    if not compared:
        print("GPU speedup over CPU: not measured (--cpu-only)", file=sys.stderr)
        return

    eligible = [batch for batch in compared if batch["headline_eligible"]]
    if not eligible:
        print(
            "No headline GPU speedup: every comparison has a short median sample.",
            file=sys.stderr,
        )
        return

    final = eligible[-1]
    print(
        "Final GPU speedup over CPU at batch "
        f"{final['batch_size']}: {final['median_cuda_speedup_vs_cpu']:.3f}x",
        file=sys.stderr,
    )


def main() -> int:
    args = _parse_args()
    try:
        report = _benchmark(args)
    except (RuntimeError, ValueError) as exc:
        print(f"benchmark failed: {exc}", file=sys.stderr)
        return 2

    encoded = json.dumps(report, allow_nan=False, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(f"{encoded}\n", encoding="utf-8")
    print(encoded)
    _print_gpu_speedup(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
