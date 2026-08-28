"""Benchmark the public simulator rollout on CPU and one CUDA device.

The harness preloads scenarios and policies, then times ``run_rollout`` with a
host wall clock. Its explicit CUDA synchronization is limited to the timing
boundaries; synchronization and result materialization inside ``run_rollout``
remain part of the measured workload.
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
from pathlib import Path
from typing import Any

import torch

from inventory_lab.config import (
    ScenarioComponents,
    load_scenario_components,
    scenario_components_digest,
)
from inventory_lab.policies import DynamicSSPolicy
from inventory_lab.sim.rollout import RolloutResult, run_rollout

SCHEMA_VERSION = 1
MIN_SAMPLE_SECONDS = 0.5
REPO_ROOT = Path(__file__).resolve().parents[2]


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return parsed


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare matched CPU and CUDA simulator rollouts.")
    parser.add_argument("--scenario", default="ts1")
    parser.add_argument("--cuda-device", default="cuda:0")
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Run only the CPU side, primarily for smoke testing without CUDA.",
    )
    parser.add_argument("--batch-sizes", nargs="+", type=_positive_int, default=[1, 8, 32, 128, 512])
    parser.add_argument("--horizon", type=_positive_int, default=365)
    parser.add_argument(
        "--cycles-per-sample",
        type=_positive_int,
        default=3,
        help="Complete rollout cycles per environment in each timed sample.",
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
        raise ValueError(f"CUDA device index {index} is unavailable; detected {torch.cuda.device_count()} device(s)")
    return torch.device("cuda", index)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _run_once(
    components: ScenarioComponents,
    policy: DynamicSSPolicy,
    args: argparse.Namespace,
    batch_size: int,
    seeds: list[int],
) -> RolloutResult:
    return run_rollout(
        num_envs=batch_size,
        episode_horizon=args.horizon,
        device=components.device,
        graph=components.graph,
        policy=policy,
        cost_module=components.cost_module,
        demand_sampler=components.demand_sampler,
        lead_time_module=components.lead_time_module,
        num_episodes=len(seeds),
        seeds=seeds,
        store_trajectories=False,
        initial_inventory_template=components.initial_inventory_template,
    )


def _validate_result(result: RolloutResult, args: argparse.Namespace, seeds: list[int]) -> None:
    if result.num_episodes != len(seeds) or result.horizon != args.horizon:
        raise RuntimeError(
            "rollout returned an incomplete workload: "
            f"episodes={result.num_episodes}/{len(seeds)}, horizon={result.horizon}/{args.horizon}"
        )
    if result.episode_seeds != seeds:
        raise RuntimeError("rollout returned different episode seed identities")
    if result.trajectories is not None:
        raise RuntimeError("benchmark rollout unexpectedly retained trajectories")


def _median_speedup(cpu_elapsed: list[float], cuda_elapsed: list[float]) -> float:
    """Return GPU acceleration as CPU median time divided by CUDA median time."""
    return statistics.median(cpu_elapsed) / statistics.median(cuda_elapsed)


def _measure_device(
    components: ScenarioComponents,
    policy: DynamicSSPolicy,
    args: argparse.Namespace,
    batch_size: int,
    seeds: list[int],
) -> dict[str, Any]:
    device = torch.device(components.device)
    print(f"Warming {device}: batch={batch_size}, runs={args.warmups}", file=sys.stderr)
    for _ in range(args.warmups):
        result = _run_once(components, policy, args, batch_size, seeds)
        _synchronize(device)
        _validate_result(result, args, seeds)
        del result

    elapsed: list[float] = []
    peak_allocated: list[int] = []
    peak_reserved: list[int] = []
    for repeat in range(args.repeats):
        _synchronize(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started_ns = time.perf_counter_ns()
        result = _run_once(components, policy, args, batch_size, seeds)
        _synchronize(device)
        sample = (time.perf_counter_ns() - started_ns) / 1_000_000_000.0
        _validate_result(result, args, seeds)

        elapsed.append(sample)
        if device.type == "cuda":
            peak_allocated.append(torch.cuda.max_memory_allocated(device))
            peak_reserved.append(torch.cuda.max_memory_reserved(device))
        del result
        print(
            f"Measured {device}: batch={batch_size}, sample={repeat + 1}/{args.repeats}, elapsed={sample:.6f}s",
            file=sys.stderr,
        )

    median_elapsed = statistics.median(elapsed)
    summary: dict[str, Any] = {
        "elapsed_seconds": elapsed,
        "median_elapsed_seconds": median_elapsed,
        "median_environment_steps_per_second": len(seeds) * args.horizon / median_elapsed,
        "short_sample": median_elapsed < MIN_SAMPLE_SECONDS,
    }
    if summary["short_sample"]:
        print(
            f"Warning: median {device} sample at batch={batch_size} is below "
            f"{MIN_SAMPLE_SECONDS:.1f}s; increase --cycles-per-sample for a headline result.",
            file=sys.stderr,
        )
    if peak_allocated:
        summary["peak_allocated_bytes"] = max(peak_allocated)
        summary["peak_reserved_bytes"] = max(peak_reserved)
    return summary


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
            f"Warning: --cpu-threads={args.cpu_threads} exceeds the {available_cpus} CPUs available to this process.",
            file=sys.stderr,
        )

    devices = [torch.device("cpu")]
    if cuda_device is not None:
        devices.append(cuda_device)
    components: dict[str, ScenarioComponents] = {}
    policies: dict[str, DynamicSSPolicy] = {}
    for device in devices:
        name = str(device)
        print(f"Loading scenario {args.scenario!r} on {name}", file=sys.stderr)
        components[name] = load_scenario_components(args.scenario, device=name)
        policies[name] = DynamicSSPolicy(components[name].graph)

    component_digests = {scenario_components_digest(item) for item in components.values()}
    if len(component_digests) != 1:
        raise RuntimeError("CPU and CUDA resolved different scenario components")

    batches: list[dict[str, Any]] = []
    for batch_index, batch_size in enumerate(batch_sizes):
        episodes = batch_size * args.cycles_per_sample
        seeds = list(range(episodes))
        device_order = devices if batch_index % 2 == 0 else list(reversed(devices))
        measurements: dict[str, dict[str, Any]] = {}
        for device in device_order:
            name = str(device)
            measurements[name] = _measure_device(
                components[name],
                policies[name],
                args,
                batch_size,
                seeds,
            )

        cpu = measurements["cpu"]
        cuda = measurements.get(str(cuda_device)) if cuda_device is not None else None
        speedup = None
        if cuda is not None:
            speedup = _median_speedup(cpu["elapsed_seconds"], cuda["elapsed_seconds"])
        batches.append(
            {
                "batch_size": batch_size,
                "episodes_per_sample": episodes,
                "environment_steps_per_sample": episodes * args.horizon,
                "measurement_order": [str(device) for device in device_order],
                "cpu": cpu,
                "cuda": cuda,
                "median_cuda_speedup_vs_cpu": speedup,
            }
        )

    cpu_components = components["cpu"]
    return {
        "schema_version": SCHEMA_VERSION,
        "scope": "preloaded_public_run_rollout",
        "git": _git_metadata(),
        "scenario": {
            "name": args.scenario,
            "digest": cpu_components.scenario.digest,
            "components_digest": next(iter(component_digests)),
            "num_nodes": cpu_components.graph.num_nodes,
            "num_edges": cpu_components.graph.num_edges,
            "num_skus": cpu_components.graph.num_skus,
            "num_actions": cpu_components.graph.num_actions,
            "max_lead_time": cpu_components.lead_time_module.L_max,
        },
        "workload": {
            "policy": "dynamic_ss",
            "horizon": args.horizon,
            "cycles_per_sample": args.cycles_per_sample,
            "warmups": args.warmups,
            "repeats": args.repeats,
            "seed_start": 0,
            "store_trajectories": False,
        },
        "runtime": _runtime_metadata(cuda_device),
        "batches": batches,
    }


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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
