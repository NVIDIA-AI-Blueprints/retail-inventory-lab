"""Run semantic smoke checks for TS1 SKU sweep timing workloads."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import benchmarking.ts1_ss_sku_sweep.benchmark_ts1_ss_sku_sweep as runner  # noqa: E402

KPI_KEYS = (
    "total_cost",
    "fill_rate",
    "service_level",
    "holding_cost",
    "lost_sales_cost",
    "fixed_cost",
    "variable_cost",
    "shipping_cost",
    "working_capital_proxy",
    "inventory_turns",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--sku-counts", type=int, nargs="+", required=True)
    parser.add_argument("--episode-counts", type=int, nargs="+", required=True)
    parser.add_argument("--episode-horizon", type=int, required=True)
    parser.add_argument("--devices", nargs="+", default=["cpu", "cuda:0"])
    parser.add_argument(
        "--execution-mode",
        choices=["single_device", "gpu_8x_concurrent"],
        default="single_device",
    )
    parser.add_argument("--global-num-envs", type=int, default=128)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--rtol", type=float, default=2e-2)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    command = sys.argv if argv is None else [sys.argv[0], *argv]
    if args.execution_mode == "gpu_8x_concurrent":
        return _run_distributed(args, command)

    result = _run_single_device(args, command)
    _write_json(args.output, result)
    return 0 if result["passed"] else 1


def _run_single_device(args: argparse.Namespace, command: list[str]) -> dict[str, Any]:
    workloads = []
    comparisons = []
    for sku_count in args.sku_counts:
        for episode_count in args.episode_counts:
            device_results = [
                _run_device_workload(
                    generated_dir=args.generated_dir.resolve(),
                    sku_count=sku_count,
                    episode_count=episode_count,
                    episode_horizon=args.episode_horizon,
                    num_envs=args.num_envs,
                    seed_start=args.seed_start,
                    device=device,
                )
                for device in args.devices
            ]
            workloads.extend(device_results)
            cpu_result = _first_device(device_results, "cpu")
            for result in device_results:
                if cpu_result is not None and result["device"].startswith("cuda"):
                    comparisons.append(_compare_kpis(cpu_result, result, args.rtol, args.atol))

    passed = all(row["passed"] for row in workloads) and all(
        comparison["passed"] for comparison in comparisons
    )
    return {
        "schema_version": "1",
        "benchmark": "ts1_ss_sku_sweep",
        "execution_mode": "single_device",
        "command": command,
        "git_sha": _git_output(["git", "rev-parse", "HEAD"]),
        "dirty_worktree": bool(_git_output(["git", "status", "--short"])),
        "generated_dir": str(args.generated_dir.resolve()),
        "sku_counts": args.sku_counts,
        "episode_counts": args.episode_counts,
        "episode_horizon": args.episode_horizon,
        "seed_start": args.seed_start,
        "tolerance": {"rtol": args.rtol, "atol": args.atol},
        "workloads": workloads,
        "comparisons": comparisons,
        "passed": passed,
    }


def _run_distributed(args: argparse.Namespace, command: list[str]) -> int:
    if "RANK" not in runner.os.environ or "WORLD_SIZE" not in runner.os.environ:
        raise RuntimeError("gpu_8x_concurrent semantic smoke must be launched with torchrun")
    rank = int(runner.os.environ["RANK"])
    local_rank = int(runner.os.environ.get("LOCAL_RANK", rank))
    world_size = int(runner.os.environ["WORLD_SIZE"])
    if world_size != args.world_size:
        raise ValueError(f"torchrun world size {world_size} != --world-size {args.world_size}")
    if args.global_num_envs % world_size != 0:
        raise ValueError("--global-num-envs must be divisible by --world-size")
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        raise RuntimeError("CUDA is not visible to all requested semantic-smoke ranks")

    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group(
        backend="nccl",
        device_id=torch.device(f"cuda:{local_rank}"),
    )
    try:
        result = _distributed_loop(args, command, rank, local_rank, world_size)
        if rank == 0:
            _write_json(args.output, result)
            return 0 if result["passed"] else 1
        return 0
    finally:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def _distributed_loop(
    args: argparse.Namespace,
    command: list[str],
    rank: int,
    local_rank: int,
    world_size: int,
) -> dict[str, Any]:
    per_rank_num_envs = args.global_num_envs // world_size
    aggregate_workloads = []
    for sku_count in args.sku_counts:
        for episode_count in args.episode_counts:
            rank_row = _run_rank_workload(
                generated_dir=args.generated_dir.resolve(),
                sku_count=sku_count,
                episode_count=episode_count,
                episode_horizon=args.episode_horizon,
                per_rank_num_envs=per_rank_num_envs,
                seed_start=args.seed_start,
                rank=rank,
                local_rank=local_rank,
                world_size=world_size,
            )
            rank_rows = _gather_rank_rows(rank_row)
            if rank == 0:
                aggregate_workloads.append(
                    _aggregate_rank_workload(
                        sku_count=sku_count,
                        episode_count=episode_count,
                        rank_rows=rank_rows,
                        world_size=world_size,
                    )
                )
    if rank != 0:
        return {}

    passed = all(workload["passed"] for workload in aggregate_workloads)
    return {
        "schema_version": "1",
        "benchmark": "ts1_ss_sku_sweep",
        "execution_mode": "gpu_8x_concurrent",
        "command": command,
        "git_sha": _git_output(["git", "rev-parse", "HEAD"]),
        "dirty_worktree": bool(_git_output(["git", "status", "--short"])),
        "generated_dir": str(args.generated_dir.resolve()),
        "sku_counts": args.sku_counts,
        "episode_counts": args.episode_counts,
        "episode_horizon": args.episode_horizon,
        "seed_start": args.seed_start,
        "global_num_envs": args.global_num_envs,
        "world_size": world_size,
        "per_rank_num_envs": per_rank_num_envs,
        "workloads": aggregate_workloads,
        "row_counts": {
            "rank_rows": sum(len(workload["rank_rows"]) for workload in aggregate_workloads),
            "aggregate_rows": len(aggregate_workloads),
        },
        "passed": passed,
    }


def _run_device_workload(
    *,
    generated_dir: Path,
    sku_count: int,
    episode_count: int,
    episode_horizon: int,
    num_envs: int,
    seed_start: int,
    device: str,
) -> dict[str, Any]:
    try:
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but torch.cuda.is_available() is false")
        bundle = runner._load_rollout_bundle(generated_dir, sku_count, device)
        result = runner._call_run_rollout(
            bundle,
            num_envs=num_envs,
            episode_horizon=episode_horizon,
            device=device,
            num_episodes=episode_count,
            seeds=list(range(seed_start, seed_start + episode_count)),
        )
        kpis = _summarize_episode_kpis(result.episode_kpis)
        finite = _summary_is_finite(kpis)
        return {
            "sku_count": sku_count,
            "episode_count": episode_count,
            "device": device,
            "num_envs": num_envs,
            "result_num_episodes": result.num_episodes,
            "kpis": kpis,
            "finite_kpis": finite,
            "passed": result.num_episodes == episode_count and finite,
        }
    except Exception as exc:  # pragma: no cover - failure path recorded as artifact.
        return _error_workload(sku_count, episode_count, device, exc)


def _run_rank_workload(
    *,
    generated_dir: Path,
    sku_count: int,
    episode_count: int,
    episode_horizon: int,
    per_rank_num_envs: int,
    seed_start: int,
    rank: int,
    local_rank: int,
    world_size: int,
) -> dict[str, Any]:
    device = f"cuda:{local_rank}"
    rank_seed_start, rank_seed_count = runner._seed_shard(
        seed_start, episode_count, rank, world_size
    )
    try:
        bundle = runner._load_rollout_bundle(generated_dir, sku_count, device)
        torch.cuda.synchronize(device)
        result = runner._call_run_rollout(
            bundle,
            num_envs=per_rank_num_envs,
            episode_horizon=episode_horizon,
            device=device,
            num_episodes=rank_seed_count,
            seeds=list(range(rank_seed_start, rank_seed_start + rank_seed_count)),
        )
        torch.cuda.synchronize(device)
        kpis = _summarize_episode_kpis(result.episode_kpis)
        finite = _summary_is_finite(kpis)
        passed = result.num_episodes == rank_seed_count and finite
        return {
            "sku_count": sku_count,
            "episode_count": episode_count,
            "device": device,
            "rank": rank,
            "local_rank": local_rank,
            "seed_start": rank_seed_start,
            "seed_count": rank_seed_count,
            "result_num_episodes": result.num_episodes,
            "kpis": kpis,
            "finite_kpis": finite,
            "passed": passed,
        }
    except Exception as exc:  # pragma: no cover - failure path recorded as artifact.
        row = _error_workload(sku_count, episode_count, device, exc)
        row.update(
            {
                "rank": rank,
                "local_rank": local_rank,
                "seed_start": rank_seed_start,
                "seed_count": rank_seed_count,
            }
        )
        return row


def _aggregate_rank_workload(
    *,
    sku_count: int,
    episode_count: int,
    rank_rows: list[dict[str, Any]],
    world_size: int,
) -> dict[str, Any]:
    seed_count_sum = sum(int(row.get("seed_count") or 0) for row in rank_rows)
    result_num_episodes = sum(int(row.get("result_num_episodes") or 0) for row in rank_rows)
    passed = (
        len(rank_rows) == world_size
        and seed_count_sum == episode_count
        and result_num_episodes == episode_count
        and all(row.get("passed") for row in rank_rows)
    )
    return {
        "sku_count": sku_count,
        "episode_count": episode_count,
        "rank_rows": rank_rows,
        "rank_row_count": len(rank_rows),
        "seed_count_sum": seed_count_sum,
        "result_num_episodes": result_num_episodes,
        "passed": passed,
    }


def _compare_kpis(
    cpu_result: dict[str, Any],
    cuda_result: dict[str, Any],
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    checks = []
    for key in KPI_KEYS:
        cpu_mean = cpu_result["kpis"].get(key, {}).get("mean")
        cuda_mean = cuda_result["kpis"].get(key, {}).get("mean")
        if cpu_mean is None or cuda_mean is None:
            checks.append({"kpi": key, "passed": False, "reason": "missing"})
            continue
        diff = abs(float(cpu_mean) - float(cuda_mean))
        tolerance = atol + rtol * abs(float(cpu_mean))
        checks.append(
            {
                "kpi": key,
                "cpu_mean": cpu_mean,
                "cuda_mean": cuda_mean,
                "absolute_difference": diff,
                "tolerance": tolerance,
                "passed": diff <= tolerance,
            }
        )
    return {
        "sku_count": cpu_result["sku_count"],
        "episode_count": cpu_result["episode_count"],
        "cpu_device": cpu_result["device"],
        "cuda_device": cuda_result["device"],
        "checks": checks,
        "passed": all(check["passed"] for check in checks),
    }


def _summarize_episode_kpis(episode_kpis: list[dict[str, torch.Tensor]]) -> dict[str, Any]:
    summary = {}
    for key in KPI_KEYS:
        values = []
        for kpis in episode_kpis:
            if key not in kpis:
                continue
            tensor = kpis[key].detach().float().reshape(-1).cpu()
            values.extend(float(value) for value in tensor.tolist())
        if values:
            summary[key] = {
                "count": len(values),
                "mean": sum(values) / len(values),
                "min": min(values),
                "max": max(values),
                "finite": all(math.isfinite(value) for value in values),
            }
    return summary


def _summary_is_finite(summary: dict[str, Any]) -> bool:
    return bool(summary) and all(item.get("finite") for item in summary.values())


def _first_device(rows: list[dict[str, Any]], device: str) -> dict[str, Any] | None:
    for row in rows:
        if row["device"] == device:
            return row
    return None


def _error_workload(
    sku_count: int,
    episode_count: int,
    device: str,
    exc: BaseException,
) -> dict[str, Any]:
    return {
        "sku_count": sku_count,
        "episode_count": episode_count,
        "device": device,
        "kpis": {},
        "finite_kpis": False,
        "passed": False,
        "error_type": type(exc).__name__,
        "error_message": f"{exc}\n{traceback.format_exc(limit=8)}",
    }


def _gather_rank_rows(row: dict[str, Any]) -> list[dict[str, Any]]:
    gathered: list[dict[str, Any] | None] = [
        None for _ in range(torch.distributed.get_world_size())
    ]
    torch.distributed.all_gather_object(gathered, row)
    return [item for item in gathered if item is not None]


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _git_output(args: list[str]) -> str | None:
    try:
        result = subprocess.run(
            args,
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


if __name__ == "__main__":
    raise SystemExit(main())
