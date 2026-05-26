"""Run TS1 ``(s, S)`` SKU sweep rollout timing benchmarks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SKU_COUNTS = (50, 250, 500)
DEFAULT_EPISODE_COUNTS = (1000, 5000, 10000)
DEFAULT_CPU_NUM_ENVS = 128
DEFAULT_GPU_GLOBAL_NUM_ENVS = 196_608
DEFAULT_GPU_WORLD_SIZE = 8
SCHEMA_VERSION = "2"


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.worker:
        row = _run_cpu_worker(args)
        print(json.dumps(row, sort_keys=True), flush=True)
        return 0
    return _run_driver(args)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--execution-mode",
        choices=["cpu_single_process", "gpu_8x_concurrent"],
        default="cpu_single_process",
    )
    parser.add_argument("--sku-counts", nargs="+", default=[str(c) for c in DEFAULT_SKU_COUNTS])
    parser.add_argument(
        "--episode-counts",
        nargs="+",
        default=[str(c) for c in DEFAULT_EPISODE_COUNTS],
    )
    parser.add_argument("--episode-horizon", type=int, default=90)
    parser.add_argument("--num-envs", type=int, default=DEFAULT_CPU_NUM_ENVS)
    parser.add_argument("--global-num-envs", type=int, default=DEFAULT_GPU_GLOBAL_NUM_ENVS)
    parser.add_argument("--world-size", type=int, default=DEFAULT_GPU_WORLD_SIZE)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--cpu-timeout-seconds", type=float, default=7200.0)
    parser.add_argument("--cuda-timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Rebuild summary, manifest, and hashes from existing timing rows.",
    )

    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-phase", choices=["warmup", "timed"], help=argparse.SUPPRESS)
    parser.add_argument("--worker-repeat", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--worker-sku-count", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--worker-num-episodes", type=int, help=argparse.SUPPRESS)
    return parser


def _run_driver(args: argparse.Namespace) -> int:
    if args.finalize_only:
        return _run_finalize_only(args)
    if args.execution_mode == "gpu_8x_concurrent":
        return _run_distributed_gpu_driver(args)
    return _run_cpu_driver(args)


def _run_finalize_only(args: argparse.Namespace) -> int:
    generated_dir = args.generated_dir.resolve()
    output_dir = args.output_dir.resolve()
    timing_path = output_dir / "timing_rows.jsonl"
    rank_timing_path = output_dir / "rank_timing_rows.jsonl"
    sku_counts = _parse_count_args(args.sku_counts)
    episode_counts = _parse_count_args(args.episode_counts)
    run_id = _run_id_from_output(output_dir)
    _finalize_outputs(
        args,
        timing_path=timing_path,
        rank_timing_path=rank_timing_path,
        generated_dir=generated_dir,
        output_dir=output_dir,
        run_id=run_id,
        sku_counts=sku_counts,
        episode_counts=episode_counts,
    )
    return 0


def _run_cpu_driver(args: argparse.Namespace) -> int:
    generated_dir = args.generated_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    timing_path = output_dir / "timing_rows.jsonl"
    rank_timing_path = output_dir / "rank_timing_rows.jsonl"
    rank_timing_path.touch(exist_ok=True)

    sku_counts = _parse_count_args(args.sku_counts)
    episode_counts = _parse_count_args(args.episode_counts)
    run_id = _run_id_from_output(output_dir)

    _prepare_timing_files(args, timing_path, rank_timing_path)
    seen_keys = _read_existing_aggregate_keys(timing_path) if args.skip_existing else set()
    with timing_path.open("a") as handle:
        for sku_count in sku_counts:
            dims = _variant_dimensions(generated_dir, sku_count)
            for num_episodes in episode_counts:
                pair_failed = False
                for warmup_repeat in range(args.warmups):
                    key = _aggregate_key(
                        args.execution_mode,
                        sku_count,
                        num_episodes,
                        "warmup",
                        warmup_repeat,
                    )
                    if key in seen_keys:
                        continue
                    row = _run_cpu_worker_subprocess(
                        args,
                        run_id=run_id,
                        sku_count=sku_count,
                        num_episodes=num_episodes,
                        phase="warmup",
                        repeat=warmup_repeat,
                        dims=dims,
                    )
                    _write_row(handle, row)
                    if row["status"] != "success":
                        pair_failed = True
                        if args.fail_fast:
                            _finalize_outputs(
                                args,
                                timing_path=timing_path,
                                rank_timing_path=rank_timing_path,
                                generated_dir=generated_dir,
                                output_dir=output_dir,
                                run_id=run_id,
                                sku_counts=sku_counts,
                                episode_counts=episode_counts,
                            )
                            return 1
                        break

                if pair_failed:
                    for repeat in range(args.repeats):
                        key = _aggregate_key(
                            args.execution_mode,
                            sku_count,
                            num_episodes,
                            "timed",
                            repeat,
                        )
                        if key not in seen_keys:
                            _write_row(
                                handle,
                                _skip_row(
                                    args,
                                    run_id,
                                    sku_count,
                                    num_episodes,
                                    "cpu",
                                    "cpu_single_process",
                                    repeat,
                                    dims,
                                    num_envs=args.num_envs,
                                    global_num_envs=args.num_envs,
                                    per_rank_num_envs=args.num_envs,
                                    world_size=1,
                                    rank=0,
                                    local_rank=0,
                                ),
                            )
                    continue

                for repeat in range(args.repeats):
                    key = _aggregate_key(
                        args.execution_mode,
                        sku_count,
                        num_episodes,
                        "timed",
                        repeat,
                    )
                    if key in seen_keys:
                        continue
                    row = _run_cpu_worker_subprocess(
                        args,
                        run_id=run_id,
                        sku_count=sku_count,
                        num_episodes=num_episodes,
                        phase="timed",
                        repeat=repeat,
                        dims=dims,
                    )
                    _write_row(handle, row)
                    if row["status"] != "success" and args.fail_fast:
                        _finalize_outputs(
                            args,
                            timing_path=timing_path,
                            rank_timing_path=rank_timing_path,
                            generated_dir=generated_dir,
                            output_dir=output_dir,
                            run_id=run_id,
                            sku_counts=sku_counts,
                            episode_counts=episode_counts,
                        )
                        return 1

    _finalize_outputs(
        args,
        timing_path=timing_path,
        rank_timing_path=rank_timing_path,
        generated_dir=generated_dir,
        output_dir=output_dir,
        run_id=run_id,
        sku_counts=sku_counts,
        episode_counts=episode_counts,
    )
    return 0


def _run_distributed_gpu_driver(args: argparse.Namespace) -> int:
    if not torch.distributed.is_available():
        raise RuntimeError("torch.distributed is not available")
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        raise RuntimeError("gpu_8x_concurrent must be launched under torchrun")

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != args.world_size:
        raise ValueError(f"torchrun world size {world_size} != --world-size {args.world_size}")
    if args.global_num_envs % world_size != 0:
        raise ValueError("--global-num-envs must be divisible by --world-size")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not visible to the distributed benchmark")
    if torch.cuda.device_count() < world_size:
        raise RuntimeError(
            f"Need at least {world_size} visible CUDA devices, found {torch.cuda.device_count()}"
        )

    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group(
        backend="nccl",
        device_id=torch.device(f"cuda:{local_rank}"),
    )
    try:
        return _run_distributed_gpu_loop(args, rank, local_rank, world_size)
    finally:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def _run_distributed_gpu_loop(
    args: argparse.Namespace,
    rank: int,
    local_rank: int,
    world_size: int,
) -> int:
    generated_dir = args.generated_dir.resolve()
    output_dir = args.output_dir.resolve()
    timing_path = output_dir / "timing_rows.jsonl"
    rank_timing_path = output_dir / "rank_timing_rows.jsonl"
    sku_counts = _parse_count_args(args.sku_counts)
    episode_counts = _parse_count_args(args.episode_counts)
    run_id = _run_id_from_output(output_dir)
    per_rank_num_envs = args.global_num_envs // world_size

    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        if args.finalize_only:
            rank_timing_path.touch(exist_ok=True)
            _finalize_outputs(
                args,
                timing_path=timing_path,
                rank_timing_path=rank_timing_path,
                generated_dir=generated_dir,
                output_dir=output_dir,
                run_id=run_id,
                sku_counts=sku_counts,
                episode_counts=episode_counts,
            )
    torch.distributed.barrier()
    if args.finalize_only:
        return 0

    if rank == 0:
        _prepare_timing_files(args, timing_path, rank_timing_path)
        seen_keys = _read_existing_aggregate_keys(timing_path) if args.skip_existing else set()
    else:
        seen_keys = set()
    seen_holder: list[Any] = [seen_keys]
    torch.distributed.broadcast_object_list(seen_holder, src=0)
    seen_keys = seen_holder[0]

    device = f"cuda:{local_rank}"
    for sku_count in sku_counts:
        bundle, setup_row = _prepare_rank_bundle(
            args,
            generated_dir=generated_dir,
            run_id=run_id,
            sku_count=sku_count,
            device=device,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            per_rank_num_envs=per_rank_num_envs,
        )
        setup_rows = _gather_rank_rows(setup_row)
        setup_failed = any(row["status"] != "success" for row in setup_rows)
        if rank == 0 and setup_failed:
            _write_rank_rows(rank_timing_path, setup_rows)
            with timing_path.open("a") as handle:
                for num_episodes in episode_counts:
                    aggregate = _aggregate_rank_rows(
                        args,
                        run_id=run_id,
                        sku_count=sku_count,
                        num_episodes=num_episodes,
                        phase="setup",
                        repeat=-1,
                        rank_rows=setup_rows,
                        world_size=world_size,
                        per_rank_num_envs=per_rank_num_envs,
                    )
                    _write_row(handle, aggregate)
                    for repeat in range(args.repeats):
                        _write_row(
                            handle,
                            _skip_row(
                                args,
                                run_id,
                                sku_count,
                                num_episodes,
                                "cuda:all",
                                "gpu_8x_concurrent",
                                repeat,
                                _dims_from_rank_rows(setup_rows),
                                num_envs=args.global_num_envs,
                                global_num_envs=args.global_num_envs,
                                per_rank_num_envs=per_rank_num_envs,
                                world_size=world_size,
                                rank=-1,
                                local_rank=-1,
                            ),
                        )
        if setup_failed:
            continue

        for num_episodes in episode_counts:
            pair_failed = False
            for warmup_repeat in range(args.warmups):
                should_skip = _distributed_should_skip(
                    seen_keys,
                    args.execution_mode,
                    sku_count,
                    num_episodes,
                    "warmup",
                    warmup_repeat,
                )
                if should_skip:
                    continue
                aggregate = _run_distributed_rollout_once(
                    args,
                    bundle=bundle,
                    run_id=run_id,
                    sku_count=sku_count,
                    num_episodes=num_episodes,
                    phase="warmup",
                    repeat=warmup_repeat,
                    device=device,
                    rank=rank,
                    local_rank=local_rank,
                    world_size=world_size,
                    per_rank_num_envs=per_rank_num_envs,
                    timing_path=timing_path,
                    rank_timing_path=rank_timing_path,
                )
                success = aggregate is not None and aggregate["status"] == "success"
                success = _broadcast_bool(success, src=0)
                if not success:
                    pair_failed = True
                    if args.fail_fast:
                        return 1
                    break

            if pair_failed:
                if rank == 0:
                    dims = bundle["dims"]
                    with timing_path.open("a") as handle:
                        for repeat in range(args.repeats):
                            _write_row(
                                handle,
                                _skip_row(
                                    args,
                                    run_id,
                                    sku_count,
                                    num_episodes,
                                    "cuda:all",
                                    "gpu_8x_concurrent",
                                    repeat,
                                    dims,
                                    num_envs=args.global_num_envs,
                                    global_num_envs=args.global_num_envs,
                                    per_rank_num_envs=per_rank_num_envs,
                                    world_size=world_size,
                                    rank=-1,
                                    local_rank=-1,
                                ),
                            )
                continue

            for repeat in range(args.repeats):
                should_skip = _distributed_should_skip(
                    seen_keys,
                    args.execution_mode,
                    sku_count,
                    num_episodes,
                    "timed",
                    repeat,
                )
                if should_skip:
                    continue
                aggregate = _run_distributed_rollout_once(
                    args,
                    bundle=bundle,
                    run_id=run_id,
                    sku_count=sku_count,
                    num_episodes=num_episodes,
                    phase="timed",
                    repeat=repeat,
                    device=device,
                    rank=rank,
                    local_rank=local_rank,
                    world_size=world_size,
                    per_rank_num_envs=per_rank_num_envs,
                    timing_path=timing_path,
                    rank_timing_path=rank_timing_path,
                )
                success = aggregate is not None and aggregate["status"] == "success"
                success = _broadcast_bool(success, src=0)
                if not success and args.fail_fast:
                    return 1

    torch.distributed.barrier()
    if rank == 0:
        _finalize_outputs(
            args,
            timing_path=timing_path,
            rank_timing_path=rank_timing_path,
            generated_dir=generated_dir,
            output_dir=output_dir,
            run_id=run_id,
            sku_counts=sku_counts,
            episode_counts=episode_counts,
        )
    torch.distributed.barrier()
    return 0


def _distributed_should_skip(
    seen_keys: set[tuple[str, int, int, str, int]],
    execution_mode: str,
    sku_count: int,
    num_episodes: int,
    phase: str,
    repeat: int,
) -> bool:
    return _aggregate_key(execution_mode, sku_count, num_episodes, phase, repeat) in seen_keys


def _run_cpu_worker_subprocess(
    args: argparse.Namespace,
    *,
    run_id: str,
    sku_count: int,
    num_episodes: int,
    phase: str,
    repeat: int,
    dims: dict[str, int | None],
) -> dict[str, Any]:
    timeout_seconds = _timeout_for_device(args, "cpu")
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--generated-dir",
        str(args.generated_dir.resolve()),
        "--output-dir",
        str(args.output_dir.resolve()),
        "--execution-mode",
        "cpu_single_process",
        "--episode-horizon",
        str(args.episode_horizon),
        "--num-envs",
        str(args.num_envs),
        "--seed-start",
        str(args.seed_start),
        "--worker-phase",
        phase,
        "--worker-repeat",
        str(repeat),
        "--worker-sku-count",
        str(sku_count),
        "--worker-num-episodes",
        str(num_episodes),
    ]

    started_at = _utc_now()
    start = time.perf_counter()
    try:
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        return _base_row(
            args,
            run_id,
            sku_count,
            num_episodes,
            "cpu",
            "cpu_single_process",
            phase,
            repeat,
            dims,
            status="timeout",
            started_at_utc=started_at,
            finished_at_utc=_utc_now(),
            wall_clock_seconds=time.perf_counter() - start,
            num_envs=args.num_envs,
            global_num_envs=args.num_envs,
            per_rank_num_envs=args.num_envs,
            world_size=1,
            rank=0,
            local_rank=0,
            error_type="TimeoutExpired",
            error_message=f"Timed out after {timeout_seconds} seconds: {exc}",
        )

    stdout = result.stdout.strip()
    if result.returncode == 0 and stdout:
        try:
            return json.loads(stdout.splitlines()[-1])
        except json.JSONDecodeError as exc:
            error_type = "InvalidWorkerJson"
            error_message = f"{exc}; stdout={stdout[-1000:]!r}; stderr={result.stderr[-1000:]!r}"
    else:
        error_type = "WorkerProcessError"
        error_message = (
            f"returncode={result.returncode}; "
            f"stdout={stdout[-1000:]!r}; stderr={result.stderr[-1000:]!r}"
        )

    return _base_row(
        args,
        run_id,
        sku_count,
        num_episodes,
        "cpu",
        "cpu_single_process",
        phase,
        repeat,
        dims,
        status="error",
        started_at_utc=started_at,
        finished_at_utc=_utc_now(),
        wall_clock_seconds=time.perf_counter() - start,
        num_envs=args.num_envs,
        global_num_envs=args.num_envs,
        per_rank_num_envs=args.num_envs,
        world_size=1,
        rank=0,
        local_rank=0,
        error_type=error_type,
        error_message=error_message,
    )


def _run_cpu_worker(args: argparse.Namespace) -> dict[str, Any]:
    generated_dir = args.generated_dir.resolve()
    output_dir = args.output_dir.resolve()
    run_id = _run_id_from_output(output_dir)
    sku_count = args.worker_sku_count
    num_episodes = args.worker_num_episodes
    phase = args.worker_phase
    repeat = args.worker_repeat
    dims = _variant_dimensions(generated_dir, sku_count)
    started_at = _utc_now()
    wall_clock_seconds: float | None = None

    try:
        bundle = _load_rollout_bundle(generated_dir, sku_count, "cpu")
        dims = bundle["dims"]
        seeds = list(range(args.seed_start, args.seed_start + num_episodes))
        start = time.perf_counter()
        result = _call_run_rollout(
            bundle,
            num_envs=args.num_envs,
            episode_horizon=args.episode_horizon,
            device="cpu",
            num_episodes=num_episodes,
            seeds=seeds,
        )
        wall_clock_seconds = time.perf_counter() - start
        return _base_row(
            args,
            run_id,
            sku_count,
            num_episodes,
            "cpu",
            "cpu_single_process",
            phase,
            repeat,
            dims,
            status="success",
            started_at_utc=started_at,
            finished_at_utc=_utc_now(),
            wall_clock_seconds=wall_clock_seconds,
            num_envs=args.num_envs,
            global_num_envs=args.num_envs,
            per_rank_num_envs=args.num_envs,
            world_size=1,
            rank=0,
            local_rank=0,
            experiment_config=str(_experiment_path(generated_dir, sku_count)),
            network_dir=str(bundle["experiment_config"].network),
            demand_config=str(_demand_path(generated_dir, sku_count)),
            policy_config=str(_policy_path(generated_dir, sku_count)),
            result_num_episodes=result.num_episodes,
        )
    except Exception as exc:
        return _base_row(
            args,
            run_id,
            sku_count,
            num_episodes,
            "cpu",
            "cpu_single_process",
            phase,
            repeat,
            dims,
            status="setup_error" if wall_clock_seconds is None else "error",
            started_at_utc=started_at,
            finished_at_utc=_utc_now(),
            wall_clock_seconds=wall_clock_seconds,
            num_envs=args.num_envs,
            global_num_envs=args.num_envs,
            per_rank_num_envs=args.num_envs,
            world_size=1,
            rank=0,
            local_rank=0,
            error_type=type(exc).__name__,
            error_message=f"{exc}\n{traceback.format_exc(limit=8)}",
        )


def _prepare_rank_bundle(
    args: argparse.Namespace,
    *,
    generated_dir: Path,
    run_id: str,
    sku_count: int,
    device: str,
    rank: int,
    local_rank: int,
    world_size: int,
    per_rank_num_envs: int,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    dims = _variant_dimensions(generated_dir, sku_count)
    started_at = _utc_now()
    try:
        bundle = _load_rollout_bundle(generated_dir, sku_count, device)
        dims = bundle["dims"]
        row = _base_row(
            args,
            run_id,
            sku_count,
            0,
            device,
            "gpu_8x_concurrent",
            "setup",
            -1,
            dims,
            status="success",
            started_at_utc=started_at,
            finished_at_utc=_utc_now(),
            wall_clock_seconds=None,
            num_envs=per_rank_num_envs,
            global_num_envs=args.global_num_envs,
            per_rank_num_envs=per_rank_num_envs,
            world_size=world_size,
            rank=rank,
            local_rank=local_rank,
            experiment_config=str(_experiment_path(generated_dir, sku_count)),
            network_dir=str(bundle["experiment_config"].network),
            demand_config=str(_demand_path(generated_dir, sku_count)),
            policy_config=str(_policy_path(generated_dir, sku_count)),
        )
        return bundle, row
    except Exception as exc:
        row = _base_row(
            args,
            run_id,
            sku_count,
            0,
            device,
            "gpu_8x_concurrent",
            "setup",
            -1,
            dims,
            status="setup_error",
            started_at_utc=started_at,
            finished_at_utc=_utc_now(),
            wall_clock_seconds=None,
            num_envs=per_rank_num_envs,
            global_num_envs=args.global_num_envs,
            per_rank_num_envs=per_rank_num_envs,
            world_size=world_size,
            rank=rank,
            local_rank=local_rank,
            error_type=type(exc).__name__,
            error_message=f"{exc}\n{traceback.format_exc(limit=8)}",
        )
        return None, row


def _run_distributed_rollout_once(
    args: argparse.Namespace,
    *,
    bundle: dict[str, Any] | None,
    run_id: str,
    sku_count: int,
    num_episodes: int,
    phase: str,
    repeat: int,
    device: str,
    rank: int,
    local_rank: int,
    world_size: int,
    per_rank_num_envs: int,
    timing_path: Path,
    rank_timing_path: Path,
) -> dict[str, Any] | None:
    rank_seed_start, rank_seed_count = _seed_shard(args.seed_start, num_episodes, rank, world_size)
    dims = (
        bundle["dims"] if bundle is not None else _variant_dimensions(args.generated_dir, sku_count)
    )
    started_at = _utc_now()
    wall_clock_seconds: float | None = None
    gpu_peak_memory: int | None = None
    try:
        if bundle is None:
            raise RuntimeError("Rank setup did not produce a rollout bundle")
        seeds = list(range(rank_seed_start, rank_seed_start + rank_seed_count))
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        torch.distributed.barrier()
        start = time.perf_counter()
        result = _call_run_rollout(
            bundle,
            num_envs=per_rank_num_envs,
            episode_horizon=args.episode_horizon,
            device=device,
            num_episodes=rank_seed_count,
            seeds=seeds,
        )
        torch.cuda.synchronize(device)
        wall_clock_seconds = time.perf_counter() - start
        gpu_peak_memory = torch.cuda.max_memory_allocated(device)
        row = _base_row(
            args,
            run_id,
            sku_count,
            num_episodes,
            device,
            "gpu_8x_concurrent",
            phase,
            repeat,
            dims,
            status="success",
            started_at_utc=started_at,
            finished_at_utc=_utc_now(),
            wall_clock_seconds=wall_clock_seconds,
            num_envs=per_rank_num_envs,
            global_num_envs=args.global_num_envs,
            per_rank_num_envs=per_rank_num_envs,
            world_size=world_size,
            rank=rank,
            local_rank=local_rank,
            seed_start=rank_seed_start,
            seed_count=rank_seed_count,
            gpu_peak_memory_bytes=gpu_peak_memory,
            experiment_config=str(_experiment_path(args.generated_dir.resolve(), sku_count)),
            network_dir=str(bundle["experiment_config"].network),
            demand_config=str(_demand_path(args.generated_dir.resolve(), sku_count)),
            policy_config=str(_policy_path(args.generated_dir.resolve(), sku_count)),
            result_num_episodes=result.num_episodes,
        )
    except Exception as exc:
        try:
            torch.cuda.synchronize(device)
            gpu_peak_memory = torch.cuda.max_memory_allocated(device)
        except Exception:
            gpu_peak_memory = None
        row = _base_row(
            args,
            run_id,
            sku_count,
            num_episodes,
            device,
            "gpu_8x_concurrent",
            phase,
            repeat,
            dims,
            status="error",
            started_at_utc=started_at,
            finished_at_utc=_utc_now(),
            wall_clock_seconds=wall_clock_seconds,
            num_envs=per_rank_num_envs,
            global_num_envs=args.global_num_envs,
            per_rank_num_envs=per_rank_num_envs,
            world_size=world_size,
            rank=rank,
            local_rank=local_rank,
            seed_start=rank_seed_start,
            seed_count=rank_seed_count,
            gpu_peak_memory_bytes=gpu_peak_memory,
            error_type=type(exc).__name__,
            error_message=f"{exc}\n{traceback.format_exc(limit=8)}",
        )

    rank_rows = _gather_rank_rows(row)
    if rank != 0:
        return None
    _write_rank_rows(rank_timing_path, rank_rows)
    aggregate = _aggregate_rank_rows(
        args,
        run_id=run_id,
        sku_count=sku_count,
        num_episodes=num_episodes,
        phase=phase,
        repeat=repeat,
        rank_rows=rank_rows,
        world_size=world_size,
        per_rank_num_envs=per_rank_num_envs,
    )
    with timing_path.open("a") as handle:
        _write_row(handle, aggregate)
    return aggregate


def _load_rollout_bundle(generated_dir: Path, sku_count: int, device: str) -> dict[str, Any]:
    from inventory_lab.config.experiment import load_experiment, validate_experiment_consistency
    from inventory_lab.config.simulator import resolve_device
    from inventory_lab.graph.compiler import compile_graph
    from inventory_lab.policies.ss_policy import SSPolicy
    from inventory_lab.sim.costs import CostModule
    from inventory_lab.sim.demand import DemandSampler
    from inventory_lab.sim.lead_time import LeadTimeModule
    from inventory_lab.sim.state import build_initial_inventory_fn

    experiment_path = _experiment_path(generated_dir, sku_count)
    experiment_config = load_experiment(experiment_path, base_dir=REPO_ROOT)
    resolved_device = resolve_device(device)
    graph = compile_graph(experiment_config.network, device=resolved_device)
    _apply_capacity_config(graph, experiment_config)
    errors = validate_experiment_consistency(experiment_config, graph)
    if errors:
        details = "\n".join(f"- {msg}" for msg in errors)
        raise ValueError(f"Experiment config is inconsistent with graph:\n{details}")

    policy = SSPolicy(experiment_config.policy, graph)
    cost_module = CostModule(experiment_config.cost, graph, device=resolved_device)
    demand_sampler = DemandSampler(experiment_config.demand, graph, device=resolved_device)
    lead_time_module = LeadTimeModule(experiment_config.lead_time, graph, device=resolved_device)
    initial_inventory_fn = build_initial_inventory_fn(
        experiment_config.simulator,
        graph,
        resolved_device,
        policy_config=experiment_config.policy,
    )
    return {
        "experiment_config": experiment_config,
        "graph": graph,
        "policy": policy,
        "cost_module": cost_module,
        "demand_sampler": demand_sampler,
        "lead_time_module": lead_time_module,
        "initial_inventory_fn": initial_inventory_fn,
        "dims": {
            "num_nodes": graph.num_nodes,
            "num_edges": graph.num_edges,
            "num_skus": graph.num_skus,
            "num_actions": graph.num_actions,
        },
    }


def _call_run_rollout(
    bundle: dict[str, Any],
    *,
    num_envs: int,
    episode_horizon: int,
    device: str,
    num_episodes: int,
    seeds: list[int],
) -> Any:
    from inventory_lab.sim.rollout import run_rollout

    return run_rollout(
        num_envs=num_envs,
        episode_horizon=episode_horizon,
        device=device,
        graph=bundle["graph"],
        policy=bundle["policy"],
        cost_module=bundle["cost_module"],
        demand_sampler=bundle["demand_sampler"],
        lead_time_module=bundle["lead_time_module"],
        num_episodes=num_episodes,
        seeds=seeds,
        store_trajectories=False,
        initial_inventory_fn=bundle["initial_inventory_fn"],
    )


def _aggregate_rank_rows(
    args: argparse.Namespace,
    *,
    run_id: str,
    sku_count: int,
    num_episodes: int,
    phase: str,
    repeat: int,
    rank_rows: list[dict[str, Any]],
    world_size: int,
    per_rank_num_envs: int,
) -> dict[str, Any]:
    dims = _dims_from_rank_rows(rank_rows)
    statuses = [row.get("status") for row in rank_rows]
    success = statuses and all(status == "success" for status in statuses)
    wall_clock_seconds = (
        max(float(row["wall_clock_seconds"]) for row in rank_rows)
        if success and all(row.get("wall_clock_seconds") is not None for row in rank_rows)
        else None
    )
    gpu_peak_values = [
        int(row["gpu_peak_memory_bytes"])
        for row in rank_rows
        if row.get("gpu_peak_memory_bytes") is not None
    ]
    started_at = min(str(row["started_at_utc"]) for row in rank_rows)
    finished_at = max(str(row["finished_at_utc"]) for row in rank_rows)
    error_rows = [row for row in rank_rows if row.get("status") != "success"]
    error_type = None
    error_message = None
    if error_rows:
        error_type = ",".join(sorted({str(row.get("error_type")) for row in error_rows}))
        error_message = "\n".join(
            f"rank {row.get('rank')}: {row.get('error_message')}" for row in error_rows
        )

    return _base_row(
        args,
        run_id,
        sku_count,
        num_episodes,
        "cuda:all",
        "gpu_8x_concurrent",
        phase,
        repeat,
        dims,
        status="success" if success else "error",
        started_at_utc=started_at,
        finished_at_utc=finished_at,
        wall_clock_seconds=wall_clock_seconds,
        num_envs=args.global_num_envs,
        global_num_envs=args.global_num_envs,
        per_rank_num_envs=per_rank_num_envs,
        world_size=world_size,
        rank=-1,
        local_rank=-1,
        seed_start=args.seed_start,
        seed_count=num_episodes,
        gpu_peak_memory_bytes=max(gpu_peak_values) if gpu_peak_values else None,
        experiment_config=str(_experiment_path(args.generated_dir.resolve(), sku_count)),
        network_dir=_first_non_null([row.get("network_dir") for row in rank_rows]),
        demand_config=str(_demand_path(args.generated_dir.resolve(), sku_count)),
        policy_config=str(_policy_path(args.generated_dir.resolve(), sku_count)),
        result_num_episodes=sum(
            int(row.get("result_num_episodes") or 0)
            for row in rank_rows
            if row.get("status") == "success"
        )
        if success
        else None,
        error_type=error_type,
        error_message=error_message,
    )


def _base_row(
    args: argparse.Namespace,
    run_id: str,
    sku_count: int,
    num_episodes: int,
    device: str,
    execution_mode: str,
    phase: str,
    repeat: int,
    dims: dict[str, int | None],
    *,
    status: str,
    started_at_utc: str,
    finished_at_utc: str,
    wall_clock_seconds: float | None,
    num_envs: int | None,
    global_num_envs: int | None,
    per_rank_num_envs: int | None,
    world_size: int,
    rank: int,
    local_rank: int,
    seed_start: int | None = None,
    seed_count: int | None = None,
    gpu_peak_memory_bytes: int | None = None,
    experiment_config: str | None = None,
    network_dir: str | None = None,
    demand_config: str | None = None,
    policy_config: str | None = None,
    result_num_episodes: int | None = None,
    error_type: str | None = None,
    error_message: str | None = None,
) -> dict[str, Any]:
    successful = status == "success" and wall_clock_seconds and wall_clock_seconds > 0
    completed_episodes = result_num_episodes if result_num_episodes is not None else num_episodes
    episodes_per_second = completed_episodes / wall_clock_seconds if successful else None
    sim_steps_per_second = (
        completed_episodes * args.episode_horizon / wall_clock_seconds if successful else None
    )
    generated_dir = args.generated_dir.resolve()
    experiment_config = experiment_config or str(_experiment_path(generated_dir, sku_count))
    network_dir = network_dir or str(generated_dir / f"k_{sku_count:03d}" / "network")
    demand_config = demand_config or str(_demand_path(generated_dir, sku_count))
    policy_config = policy_config or str(_policy_path(generated_dir, sku_count))
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "variant_id": f"ts1_ss_sku_sweep_k{sku_count:03d}",
        "sku_count": sku_count,
        "num_nodes": dims.get("num_nodes"),
        "num_edges": dims.get("num_edges"),
        "num_skus": dims.get("num_skus"),
        "num_actions": dims.get("num_actions"),
        "device": device,
        "device_type": "cuda" if device.startswith("cuda") else "cpu",
        "execution_mode": execution_mode,
        "world_size": world_size,
        "rank": rank,
        "local_rank": local_rank,
        "phase": phase,
        "repeat": repeat,
        "status": status,
        "num_episodes": num_episodes,
        "episode_horizon": args.episode_horizon,
        "num_envs": num_envs,
        "global_num_envs": global_num_envs,
        "per_rank_num_envs": per_rank_num_envs,
        "seed_start": args.seed_start if seed_start is None else seed_start,
        "seed_count": num_episodes if seed_count is None else seed_count,
        "wall_clock_seconds": wall_clock_seconds,
        "episodes_per_second": episodes_per_second,
        "sim_steps_per_second": sim_steps_per_second,
        "gpu_peak_memory_bytes": gpu_peak_memory_bytes,
        "cpu_thread_env": _cpu_thread_env(),
        "timeout_seconds": _timeout_for_device(args, device),
        "started_at_utc": started_at_utc,
        "finished_at_utc": finished_at_utc,
        "experiment_config": experiment_config,
        "network_dir": network_dir,
        "demand_config": demand_config,
        "policy_config": policy_config,
        "result_num_episodes": result_num_episodes,
        "error_type": error_type,
        "error_message": error_message,
    }


def _skip_row(
    args: argparse.Namespace,
    run_id: str,
    sku_count: int,
    num_episodes: int,
    device: str,
    execution_mode: str,
    repeat: int,
    dims: dict[str, int | None],
    *,
    num_envs: int | None,
    global_num_envs: int | None,
    per_rank_num_envs: int | None,
    world_size: int,
    rank: int,
    local_rank: int,
    reason: str = "Warmup or setup failed for this workload.",
) -> dict[str, Any]:
    now = _utc_now()
    return _base_row(
        args,
        run_id,
        sku_count,
        num_episodes,
        device,
        execution_mode,
        "timed",
        repeat,
        dims,
        status="skipped_after_failure",
        started_at_utc=now,
        finished_at_utc=now,
        wall_clock_seconds=None,
        num_envs=num_envs,
        global_num_envs=global_num_envs,
        per_rank_num_envs=per_rank_num_envs,
        world_size=world_size,
        rank=rank,
        local_rank=local_rank,
        error_type="SkippedAfterFailure",
        error_message=reason,
    )


def _finalize_outputs(
    args: argparse.Namespace,
    *,
    timing_path: Path,
    rank_timing_path: Path,
    generated_dir: Path,
    output_dir: Path,
    run_id: str,
    sku_counts: list[int],
    episode_counts: list[int],
) -> None:
    if not timing_path.exists():
        raise FileNotFoundError(f"{timing_path} does not exist")
    rank_timing_path.touch(exist_ok=True)
    rows = _read_jsonl(timing_path)
    summary_rows = _build_summary_rows(rows)
    summary_csv = output_dir / "summary.csv"
    summary_json = output_dir / "summary.json"
    _write_summary_csv(summary_csv, summary_rows)
    _write_json(summary_json, summary_rows)
    log_path = _append_benchmark_log(output_dir, args, rows, summary_rows)
    _write_manifest(
        args,
        timing_path=timing_path,
        rank_timing_path=rank_timing_path,
        summary_csv=summary_csv,
        summary_json=summary_json,
        log_path=log_path,
        generated_dir=generated_dir,
        output_dir=output_dir,
        run_id=run_id,
        sku_counts=sku_counts,
        episode_counts=episode_counts,
        rows=rows,
        summary_rows=summary_rows,
    )


def _build_summary_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = sorted(
        {
            (int(row["sku_count"]), int(row["num_episodes"]))
            for row in rows
            if row.get("phase") in {"warmup", "timed"}
        }
    )
    summaries: list[dict[str, Any]] = []
    for sku_count, num_episodes in keys:
        workload_rows = [
            row
            for row in rows
            if int(row["sku_count"]) == sku_count and int(row["num_episodes"]) == num_episodes
        ]
        timed_success = [
            row
            for row in workload_rows
            if row.get("phase") == "timed" and row.get("status") == "success"
        ]
        cpu_rows = [
            row for row in timed_success if row.get("execution_mode") == "cpu_single_process"
        ]
        gpu_rows = [
            row for row in timed_success if row.get("execution_mode") == "gpu_8x_concurrent"
        ]
        failure_count = sum(
            1
            for row in workload_rows
            if row.get("phase") in {"setup", "warmup", "timed"} and row.get("status") != "success"
        )
        cpu_median = _median_field(cpu_rows, "wall_clock_seconds")
        gpu_median = _median_field(gpu_rows, "wall_clock_seconds")
        gpu_speedup = (
            cpu_median / gpu_median
            if cpu_median is not None and gpu_median is not None and gpu_median > 0
            else None
        )
        gpu_peak_values = [
            int(row["gpu_peak_memory_bytes"])
            for row in gpu_rows
            if row.get("gpu_peak_memory_bytes") is not None
        ]
        summaries.append(
            {
                "sku_count": sku_count,
                "num_episodes": num_episodes,
                "execution_mode": "cpu_single_process_vs_gpu_8x_concurrent",
                "num_actions": _first_non_null([row.get("num_actions") for row in workload_rows]),
                "cpu_successful_repeats": len(cpu_rows),
                "gpu_successful_repeats": len(gpu_rows),
                "cpu_num_envs": _first_non_null([row.get("num_envs") for row in cpu_rows]),
                "gpu_global_num_envs": _first_non_null(
                    [row.get("global_num_envs") for row in gpu_rows]
                ),
                "gpu_world_size": _first_non_null([row.get("world_size") for row in gpu_rows]),
                "gpu_per_rank_num_envs": _first_non_null(
                    [row.get("per_rank_num_envs") for row in gpu_rows]
                ),
                "cpu_median_seconds": cpu_median,
                "gpu_median_seconds": gpu_median,
                "gpu_speedup": gpu_speedup,
                "cpu_median_episodes_per_second": _median_field(
                    cpu_rows,
                    "episodes_per_second",
                ),
                "gpu_median_episodes_per_second": _median_field(
                    gpu_rows,
                    "episodes_per_second",
                ),
                "gpu_peak_memory_bytes_max": max(gpu_peak_values) if gpu_peak_values else None,
                "failure_count": failure_count,
                "status": _summary_status(cpu_rows, gpu_rows, failure_count),
            }
        )
    return summaries


def _summary_status(
    cpu_rows: list[dict[str, Any]],
    gpu_rows: list[dict[str, Any]],
    failure_count: int,
) -> str:
    if cpu_rows and gpu_rows:
        return "complete_with_failures" if failure_count else "complete"
    if cpu_rows or gpu_rows:
        return "partial_with_failures" if failure_count else "partial"
    return "failed" if failure_count else "no_timed_rows"


def _write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "sku_count",
        "num_episodes",
        "execution_mode",
        "num_actions",
        "cpu_successful_repeats",
        "gpu_successful_repeats",
        "cpu_num_envs",
        "gpu_global_num_envs",
        "gpu_world_size",
        "gpu_per_rank_num_envs",
        "cpu_median_seconds",
        "gpu_median_seconds",
        "gpu_speedup",
        "cpu_median_episodes_per_second",
        "gpu_median_episodes_per_second",
        "gpu_peak_memory_bytes_max",
        "failure_count",
        "status",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_manifest(
    args: argparse.Namespace,
    *,
    timing_path: Path,
    rank_timing_path: Path,
    summary_csv: Path,
    summary_json: Path,
    log_path: Path,
    generated_dir: Path,
    output_dir: Path,
    run_id: str,
    sku_counts: list[int],
    episode_counts: list[int],
    rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
) -> None:
    run_dir = _run_dir_from_output(output_dir)
    manifest_path = run_dir / "manifest.json"
    manifest = _read_json_if_exists(manifest_path)
    if "command" in manifest and "generator_command" not in manifest:
        manifest["generator_command"] = manifest["command"]
    cpu_num_envs = _first_non_null(
        [
            row.get("num_envs")
            for row in rows
            if row.get("execution_mode") == "cpu_single_process" and row.get("phase") == "timed"
        ]
    )
    gpu_global_num_envs = _first_non_null(
        [
            row.get("global_num_envs")
            for row in rows
            if row.get("execution_mode") == "gpu_8x_concurrent" and row.get("phase") == "timed"
        ]
    )
    gpu_world_size = _first_non_null(
        [
            row.get("world_size")
            for row in rows
            if row.get("execution_mode") == "gpu_8x_concurrent" and row.get("phase") == "timed"
        ]
    )
    gpu_per_rank_num_envs = _first_non_null(
        [
            row.get("per_rank_num_envs")
            for row in rows
            if row.get("execution_mode") == "gpu_8x_concurrent" and row.get("phase") == "timed"
        ]
    )
    manifest.update(
        {
            "schema_version": SCHEMA_VERSION,
            "benchmark": "ts1_ss_sku_sweep",
            "run_id": run_id,
            "command": sys.argv,
            "benchmark_command": sys.argv,
            "git_sha": _git_output(["git", "rev-parse", "HEAD"]),
            "dirty_worktree": bool(_git_output(["git", "status", "--short"])),
            "generated_dir": str(generated_dir),
            "output_dir": str(output_dir),
            "workload_settings": {
                "sku_counts": sku_counts,
                "episode_counts": episode_counts,
                "execution_mode": args.execution_mode,
                "episode_horizon": args.episode_horizon,
                "warmups": args.warmups,
                "repeats": args.repeats,
                "seed_start": args.seed_start,
            },
            "benchmark_settings": {
                "cpu_num_envs": cpu_num_envs if cpu_num_envs is not None else args.num_envs,
                "gpu_global_num_envs": (
                    gpu_global_num_envs if gpu_global_num_envs is not None else args.global_num_envs
                ),
                "gpu_world_size": gpu_world_size if gpu_world_size is not None else args.world_size,
                "gpu_per_rank_num_envs": (
                    gpu_per_rank_num_envs
                    if gpu_per_rank_num_envs is not None
                    else args.global_num_envs // args.world_size
                    if args.world_size
                    else None
                ),
                "cpu_timeout_seconds": args.cpu_timeout_seconds,
                "cuda_timeout_seconds": args.cuda_timeout_seconds,
            },
            "hardware_metadata": _hardware_metadata(),
            "row_counts": _row_counts(rows),
            "summary_rows": len(summary_rows),
            "result_files": {
                "timing_rows_jsonl": str(timing_path),
                "rank_timing_rows_jsonl": str(rank_timing_path),
                "summary_csv": str(summary_csv),
                "summary_json": str(summary_json),
                "benchmark_log": str(log_path),
            },
            "result_file_hashes": {
                str(timing_path): _sha256_file(timing_path),
                str(rank_timing_path): _sha256_file(rank_timing_path),
                str(summary_csv): _sha256_file(summary_csv),
                str(summary_json): _sha256_file(summary_json),
                str(log_path): _sha256_file(log_path),
            },
        }
    )
    _write_json(manifest_path, manifest)


def _hardware_metadata() -> dict[str, Any]:
    cuda_devices = []
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            cuda_devices.append(
                {
                    "index": idx,
                    "name": torch.cuda.get_device_name(idx),
                    "total_memory_bytes": props.total_memory,
                    "major": props.major,
                    "minor": props.minor,
                    "multi_processor_count": props.multi_processor_count,
                }
            )
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cuda_devices": cuda_devices,
    }


def _prepare_timing_files(
    args: argparse.Namespace,
    timing_path: Path,
    rank_timing_path: Path,
) -> None:
    if timing_path.exists() and not (args.force or args.skip_existing):
        raise FileExistsError(f"{timing_path} exists; use --force or --skip-existing")
    if args.force and not args.skip_existing:
        if timing_path.exists():
            timing_path.unlink()
        if rank_timing_path.exists():
            rank_timing_path.unlink()
    timing_path.parent.mkdir(parents=True, exist_ok=True)
    rank_timing_path.touch(exist_ok=True)


def _append_benchmark_log(
    output_dir: Path,
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
) -> Path:
    run_dir = _run_dir_from_output(output_dir)
    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "benchmark.log"
    event = {
        "finished_at_utc": _utc_now(),
        "command": sys.argv,
        "execution_mode": args.execution_mode,
        "row_counts": _row_counts(rows),
        "summary_rows": len(summary_rows),
    }
    with log_path.open("a") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")
    return log_path


def _apply_capacity_config(graph: Any, config: Any) -> None:
    supplier = config.simulator.supplier_model
    if supplier is None or supplier.mode != "capacitated" or supplier.capacity_per_period is None:
        return
    graph.supplier_out_cap = torch.where(
        graph.supplier_mask,
        torch.tensor(supplier.capacity_per_period, dtype=torch.float32, device=graph.device),
        graph.supplier_out_cap,
    )
    graph.has_finite_supplier_cap = True


def _variant_dimensions(generated_dir: Path, sku_count: int) -> dict[str, int | None]:
    network_dir = generated_dir / f"k_{sku_count:03d}" / "network"
    try:
        nodes = _read_csv(network_dir / "compiled_nodes.csv")
        edges = _read_csv(network_dir / "compiled_edges.csv")
        edge_skus = _read_csv(network_dir / "compiled_edge_skus.csv")
    except OSError:
        return {"num_nodes": None, "num_edges": None, "num_skus": None, "num_actions": None}
    return {
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "num_skus": len({int(row["sku_id"]) for row in edge_skus}),
        "num_actions": len(edge_skus),
    }


def _dims_from_rank_rows(rank_rows: list[dict[str, Any]]) -> dict[str, int | None]:
    return {
        "num_nodes": _first_non_null([row.get("num_nodes") for row in rank_rows]),
        "num_edges": _first_non_null([row.get("num_edges") for row in rank_rows]),
        "num_skus": _first_non_null([row.get("num_skus") for row in rank_rows]),
        "num_actions": _first_non_null([row.get("num_actions") for row in rank_rows]),
    }


def _seed_shard(
    seed_start: int,
    num_episodes: int,
    rank: int,
    world_size: int,
) -> tuple[int, int]:
    base = num_episodes // world_size
    extra = num_episodes % world_size
    count = base + (1 if rank < extra else 0)
    offset = rank * base + min(rank, extra)
    return seed_start + offset, count


def _gather_rank_rows(row: dict[str, Any]) -> list[dict[str, Any]]:
    gathered: list[dict[str, Any] | None] = [
        None for _ in range(torch.distributed.get_world_size())
    ]
    torch.distributed.all_gather_object(gathered, row)
    return [item for item in gathered if item is not None]


def _write_rank_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("a") as handle:
        for row in rows:
            _write_row(handle, row)


def _broadcast_bool(value: bool, *, src: int) -> bool:
    holder: list[Any] = [value]
    torch.distributed.broadcast_object_list(holder, src=src)
    return bool(holder[0])


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open() as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected manifest object in {path}")
    return data


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _write_row(handle: Any, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, sort_keys=True) + "\n")
    handle.flush()


def _read_existing_aggregate_keys(timing_path: Path) -> set[tuple[str, int, int, str, int]]:
    if not timing_path.exists():
        return set()
    keys: set[tuple[str, int, int, str, int]] = set()
    with timing_path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            keys.add(
                _aggregate_key(
                    str(row["execution_mode"]),
                    int(row["sku_count"]),
                    int(row["num_episodes"]),
                    str(row["phase"]),
                    int(row["repeat"]),
                )
            )
    return keys


def _aggregate_key(
    execution_mode: str,
    sku_count: int,
    num_episodes: int,
    phase: str,
    repeat: int,
) -> tuple[str, int, int, str, int]:
    return (execution_mode, sku_count, num_episodes, phase, repeat)


def _row_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        key = f"{row.get('execution_mode')}:{row.get('phase')}:{row.get('status')}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def _median_field(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [float(row[field]) for row in rows if row.get(field) is not None]
    return median(values) if values else None


def _first_non_null(values: list[Any]) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def _parse_count_args(values: list[str]) -> list[int]:
    counts: list[int] = []
    for value in values:
        for part in value.split(","):
            if not part:
                continue
            if ":" in part:
                pieces = [int(p) for p in part.split(":")]
                if len(pieces) not in (2, 3):
                    raise ValueError(f"Invalid range expression: {part}")
                start, stop = pieces[0], pieces[1]
                step = pieces[2] if len(pieces) == 3 else 1
                if step <= 0:
                    raise ValueError(f"Range step must be positive: {part}")
                counts.extend(range(start, stop + 1, step))
            else:
                counts.append(int(part))
    if not counts:
        raise ValueError("At least one count is required.")
    if any(count <= 0 for count in counts):
        raise ValueError(f"Counts must be positive: {counts}")
    return list(dict.fromkeys(counts))


def _timeout_for_device(args: argparse.Namespace, device: str) -> float | None:
    value = args.cuda_timeout_seconds if device.startswith("cuda") else args.cpu_timeout_seconds
    return None if value is None or value <= 0 else float(value)


def _cpu_thread_env() -> dict[str, Any]:
    return {
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "torch_num_threads": torch.get_num_threads(),
    }


def _run_dir_from_output(output_dir: Path) -> Path:
    output_dir = output_dir.resolve()
    if "results" not in output_dir.parts:
        return output_dir
    parts = output_dir.parts
    index = len(parts) - 1 - list(reversed(parts)).index("results")
    return Path(*parts[:index])


def _run_id_from_output(output_dir: Path) -> str:
    return _run_dir_from_output(output_dir).name


def _experiment_path(generated_dir: Path, sku_count: int) -> Path:
    return (
        generated_dir
        / f"k_{sku_count:03d}"
        / "experiments"
        / f"ts1_experiment_k{sku_count:03d}.yaml"
    )


def _demand_path(generated_dir: Path, sku_count: int) -> Path:
    return generated_dir / f"k_{sku_count:03d}" / "demand" / f"normal_iid_ts1_k{sku_count:03d}.yaml"


def _policy_path(generated_dir: Path, sku_count: int) -> Path:
    return (
        generated_dir / f"k_{sku_count:03d}" / "policies" / f"ss_policy_ts1_k{sku_count:03d}.yaml"
    )


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    raise SystemExit(main())
