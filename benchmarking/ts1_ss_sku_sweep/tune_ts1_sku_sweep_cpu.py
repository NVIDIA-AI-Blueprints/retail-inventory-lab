"""Tune CPU batch and thread settings for the TS1 SKU sweep benchmark."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).with_name("benchmark_ts1_ss_sku_sweep.py")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--sku-counts", type=int, nargs="+", required=True)
    parser.add_argument("--probe-episode-count", type=int, default=256)
    parser.add_argument("--episode-horizon", type=int, default=30)
    parser.add_argument("--num-env-candidates", type=int, nargs="+", required=True)
    parser.add_argument("--thread-candidates", type=int, nargs="+", required=True)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--candidate-timeout-seconds", type=float, default=7200.0)
    parser.add_argument("--cpu-timeout-seconds", type=float, default=7200.0)
    args = parser.parse_args(argv)

    result = tune_cpu(
        generated_dir=args.generated_dir,
        output=args.output,
        work_dir=args.work_dir,
        sku_counts=args.sku_counts,
        probe_episode_count=args.probe_episode_count,
        episode_horizon=args.episode_horizon,
        num_env_candidates=args.num_env_candidates,
        thread_candidates=args.thread_candidates,
        warmups=args.warmups,
        repeats=args.repeats,
        candidate_timeout_seconds=args.candidate_timeout_seconds,
        cpu_timeout_seconds=args.cpu_timeout_seconds,
        command=sys.argv if argv is None else [sys.argv[0], *argv],
    )
    _write_json(args.output, result)
    return 0 if result["passed"] else 1


def tune_cpu(
    *,
    generated_dir: Path,
    output: Path,
    work_dir: Path,
    sku_counts: list[int],
    probe_episode_count: int,
    episode_horizon: int,
    num_env_candidates: list[int],
    thread_candidates: list[int],
    warmups: int,
    repeats: int,
    candidate_timeout_seconds: float,
    cpu_timeout_seconds: float,
    command: list[str],
) -> dict[str, Any]:
    del output
    generated_dir = generated_dir.resolve()
    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[dict[str, Any]] = []
    selections: dict[str, dict[str, Any]] = {}
    for sku_count in sku_counts:
        sku_candidates = []
        for num_envs in num_env_candidates:
            for threads in thread_candidates:
                candidate = _run_candidate(
                    generated_dir=generated_dir,
                    work_dir=work_dir,
                    sku_count=sku_count,
                    num_envs=num_envs,
                    threads=threads,
                    probe_episode_count=probe_episode_count,
                    episode_horizon=episode_horizon,
                    warmups=warmups,
                    repeats=repeats,
                    candidate_timeout_seconds=candidate_timeout_seconds,
                    cpu_timeout_seconds=cpu_timeout_seconds,
                )
                candidates.append(candidate)
                sku_candidates.append(candidate)

        successful = [candidate for candidate in sku_candidates if candidate["passed"]]
        if successful:
            best = max(
                successful,
                key=lambda item: (
                    item["median_episodes_per_second"] or 0.0,
                    -(item["median_seconds"] or float("inf")),
                ),
            )
            selections[str(sku_count)] = {
                "sku_count": sku_count,
                "num_envs": best["num_envs"],
                "threads": best["threads"],
                "thread_env": best["thread_env"],
                "median_seconds": best["median_seconds"],
                "median_episodes_per_second": best["median_episodes_per_second"],
                "source_output_dir": best["output_dir"],
                "selection_rationale": (
                    "Highest median episodes_per_second among passing CPU preflight candidates."
                ),
            }

    required_envs = set(num_env_candidates)
    required_threads = set(thread_candidates)
    passed = (
        set(selections) == {str(sku) for sku in sku_counts}
        and 128 in required_envs
        and any(value > 128 for value in required_envs)
        and 1 in required_threads
        and any(value > 1 for value in required_threads)
    )
    return {
        "schema_version": "1",
        "benchmark": "ts1_ss_sku_sweep",
        "command": command,
        "git_sha": _git_output(["git", "rev-parse", "HEAD"]),
        "dirty_worktree": bool(_git_output(["git", "status", "--short"])),
        "generated_dir": str(generated_dir),
        "work_dir": str(work_dir),
        "probe_settings": {
            "probe_episode_count": probe_episode_count,
            "episode_horizon": episode_horizon,
            "warmups": warmups,
            "repeats": repeats,
            "num_env_candidates": num_env_candidates,
            "thread_candidates": thread_candidates,
        },
        "selected_configurations": selections,
        "candidates": candidates,
        "passed": passed,
        "failure_reason": None
        if passed
        else "Missing passing selections or required sweep values.",
    }


def _run_candidate(
    *,
    generated_dir: Path,
    work_dir: Path,
    sku_count: int,
    num_envs: int,
    threads: int,
    probe_episode_count: int,
    episode_horizon: int,
    warmups: int,
    repeats: int,
    candidate_timeout_seconds: float,
    cpu_timeout_seconds: float,
) -> dict[str, Any]:
    output_dir = work_dir / f"k_{sku_count:03d}_envs_{num_envs}_threads_{threads}"
    thread_env = {
        "OMP_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
        "OPENBLAS_NUM_THREADS": str(threads),
    }
    command = [
        sys.executable,
        str(RUNNER),
        "--generated-dir",
        str(generated_dir),
        "--output-dir",
        str(output_dir),
        "--execution-mode",
        "cpu_single_process",
        "--sku-counts",
        str(sku_count),
        "--episode-counts",
        str(probe_episode_count),
        "--episode-horizon",
        str(episode_horizon),
        "--num-envs",
        str(num_envs),
        "--warmups",
        str(warmups),
        "--repeats",
        str(repeats),
        "--cpu-timeout-seconds",
        str(cpu_timeout_seconds),
        "--force",
    ]
    env = os.environ.copy()
    env.update(thread_env)
    started = time.perf_counter()
    timeout = None if candidate_timeout_seconds <= 0 else candidate_timeout_seconds
    try:
        proc = subprocess.run(
            command,
            cwd=REPO_ROOT,
            env=env,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        status = "completed"
        returncode = proc.returncode
        stdout_tail = proc.stdout[-4000:]
        stderr_tail = proc.stderr[-4000:]
        error = None
    except subprocess.TimeoutExpired as exc:
        status = "timeout"
        returncode = None
        stdout_tail = (exc.stdout or "")[-4000:] if isinstance(exc.stdout, str) else ""
        stderr_tail = (exc.stderr or "")[-4000:] if isinstance(exc.stderr, str) else ""
        error = f"Timed out after {candidate_timeout_seconds} seconds."

    summary = _read_json_if_exists(output_dir / "summary.json", default=[])
    timing_rows = _read_jsonl(output_dir / "timing_rows.jsonl")
    timed_success = [
        row for row in timing_rows if row.get("phase") == "timed" and row.get("status") == "success"
    ]
    failures = [
        row
        for row in timing_rows
        if row.get("phase") in {"warmup", "timed"} and row.get("status") != "success"
    ]
    seconds = [float(row["wall_clock_seconds"]) for row in timed_success]
    eps = [float(row["episodes_per_second"]) for row in timed_success]
    manifest = _read_json_if_exists(output_dir / "manifest.json", default={})
    torch_num_threads = (
        manifest.get("hardware_metadata", {}).get("torch_num_threads")
        if isinstance(manifest, dict)
        else None
    )
    passed = returncode == 0 and len(timed_success) == repeats and not failures
    return {
        "sku_count": sku_count,
        "num_envs": num_envs,
        "threads": threads,
        "thread_env": thread_env,
        "torch_num_threads": torch_num_threads,
        "output_dir": str(output_dir),
        "command": command,
        "status": status,
        "returncode": returncode,
        "elapsed_seconds": time.perf_counter() - started,
        "row_count": len(timing_rows),
        "successful_timed_repeats": len(timed_success),
        "failure_count": len(failures),
        "median_seconds": median(seconds) if seconds else None,
        "median_episodes_per_second": median(eps) if eps else None,
        "summary": summary,
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
        "error": error,
        "passed": passed,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _read_json_if_exists(path: Path, *, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open() as handle:
        return json.load(handle)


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
