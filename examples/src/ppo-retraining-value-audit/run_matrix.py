# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute a fixed registered replay matrix with bounded local CPU concurrency."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import subprocess
import threading
import time
from pathlib import Path

from audit_io import sha256, write_json


def _jobs(partition: str) -> list[list[str]]:
    """Enumerate fixed comparisons without selecting policies from outcomes."""
    jobs = []
    for subject in ("mlp", "gnn"):
        if partition == "screen":
            policies = ["early", "selected", "initial"] + (
                ["late"] if subject == "gnn" else []
            )
            groups = range(1)
        elif partition == "confirm":
            policies = (
                ["early", "selected"] if subject == "mlp" else ["selected", "late"]
            )
            groups = range(2)
        else:
            policies, groups = ["selected"], range(1)
        for group in groups:
            for policy in policies:
                modes = (
                    [("sampled", 0)]
                    if partition == "value"
                    else [("deterministic", 0)]
                    + [("sampled", repeat) for repeat in range(3)]
                )
                for mode, repeat in modes:
                    jobs.append(
                        [
                            "--subject",
                            subject,
                            "--policy",
                            policy,
                            "--partition",
                            partition,
                            "--group",
                            str(group),
                            "--mode",
                            mode,
                            "--repeat",
                            str(repeat),
                            "--days",
                            "2048" if partition == "value" else "545",
                        ]
                    )
            if partition != "value":
                first, second = (
                    ("early", "selected") if subject == "mlp" else ("selected", "late")
                )
                for policy, gates in ((first, second), (second, first)):
                    jobs.append(
                        [
                            "--subject",
                            subject,
                            "--policy",
                            policy,
                            "--gates",
                            gates,
                            "--partition",
                            partition,
                            "--group",
                            str(group),
                            "--mode",
                            "deterministic",
                        ]
                    )
    return jobs


def main() -> None:
    """Persist commands first, run bounded subprocesses, and account for failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--partition", choices=("screen", "confirm", "value"), required=True
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    parser.add_argument("--diagnostic-sku-only", action="store_true")
    parser.add_argument("--include-self-swaps", action="store_true")
    parser.add_argument("--longest-first", action="store_true")
    parser.add_argument("--share-cpu-with-running-matrices", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or not 1 <= args.timeout_seconds <= 10800:
        raise ValueError("Execution exceeds registered local bounds")
    root = Path("runs/ppo-retraining-value-audit")
    if args.share_cpu_with_running_matrices and args.partition != "confirm":
        raise ValueError("Only confirmation can share slots with screen/value matrices")
    commands = [
        [
            "uv",
            "run",
            "--frozen",
            "python",
            "src/ppo-retraining-value-audit/probe.py",
            *job,
        ]
        for job in _jobs(args.partition)
    ]
    if args.include_self_swaps:
        if args.partition != "confirm":
            raise ValueError("Self-swap verification uses confirmation group zero")
        self_root = root / "self-swap"
        self_root.mkdir(exist_ok=False)
        (self_root / "frozen").symlink_to("../frozen", target_is_directory=True)
        (self_root / "registration.json").symlink_to("../registration.json")
        for subject in ("mlp", "gnn"):
            commands.append(
                [
                    "uv",
                    "run",
                    "--frozen",
                    "python",
                    "src/ppo-retraining-value-audit/probe.py",
                    "--root",
                    str(self_root),
                    "--subject",
                    subject,
                    "--policy",
                    "selected",
                    "--gates",
                    "selected",
                    "--partition",
                    "confirm",
                    "--group",
                    "0",
                    "--mode",
                    "deterministic",
                ]
            )
    if args.diagnostic_sku_only:
        commands = [command + ["--diagnostic-sku-only"] for command in commands]
    if args.longest_first:

        def estimated_work(command: list[str]) -> int:
            """Order by architecture/forward-call count, never by policy outcomes."""
            subject = command[command.index("--subject") + 1]
            return (3 if subject == "gnn" else 1) + (2 if "--gates" in command else 0)

        commands.sort(key=estimated_work, reverse=True)
    command_path = root / f"{args.partition}-commands.json"
    if command_path.exists():
        raise FileExistsError(command_path)
    write_json(
        command_path,
        {
            "registered_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "commands": commands,
            "workers": args.workers,
            "per_process_timeout_seconds": args.timeout_seconds,
            "share_cpu_with_running_matrices": args.share_cpu_with_running_matrices,
            "source_hashes": {
                str(path): sha256(path)
                for path in sorted(Path("src/ppo-retraining-value-audit").glob("*.py"))
            },
        },
    )
    log_root = root / "logs" / args.partition
    log_root.mkdir(parents=True, exist_ok=True)
    admission = threading.Condition()
    active = 0

    def external_workers() -> int:
        """Conservatively reserve slots until older processes have exited."""
        if not args.share_cpu_with_running_matrices:
            return 0
        occupied = 0
        for partition in ("screen", "value"):
            manifest = json.loads((root / f"{partition}-commands.json").read_text())
            completed = len(list((root / "logs" / partition).glob("*.json")))
            remaining = len(manifest["commands"]) - completed
            occupied += min(manifest["workers"], max(0, remaining))
        return occupied

    def execute(item: tuple[int, list[str]]) -> dict[str, object]:
        """Execute one fixed replay and retain even failures in the ledger."""
        nonlocal active
        index, command = item
        queued = time.perf_counter()
        with admission:
            while active + external_workers() >= 8:
                if time.perf_counter() - queued > 14400:
                    raise TimeoutError("No CPU slot became available within four hours")
                admission.wait(timeout=5)
            active += 1
        started = time.perf_counter()
        log = log_root / f"{index:03d}.log"
        with log.open("w") as output:
            try:
                result = subprocess.run(
                    command,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    timeout=args.timeout_seconds,
                    check=False,
                )
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 124
        record = {
            "index": index,
            "command": command,
            "returncode": code,
            "elapsed_seconds": time.perf_counter() - started,
            "admission_wait_seconds": started - queued,
            "log": str(log),
        }
        write_json(log.with_suffix(".json"), record)
        with admission:
            active -= 1
            admission.notify_all()
        print(json.dumps(record), flush=True)
        return record

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        records = list(executor.map(execute, enumerate(commands)))
    write_json(root / f"{args.partition}-execution.json", records)
    if any(row["returncode"] != 0 for row in records):
        raise RuntimeError("One or more replays failed; inspect preserved logs")


if __name__ == "__main__":
    main()
