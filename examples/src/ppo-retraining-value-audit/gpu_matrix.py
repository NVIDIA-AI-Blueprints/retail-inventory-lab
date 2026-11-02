# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serial accelerator confirmation using the already registered comparison matrix."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from audit_io import sha256, write_json
from run_matrix import _jobs


def main() -> None:
    """Run one GPU at a time with finite per-command timeouts and a durable ledger."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", choices=("confirm", "value"), required=True)
    args = parser.parse_args()
    root = Path("runs/ppo-retraining-value-audit")
    commands = [
        [
            "uv",
            "run",
            "--frozen",
            "python",
            "src/ppo-retraining-value-audit/probe.py",
            *job,
            "--device",
            "cuda",
        ]
        for job in _jobs(args.partition)
    ]
    command_path = root / f"{args.partition}-commands.json"
    if command_path.exists():
        raise FileExistsError(command_path)
    write_json(
        command_path,
        {
            "commands": commands,
            "workers": 1,
            "registration_sha256": sha256(root / "registration.json"),
            "source_hashes": {
                str(path): sha256(path)
                for path in Path("src/ppo-retraining-value-audit").glob("*.py")
            },
        },
    )
    logs = root / "logs" / args.partition
    logs.mkdir(parents=True, exist_ok=True)
    records = []
    for index, command in enumerate(commands):
        started = time.perf_counter()
        log = logs / f"{index:03d}.log"
        with log.open("w") as output:
            result = subprocess.run(
                command,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=900,
                check=False,
            )
        record = {
            "index": index,
            "command": command,
            "returncode": result.returncode,
            "elapsed_seconds": time.perf_counter() - started,
            "log": str(log),
        }
        records.append(record)
        write_json(root / f"{args.partition}-execution.json", records)
        print(json.dumps(record), flush=True)
        if result.returncode:
            raise RuntimeError(f"Replay failed: {log}")


if __name__ == "__main__":
    main()
