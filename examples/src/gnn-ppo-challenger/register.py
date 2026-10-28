# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Audit retained label metadata and freeze exact native execution groups."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

from inventory_lab.sim.randomness import (
    derive_named_stream_seed,
    derive_rollout_group_seed,
)
from reference.artifacts import write_json

PARTITIONS = {
    "distillation_train": (31_000_000, 128, 32),
    "distillation_validation": (31_100_000, 128, 32),
    "pilot": (40_400_000, 192, 4),
    "continuation": (40_420_000, 10_000, 4),
    "development": (32_000_000, 512, 32),
    "selection": (32_100_000, 512, 32),
    "final": (33_000_000, 1024, 32),
}


def main() -> None:
    """Reject previously recorded proposed labels, then register ordered groups."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    label_set = {
        n
        for start, count, _ in PARTITIONS.values()
        for n in range(start, start + count)
    }
    inspected = {}
    matches = []
    for root in (Path("runs"), Path("configs")):
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in {".json", ".yaml", ".jsonl"}:
                continue
            if Path("runs/gnn-ppo-challenger") in path.parents:
                continue
            content = path.read_bytes()
            inspected[str(path)] = hashlib.sha256(content).hexdigest()
            found = sorted(
                {
                    int(token)
                    for token in re.findall(rb"(?<![\w.])\d{8}(?![\w.])", content)
                }
                & label_set
            )
            if found:
                matches.append({"path": str(path), "labels": found})
    audit = {
        "scope": "all retained runs/configs JSON, JSONL and YAML; no binary trajectory scan",
        "inspected": inspected,
        "collisions": matches,
    }
    args.output.mkdir(parents=True)
    write_json(args.output / "collision-audit.json", audit)
    if matches:
        raise ValueError(
            "Provisional labels occur in retained evidence; inspect before registration"
        )
    registry = {}
    streams: set[tuple[str, int]] = set()
    for name, (start, count, size) in PARTITIONS.items():
        groups = []
        for index, base in enumerate(range(start, start + count, size)):
            labels = list(range(base, base + size))
            seed = derive_rollout_group_seed(labels, size)
            named = {
                stream: derive_named_stream_seed(seed, stream)
                for stream in ("demand", "actual_lead_time")
            }
            for stream, value in named.items():
                if (stream, value) in streams:
                    raise ValueError("Derived native stream collision")
                streams.add((stream, value))
            group = {
                "index": index,
                "labels": labels,
                "group_seed": seed,
                "named_stream_seeds": named,
                "rank": index % 8,
            }
            if name.startswith("distillation"):
                group["teacher_mode"] = "stochastic" if index == 3 else "deterministic"
            groups.append(group)
        registry[name] = groups
    write_json(args.output / "groups.json", registry)
    write_json(
        args.output / "rng.json",
        {
            "model_seed": 42,
            "critic_seed": 42_001,
            "sampling_seeds": list(range(42_100, 42_108)),
            "shuffle_seed": 42_200,
            "dataset_shuffle_seed": 42_300,
            "bootstrap_seed": 42_400,
            "bootstrap_replicates": 10_000,
            "groups_sha256": hashlib.sha256(
                (args.output / "groups.json").read_bytes()
            ).hexdigest(),
        },
    )
    print(
        f"Registered {sum(len(v) for v in registry.values())} native groups after auditing {len(inspected)} files"
    )


if __name__ == "__main__":
    main()
