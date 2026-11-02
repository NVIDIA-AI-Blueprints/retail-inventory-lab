# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize actual PPO work and time-aligned eight-GPU utilization evidence."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from reference.artifacts import write_json


def main() -> None:
    """Keep optimizer work, sample exposures, and independent trajectory counts distinct."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--utilization", type=Path, required=True)
    parser.add_argument("--minimum-iteration", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    curves = json.loads((args.training / "curves.json").read_text())
    rows = [row for row in curves if row["iteration"] >= args.minimum_iteration]
    windows = [
        (row["wall_start_unix_seconds"], row["wall_end_unix_seconds"]) for row in rows
    ]
    utilization = {rank: [] for rank in range(8)}
    with args.utilization.open() as handle:
        for raw in csv.DictReader(handle, skipinitialspace=True):
            row = {key.strip(): value.strip() for key, value in raw.items()}
            timestamp = (
                datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f")
                .replace(tzinfo=timezone.utc)
                .timestamp()
            )
            if any(start <= timestamp <= end for start, end in windows):
                rank = int(row["index"])
                utilization[rank].append(
                    [
                        float(row["utilization.gpu [%]"].split()[0]),
                        float(row["memory.used [MiB]"].split()[0]),
                        float(row["power.draw [W]"].split()[0]),
                    ]
                )
    rank_summary = []
    for rank, samples in utilization.items():
        if not samples:
            raise ValueError(f"No time-aligned samples for GPU {rank}")
        rank_summary.append(
            {
                "gpu_index": rank,
                "samples": len(samples),
                "mean_gpu_utilization_percent": sum(row[0] for row in samples)
                / len(samples),
                "maximum_sampled_memory_MiB": max(row[1] for row in samples),
                "mean_power_W": sum(row[2] for row in samples) / len(samples),
            }
        )
    wall = sum(row["rollout_update_seconds"] for row in rows)
    steps = sum(row["optimizer_steps"] for row in rows)
    exposures = sum(row["sample_exposures"] for row in rows)
    checkpoints = []
    for path in sorted(args.training.glob("iteration-*/qualification.json")):
        record = json.loads(path.read_text())
        checkpoints.append(
            {
                "iteration": record["iteration"],
                "qualified": record["qualified"],
                "native_development_metrics": record["teacher"]["candidate_metrics"],
                "teacher_service_failures": record["teacher"]["service_failures"],
                "incumbent_service_failures": record["incumbent"]["service_failures"],
                "baseline_service_failures": record["baseline"]["service_failures"],
            }
        )
    write_json(
        args.output,
        {
            "iterations": [row["iteration"] for row in rows],
            "actor_rollouts": len(rows),
            "global_minibatch": rows[0]["global_minibatch"],
            "local_minibatch": rows[0]["local_minibatch"],
            "optimizer_steps": steps,
            "sku_sample_exposures": exposures,
            "collected_sku_transitions": len(rows) * 32 * 128 * 2000,
            "rollout_update_seconds": wall,
            "mean_rollout_update_seconds": wall / len(rows),
            "optimizer_steps_per_second": steps / wall,
            "sku_exposures_per_second": exposures / wall,
            "kl_stopped_iterations": [
                row["iteration"] for row in rows if row["kl_stopped"]
            ],
            "maximum_consecutive_kl_stops": max(row["kl_stop_streak"] for row in rows),
            "maximum_mean_accepted_minibatch_joint_kl": max(
                row["mean_policy_mse_entropy_kl_clip_gradient"][3]
                for row in rows
                if row["mean_policy_mse_entropy_kl_clip_gradient"] is not None
            ),
            "per_gpu_collection_update_utilization": rank_summary,
            "utilization_scope": "Two-second nvidia-smi samples inside actual complete collection/update windows; excludes checkpoint/evaluation/setup; not an acceptance criterion",
            "last_rollout_stability": rows[-1],
            "native_development_checkpoints": checkpoints,
        },
    )


if __name__ == "__main__":
    main()
