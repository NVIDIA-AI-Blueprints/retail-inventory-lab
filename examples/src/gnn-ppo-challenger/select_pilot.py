# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preregistered stable-cost-throughput selection among complete bounded pilots."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from reference.artifacts import write_json


def select(paths: list[Path]) -> dict[str, object]:
    """Reject incomplete/unstable branches and apply the fixed 0.25%/5% rule."""
    attempts = []
    eligible = []
    for order, path in enumerate(paths):
        completion_file = path / "completion.json"
        record = {"pilot": path.name, "path": str(path), "order": order, "reasons": []}
        if not completion_file.exists():
            record["reasons"].append("failed attempt: no completion record")
            attempts.append(record)
            continue
        completion = json.loads(completion_file.read_text())
        record.update(completion)
        if completion["status"] != "complete" or completion["iteration"] != 22:
            record["reasons"].append("incomplete or stability-rejected endpoint")
        gate_path = path / "iteration-022/qualification.json"
        if not gate_path.exists():
            record["reasons"].append("missing native endpoint qualification")
        else:
            gate = json.loads(gate_path.read_text())
            if not gate["qualified"]:
                record["reasons"].append("native cost/service endpoint failed")
            record["cost"] = gate["teacher"]["candidate_metrics"]["mean_total_cost"]
            record["qualification"] = gate
        curves_file = path / "curves.json"
        if curves_file.exists():
            curves = [
                row
                for row in json.loads(curves_file.read_text())
                if 3 <= row["iteration"] <= 22
            ]
            if len(curves) != 20:
                record["reasons"].append("not exactly twenty actor rollouts")
            if any(row["kl_stop_streak"] >= 3 for row in curves):
                record["reasons"].append("three consecutive KL-stopped rollouts")
            record["mean_rollout_update_seconds"] = sum(
                row["rollout_update_seconds"] for row in curves
            ) / max(1, len(curves))
        else:
            record["reasons"].append("missing learning curve")
        for key in ("cost", "mean_rollout_update_seconds"):
            if key in record and not math.isfinite(record[key]):
                record["reasons"].append(f"nonfinite {key}")
        attempts.append(record)
        if not record["reasons"]:
            eligible.append(record)
    winner = None
    if eligible:
        best = min(row["cost"] for row in eligible)
        near_best = [row for row in eligible if row["cost"] <= 1.0025 * best]
        fastest = min(row["mean_rollout_update_seconds"] for row in near_best)
        timing_ties = [
            row
            for row in near_best
            if row["mean_rollout_update_seconds"] <= 1.05 * fastest
        ]
        winner = min(
            timing_ties, key=lambda row: (row["global_minibatch"], row["order"])
        )
        for row in eligible:
            if row is not winner:
                row["reasons"].append(
                    "qualified but not selected by preregistered cost/throughput/tie rule"
                )
    return {
        "selected": winner,
        "attempts": attempts,
        "qualified_pilot_found": winner is not None,
        "rule": "Stable complete native-qualified endpoints; within 0.25% of lowest cost, fastest mean complete rollout/update; timing ties within 5% favor smaller global batch then pilot order",
        "final_metrics_available": False,
    }


def main() -> None:
    """Freeze one pilot identity for uninterrupted optimizer/simulator/RNG continuation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilots", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = select(args.pilots)
    write_json(args.output, result)
    print(
        json.dumps(
            {"selected": result["selected"]["pilot"] if result["selected"] else None}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
