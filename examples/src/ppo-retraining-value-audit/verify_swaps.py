# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify full-trajectory identity between self-swaps and unmixed deployment."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from audit_io import write_json


def main() -> None:
    """Replay registered selected-policy confirmation group zero without new streams."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    root = Path("runs/ppo-retraining-value-audit")
    target = root / "self-swap"
    if not args.verify_only:
        target.mkdir(exist_ok=False)
        (target / "frozen").symlink_to("../frozen", target_is_directory=True)
        (target / "registration.json").symlink_to("../registration.json")
    results = {}
    for subject in ("mlp", "gnn"):
        name = f"{subject}-selected-gates-selected-deterministic-r0-g0.json"
        original = json.loads((root / "confirm" / name).read_text())
        command = [
            "uv",
            "run",
            "--frozen",
            "python",
            "src/ppo-retraining-value-audit/probe.py",
            "--root",
            str(target),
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
            "--device",
            original["device"],
        ]
        if original.get("diagnostic_sku_only", False):
            command.append("--diagnostic-sku-only")
        if not args.verify_only:
            with (target / f"{subject}.log").open("w") as log:
                subprocess.run(
                    command,
                    check=True,
                    timeout=7200,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        mixed = json.loads((target / "confirm" / name).read_text())
        keys = (
            "episodes",
            "streams",
            "component_costs",
            "routes_per_episode",
            "route_costs_per_episode",
            "mean_onhand_pipeline",
            "daily_reward_value_bellman_means",
        )
        for key in keys:
            if original[key] != mixed[key]:
                raise ValueError(f"Self-swap differs from original: {subject}/{key}")
        results[subject] = {
            "reproduction_command": command,
            "actual_probe_command": mixed["command"],
            "exact_fields": list(keys),
            "days": 545,
            "episodes": 32,
            "passed": True,
        }
    write_json(root / "self-swap-verification.json", results)


if __name__ == "__main__":
    main()
