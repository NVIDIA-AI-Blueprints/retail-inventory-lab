# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preselected-policy audit and paired whole-rollout-group cost inference."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from simulation import write_json


def paired(candidate: Path, reference: Path) -> dict[str, object]:
    """Bootstrap ordered pairs, preserving within-group dependence in cost contrasts."""
    groups = json.loads((candidate / "groups.json").read_text())
    if groups != json.loads((reference / "groups.json").read_text()):
        raise ValueError("Confirmation actual stream hashes or group identities differ")
    c = json.loads((candidate / "episodes.json").read_text())
    r = json.loads((reference / "episodes.json").read_text())
    if len(c) != 1000 or len(r) != 1000:
        raise ValueError("Require all 1000 paired confirmation episodes")
    differences = (
        torch.tensor(
            [x["total_cost"] - y["total_cost"] for x, y in zip(c, r, strict=True)],
            dtype=torch.float64,
        )
        .reshape(-1, 2)
        .mean(1)
    )
    rng = torch.Generator().manual_seed(250129)
    means = []
    for _ in range(20):
        index = torch.randint(len(differences), (1000, len(differences)), generator=rng)
        means.append(differences[index].mean(1))
    interval = torch.quantile(
        torch.cat(means), torch.tensor([0.025, 0.975], dtype=torch.float64)
    )
    return {
        "difference_candidate_minus_reference": float(differences.mean()),
        "ci95": interval.tolist(),
        "bootstrap_resamples": 20000,
        "analysis_seed": 250129,
        "resampling_unit": "whole two-row native rollout group",
        "groups": len(differences),
        "interpretation": "lower cost supported"
        if interval[1] < 0
        else "higher cost supported"
        if interval[0] > 0
        else "inconclusive",
    }


def select(root: Path, output: Path, initialization: Path) -> None:
    """Freeze deployment only after all 16 independent training outcomes are known."""
    initial = torch.load(initialization, map_location="cpu", weights_only=True)["actor"]
    reference_keys = [
        key
        for key in initial
        if key.startswith("reference_") or key in {"prior", "scale", "alternate"}
    ]
    initialization_hash = hashlib.sha256(initialization.read_bytes()).hexdigest()
    rows = []
    failures = []
    for setting in range(4):
        for seed in range(42, 46):
            path = root / f"config-{setting}-seed-{seed}"
            try:
                completion = json.loads((path / "completion.json").read_text())
                selection = json.loads((path / "selection.json").read_text())
                record = selection["selected"]
                config = json.loads((path / "run-config.json").read_text())
                if (
                    not completion["complete_budget"]
                    or completion["updates"] != 404
                    or not completion["finite_and_valid"]
                ):
                    raise ValueError(f"Incomplete main budget: {path}")
                if config["initialization_sha256"] != initialization_hash:
                    raise ValueError("Main initialization identity mismatch")
                expected = min(
                    selection["all"],
                    key=lambda item: (
                        item["metrics"]["mean_total_cost"],
                        item["update"],
                    ),
                )
                if record != expected or len(selection["all"]) != 26:
                    raise ValueError(
                        "Checkpoint selection or evaluation schedule mismatch"
                    )
                for item in selection["all"]:
                    bundle = Path(item["bundle"])
                    state = torch.load(
                        bundle / "policy.pt", map_location="cpu", weights_only=True
                    )
                    if (
                        state["retailer_sha256"] != completion["retailer_sha256"]
                        or state["retailer_sha256"]
                        != "3aad2937097af2c2a7e11c73a06111555f9f1d6ec975c2e0a58973290c8d6487"
                    ):
                        raise ValueError("Frozen retailer identity changed")
                    for key in reference_keys:
                        torch.testing.assert_close(
                            state["actor"][key], initial[key], rtol=0, atol=0
                        )
            except FileNotFoundError:
                failures.append(
                    {
                        "setting": setting,
                        "seed": seed,
                        "path": str(path),
                        "status": "incomplete or failed; inspect worker log",
                    }
                )
                continue
            rows.append(
                {
                    "setting": setting,
                    "seed": seed,
                    "path": str(path),
                    "completion": completion,
                    **record,
                }
            )
    if not rows:
        write_json(output, {"deployable": False, "failures": failures})
        raise ValueError("No completed trained policy; baseline substitution forbidden")
    winner = min(
        rows,
        key=lambda row: (
            row["metrics"]["mean_total_cost"],
            row["setting"],
            row["seed"],
            row["update"],
        ),
    )
    if failures:
        write_json(
            output.with_name("matrix-incomplete.json"),
            {"runs": rows, "failures": failures},
        )
        raise ValueError(
            "Incomplete matrix; resolve failures before deployment selection"
        )
    bundle = Path(winner["bundle"])
    write_json(
        output,
        {
            "selected": winner,
            "runs": rows,
            "failures": failures,
            "selected_weights_sha256": hashlib.sha256(
                (bundle / "policy.pt").read_bytes()
            ).hexdigest(),
            "selection_data": "PPO validation only; confirmation unopened",
            "training_seed_rows_for_selected_configuration": [
                row for row in rows if row["setting"] == winner["setting"]
            ],
        },
    )


def main() -> None:
    """Select development winner or compute fixed confirmation contrasts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["select", "paired"])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--initialization", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "select":
        if args.initialization is None:
            raise ValueError("Selection requires the frozen native initialization")
        select(args.root, args.output, args.initialization)
    else:
        write_json(args.output, paired(args.candidate, args.reference))


if __name__ == "__main__":
    main()
