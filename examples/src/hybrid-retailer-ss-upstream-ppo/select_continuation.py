# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Freeze one deployment using complete development validation costs only."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from continuation import file_hash
from simulation import write_json


def main() -> None:
    """Audit cumulative budget and frozen identity before opening confirmation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    learner = args.root / "learner"
    history = json.loads((learner / "history.json").read_text())
    budget = manifest["remaining_updates"]
    if [row["update"] for row in history] != list(range(1, budget + 1)) or manifest[
        "U_spent"
    ] + budget != 600:
        raise ValueError("Incomplete or incorrectly counted continuation")
    if any(
        row["cumulative_updates"] != manifest["U_spent"] + row["update"]
        for row in history
    ):
        raise ValueError("Cumulative work counter mismatch")
    if not all(
        row["critic_only"]
        and row["actor_steps"] == 0
        and row["actor_hash_before"] == row["actor_hash_after"]
        for row in history[:2]
    ):
        raise ValueError("Critic warmup changed starting actor")
    if any(row["critic_steps"] != 4000 for row in history):
        raise ValueError("Critic fitting budget was unexpectedly truncated")
    selection = json.loads((learner / "selection.json").read_text())
    expected_updates = sorted({0, 4, budget, *range(16, budget + 1, 16)})
    if [row["update"] for row in selection["all"]] != expected_updates:
        raise ValueError("Validation cadence or production segment mismatch")
    source = torch.load(
        Path(manifest["source"]["bundle"]) / "policy.pt",
        map_location="cpu",
        weights_only=True,
    )
    keys = [
        k
        for k in source["actor"]
        if k.startswith("reference_") or k in ("prior", "scale", "alternate")
    ]
    groups = json.loads((args.root / "source-replay/groups.json").read_text())
    for row in selection["all"]:
        bundle = Path(row["bundle"])
        state = torch.load(bundle / "policy.pt", map_location="cpu", weights_only=True)
        if file_hash(bundle / "retailers.yaml") != manifest["retailer_sha256"]:
            raise ValueError("Retailer identity changed")
        for key in keys:
            torch.testing.assert_close(
                state["actor"][key], source["actor"][key], rtol=0, atol=0
            )
        for key in source["projection"]:
            torch.testing.assert_close(
                state["projection"][key], source["projection"][key], rtol=0, atol=0
            )
        if state["quantity_normalization"] != source["quantity_normalization"]:
            raise ValueError("Observation normalization contract changed")
        validation = (
            args.root / "source-replay"
            if row["update"] == 0
            else learner / f"validation-{row['update']:04d}"
        )
        completion = json.loads((validation / "completion.json").read_text())
        if (
            completion["episodes"] != 128
            or completion["days"] != 425
            or completion["warmup"] != 60
        ):
            raise ValueError("Incomplete validation")
        if json.loads((validation / "groups.json").read_text()) != groups:
            raise ValueError("Validation streams changed")
        if json.loads((validation / "metrics.json").read_text()) != row[
            "metrics"
        ] or not all(math.isfinite(v) for v in row["metrics"].values()):
            raise ValueError("Invalid selection metrics")
        if row["update"]:
            saved = torch.load(
                bundle / "training-state.pt", map_location="cpu", weights_only=False
            )
            if saved["updates"] != row["update"] or saved["manifest"] != manifest:
                raise ValueError("Checkpoint lacks matching training state")
            for key in state["actor"]:
                torch.testing.assert_close(
                    saved["actor"][key], state["actor"][key], rtol=0, atol=0
                )
            for network in ("actor", "critic"):
                expected_steps = sum(
                    record[f"{network}_steps"] for record in history[: row["update"]]
                )
                for value in saved[f"{network}_optimizer"]["state"].values():
                    if int(value["step"]) != expected_steps:
                        raise ValueError("Optimizer work counter lost across resume")
                    if not all(torch.isfinite(v).all() for v in value.values()):
                        raise ValueError("Nonfinite optimizer state")
    winner = min(
        selection["all"], key=lambda x: (x["metrics"]["mean_total_cost"], x["update"])
    )
    if winner != selection["selected"]:
        raise ValueError("Selection differs from minimum validation cost")
    write_json(
        args.root / "deployment-selection.json",
        {
            "selected": winner,
            "selected_weights_sha256": file_hash(Path(winner["bundle"]) / "policy.pt"),
            "starting_weights_sha256": manifest["source"]["policy_sha256"],
            "continuation_improved_validation": winner["update"] != 0,
            "all_validation": selection["all"],
            "U_best": manifest["U_best"],
            "U_spent": manifest["U_spent"],
            "new_updates": budget,
            "cumulative_updates": 600,
            "selection_data": "validation only; confirmation unopened",
            "independent_continuation_learners": 1,
        },
    )


if __name__ == "__main__":
    main()
