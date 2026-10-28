# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Freeze deployment and conditional seed comparisons using validation cost only."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from continuation import file_hash
from simulation import write_json


def read(path: Path):
    """Read one immutable JSON evidence record."""
    return json.loads(path.read_text())


def rank(row):
    """Keep starting weights on a tie, then use setting, seed and update."""
    return (
        row["metrics"]["mean_total_cost"],
        row["update"] != 0,
        row["setting"],
        row["seed"],
        row["update"],
    )


def main() -> None:
    """Require complete branch work, paired validation and exact frozen tensors."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = read(args.manifest)
    budget = args.budget
    if not 1 <= budget <= 400:
        raise ValueError("Cumulative branch budget exceeded")
    source = torch.load(
        Path(manifest["source"]["bundle"]) / "policy.pt",
        map_location="cpu",
        weights_only=True,
    )
    frozen = [
        k
        for k in source["actor"]
        if k.startswith("reference_") or k in ("prior", "scale", "alternate", "rho")
    ]
    groups = read(args.root / "source-replay/groups.json")
    all_rows, branch_bests, summaries = [], [], []
    for trial in manifest["trials"]:
        learner = args.root / "main" / f"config-{trial['setting']}-seed-{trial['seed']}"
        branch_manifest = read(learner / "manifest.json")
        history = read(learner / "history.json")
        if [r["update"] for r in history] != list(range(1, budget + 1)):
            raise ValueError(f"Incomplete branch: {learner}")
        if any(
            r["phase_new_updates"] != r["update"]
            or r["critic_steps"] != 4 * math.ceil(32 * 425 * 2000 / 8192)
            or r["critic_only"]
            for r in history
        ):
            raise ValueError("Incorrect cumulative work or independent critic fitting")
        selection = read(learner / "selection.json")
        expected = {0, budget, *range(16, budget + 1, 16)}
        if trial["seed"] == 42:
            expected.add(2)
        if [r["update"] for r in selection["all"]] != sorted(expected):
            raise ValueError("Incomplete validation cadence")
        rows = []
        for original in selection["all"]:
            row = {**original, "setting": trial["setting"], "seed": trial["seed"]}
            bundle = Path(row["bundle"])
            state = torch.load(
                bundle / "policy.pt", map_location="cpu", weights_only=True
            )
            if file_hash(bundle / "retailers.yaml") != manifest["retailer_sha256"]:
                raise ValueError("Frozen retailer identity changed")
            for key in frozen:
                torch.testing.assert_close(
                    state["actor"][key], source["actor"][key], rtol=0, atol=0
                )
            if row["update"]:
                for k, v in source["actor"].items():
                    if k.startswith("trunk."):
                        torch.testing.assert_close(
                            state["actor"]["gate_trunk." + k[6:]], v, rtol=0, atol=0
                        )
                    if k.startswith("gates."):
                        torch.testing.assert_close(
                            state["actor"]["gate_head." + k[6:]], v, rtol=0, atol=0
                        )
            for key in source["projection"]:
                torch.testing.assert_close(
                    state["projection"][key], source["projection"][key], rtol=0, atol=0
                )
            if state["quantity_normalization"] != source["quantity_normalization"]:
                raise ValueError("Observation contract changed")
            val = (
                args.root / "source-replay"
                if row["update"] == 0
                else learner / f"validation-{row['update']:04d}"
            )
            completed = read(val / "completion.json")
            if (completed["episodes"], completed["days"], completed["warmup"]) != (
                128,
                425,
                60,
            ):
                raise ValueError("Incomplete finite-horizon validation")
            if read(val / "groups.json") != groups:
                raise ValueError("Validation streams differ")
            if read(val / "metrics.json") != row["metrics"] or not all(
                math.isfinite(v) for v in row["metrics"].values()
            ):
                raise ValueError("Invalid validation metrics")
            if row["update"]:
                saved = torch.load(
                    bundle / "training-state.pt", map_location="cpu", weights_only=False
                )
                if (
                    saved["updates"] != row["update"]
                    or saved["manifest"] != branch_manifest
                ):
                    raise ValueError("Checkpoint training state mismatched")
                for key in state["actor"]:
                    torch.testing.assert_close(
                        saved["actor"][key], state["actor"][key], rtol=0, atol=0
                    )
                for network in ("actor", "critic"):
                    steps = sum(r[f"{network}_steps"] for r in history[: row["update"]])
                    for value in saved[f"{network}_optimizer"]["state"].values():
                        if int(value["step"]) != steps or not all(
                            torch.isfinite(v).all() for v in value.values()
                        ):
                            raise ValueError(
                                "Optimizer continuity or finite-value failure"
                            )
                del saved
            rows.append(row)
        best = min(rows, key=rank)
        if best["update"] != selection["selected"]["update"]:
            raise ValueError("Branch selection disagrees with cost minimum")
        all_rows.extend(rows)
        branch_bests.append(best)
        summaries.append(
            {
                "setting": trial["setting"],
                "seed": trial["seed"],
                "updates": len(history),
                "actor_steps": sum(r["actor_steps"] for r in history),
                "critic_steps": sum(r["critic_steps"] for r in history),
                "best_update": best["update"],
                "best_cost": best["metrics"]["mean_total_cost"],
            }
        )
    winner = min(all_rows, key=rank)
    seeds = [r for r in branch_bests if r["setting"] == winner["setting"]]
    if len(seeds) != 4:
        raise ValueError("Missing winning-setting seed selections")
    write_json(
        args.root / "deployment-selection.json",
        {
            "selected": winner,
            "selected_weights_sha256": file_hash(Path(winner["bundle"]) / "policy.pt"),
            "starting_weights_sha256": manifest["source"]["policy_sha256"],
            "continuation_improved_validation": winner["update"] != 0,
            "winning_setting_seed_selections": seeds,
            "branch_summaries": summaries,
            "all_validation": all_rows,
            "source_update": manifest["source"]["update"],
            "historical_accounting": manifest["historical_accounting"],
            "new_updates_per_branch": budget,
            "new_environment_transitions_per_branch": budget * 32 * 425,
            "selection_data": "validation only; confirmation unopened",
            "independent_continuation_learners": 16,
            "seed_variation_scope": "Four independent continuations conditional on a common pretrained source",
        },
    )


if __name__ == "__main__":
    main()
