# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize paired costs, historical divergence and critic phase calibration."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from simulation import write_json


def interval(x: torch.Tensor) -> dict[str, object]:
    """Use paired whole-exogenous-group bootstrap, not independent SKU pseudo-replicates."""
    x = x.double()
    rng = torch.Generator().manual_seed(946500001)
    means = x[torch.randint(len(x), (20000, len(x)), generator=rng)].mean(1)
    return {
        "mean": float(x.mean()),
        "group_values": x.tolist(),
        "bootstrap_95": torch.quantile(
            means, torch.tensor([0.025, 0.975], dtype=torch.float64)
        ).tolist(),
        "groups": len(x),
        "warning": "Few exogenous groups: descriptive conditional interval, not broad policy confirmation",
    }


def main() -> None:
    """Read completed diagnostic records and frozen development files only."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    records = [
        json.loads(p.read_text()) for p in sorted((args.root / "paired").glob("*.json"))
    ]
    by_key = {
        (r["policy"], r["mode"], r["action_seed"], tuple(r["labels"])): r
        for r in records
    }
    comparisons = {}
    policies = sorted({r["policy"] for r in records} - {"source"})
    comparison_pairs = [(policy, "source") for policy in policies]
    if "untouched" in policies and "phase_corrected" in policies:
        comparison_pairs.append(("phase_corrected", "untouched"))
    for policy, reference in comparison_pairs:
        for mode in ["deterministic", "sampled"]:
            groups = defaultdict(list)
            components = []
            repeats = defaultdict(list)
            for r in records:
                if r["policy"] != policy or r["mode"] != mode:
                    continue
                key = (reference, mode, r["action_seed"], tuple(r["labels"]))
                if key not in by_key:
                    continue
                base = by_key[key]
                if r["hashes"] != base["hashes"]:
                    raise ValueError("Exogenous stream mismatch")
                delta = (
                    torch.tensor(r["cost"], dtype=torch.float64)
                    - torch.tensor(base["cost"], dtype=torch.float64)
                ).mean()
                groups[tuple(r["labels"])].append(float(delta))
                repeats[r["action_seed"]].append(float(delta))
                components.append(
                    (
                        torch.tensor(r["components"]) - torch.tensor(base["components"])
                    ).mean(0)
                )
            if groups:
                result = interval(
                    torch.tensor(
                        [sum(x) / len(x) for x in groups.values()], dtype=torch.float64
                    )
                )
                result["per_action_repeat_mean_delta"] = {
                    str(seed): sum(x) / len(x) for seed, x in repeats.items()
                }
                result["component_delta"] = torch.stack(components).mean(0).tolist()
                result["group_repeats"] = list(map(len, groups.values()))
                comparison_name = (
                    policy if reference == "source" else f"{policy}-minus-{reference}"
                )
                comparisons[f"{comparison_name}:{mode}"] = result
    history = {}
    for path in sorted((args.root / "frozen/development").glob("*/history.json")):
        rows = json.loads(path.read_text())
        validations = []
        for file in sorted(path.parent.glob("validation-*/metrics.json")):
            completion = json.loads((file.parent / "completion.json").read_text())
            validations.append(
                {
                    "update": int(file.parent.name.split("-")[-1]),
                    "cost": json.loads(file.read_text())["mean_total_cost"],
                    "episodes": completion["episodes"],
                }
            )
        phases = defaultdict(list)
        for row in rows:
            # All branches start day zero; 128-day synchronized rollouts.
            begin = ((row["update"] - 1) * 128) % 425
            terminal = begin + 128 >= 425
            phases[str(terminal)].append(row)
        history[path.parent.name] = {
            "updates": len(rows),
            "validations": validations,
            "kl_stops": sum(r["kl_stopped"] for r in rows),
            "phase": {
                key: {
                    "n": len(rs),
                    "mean_surrogate": sum(
                        r["actor_loss_entropy_kl_grad_mean"][0] for r in rs
                    )
                    / len(rs),
                    "mean_value_mse": sum(r["value_mse_after"] for r in rs) / len(rs),
                    "mean_explained_variance": sum(
                        r["explained_variance_after"] for r in rs
                    )
                    / len(rs),
                }
                for key, rs in phases.items()
            },
        }
    write_json(
        args.root / "summary.json",
        {
            "paired_deltas_from_source": comparisons,
            "history": history,
            "records": len(records),
            "component_order": [
                "holding",
                "lost_sales",
                "fixed_ordering",
                "variable_ordering",
                "shipping",
            ],
        },
    )
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
