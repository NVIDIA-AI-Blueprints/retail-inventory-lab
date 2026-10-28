# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Audit complete paired confirmation and publish only preselected canonical metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import torch
from analyze import paired
from simulation import write_json

from common.evaluation import read_protocol


def main() -> None:
    """Fail closed on partial, changed, unmatched or noncanonical final evidence."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--metric-schema", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    declaration = json.loads(args.manifest.read_text())
    selection = json.loads((args.root / "deployment-selection.json").read_text())
    tasks = json.loads((args.root / "confirmation-tasks.json").read_text())
    schema = json.loads(args.metric_schema.read_text())
    keys = {row["key"] for row in schema}
    expected_keys = {
        "mean_total_cost",
        "mean_fill_rate_percentage",
        "mean_service_level_percentage",
        "total_cost_std",
        "cvar_95_total_cost",
    }
    if keys != expected_keys:
        raise ValueError("Arena metric schema changed; explicit review required")
    winner = selection["selected"]
    selected_name = "H"
    final = args.root / "confirmation"
    reload_evidence = json.loads(
        (args.root / "final-relocated-reload.json").read_text()
    )
    if not reload_evidence["full_1000_episode_canonical_replay_exact"]:
        raise ValueError("Full portable confirmation replay did not pass")
    portable = json.loads((args.root / "final-portable-check/checks.json").read_text())
    if not portable["cuda_actions_exact"] or not portable["weights_exact_on_cpu"]:
        raise ValueError("Portable policy checks did not pass")
    reference_groups = json.loads((final / "parent/groups.json").read_text())
    freeze = json.loads((args.root / "confirmation-freeze.json").read_text())
    metrics = {}
    provenance = {}
    for task in tasks:
        name = task["name"]
        path = final / name
        if name == selected_name:
            bundle = Path(task["policy_args"][1])
            if (
                hashlib.sha256((bundle / "policy.pt").read_bytes()).hexdigest()
                != selection["selected_weights_sha256"]
            ):
                raise ValueError("Confirmation evaluated a different deployment policy")
        process = json.loads((final / f"{name}-process.json").read_text())
        completion = json.loads((path / "completion.json").read_text())
        diagnostics = json.loads((path / "diagnostics.json").read_text())
        if (
            process["returncode"]
            or completion["episodes"] != 1000
            or completion["days"] != 425
            or completion["warmup"] != 60
            or not completion["device"].startswith("cuda")
            or diagnostics["episodes"] != 1000
        ):
            raise ValueError(f"Incomplete canonical CUDA confirmation: {name}")
        episodes = json.loads((path / "episodes.json").read_text())
        expected_labels = list(
            read_protocol(Path(declaration["confirmation_protocol"])).episode_seeds
        )
        if [row["label"] for row in episodes] != expected_labels:
            raise ValueError("Confirmation episode identity changed")
        if json.loads((path / "groups.json").read_text()) != reference_groups:
            raise ValueError(f"Unmatched actual confirmation streams: {name}")
        for filename, digest in task["input_hashes"].items():
            if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Frozen input changed after selection: {filename}")
        canonical = json.loads((path / "canonical-metrics.json").read_text())
        if set(canonical) != keys or not all(
            math.isfinite(value) for value in canonical.values()
        ):
            raise ValueError("Invalid canonical final metric schema or values")
        metrics[name] = canonical
        provenance[name] = {
            filename: hashlib.sha256((path / filename).read_bytes()).hexdigest()
            for filename in [
                "canonical-metrics.json",
                "canonical-episodes.json",
                "groups.json",
                "episodes.json",
            ]
        }
    required = {"B0", "B1", "B2", "parent", "H"}
    required.update(freeze["winning_setting_seed_aliases"].values())
    if selection["continuation_improved_validation"]:
        required.add("starting-policy")
    if set(metrics) != required:
        raise ValueError("Required confirmation policies missing")
    contrasts = {
        f"H-minus-{name}": paired(final / selected_name, final / name)
        for name in ["B0", "B1", "B2", "parent"]
    }
    contrasts["B1-minus-B0"] = paired(final / "B1", final / "B0")
    contrasts["B2-minus-B1"] = paired(final / "B2", final / "B1")
    if "starting-policy" in metrics:
        contrasts["H-minus-starting-policy"] = paired(
            final / "H", final / "starting-policy"
        )
    seed_metrics = {
        seed: metrics[name]
        for seed, name in freeze["winning_setting_seed_aliases"].items()
    }
    costs = [row["mean_total_cost"] for row in seed_metrics.values()]
    seed_parent_contrasts = {
        seed: paired(final / name, final / "parent")
        for seed, name in freeze["winning_setting_seed_aliases"].items()
    }
    restart_name = "starting-policy" if "starting-policy" in metrics else "H"
    seed_restart_contrasts = {
        seed: paired(final / name, final / restart_name)
        for seed, name in freeze["winning_setting_seed_aliases"].items()
    }
    result = {
        "complete": True,
        "deployment": {
            "source_run": declaration["source"]["run"],
            "source_best_update": declaration["source"].get(
                "update", declaration.get("U_best")
            ),
            "historical_accounting": declaration.get(
                "historical_accounting", {"U_spent": declaration.get("U_spent")}
            ),
            "selected_new_update": winner["update"],
            "setting": winner["setting"],
            "seed": winner["seed"],
            "selected_weights_sha256": selection["selected_weights_sha256"],
        },
        "metrics": metrics,
        "primary_comparison": "H-minus-parent",
        "historical_reference_cost_reduction_percentage": 100
        * (
            declaration.get("parent", {}).get(
                "historical_mean_total_cost", 16121494.0625
            )
            - metrics["H"]["mean_total_cost"]
        )
        / declaration.get("parent", {}).get(
            "historical_mean_total_cost", 16121494.0625
        ),
        "matched_parent_cost_reduction_percentage": 100
        * (metrics["parent"]["mean_total_cost"] - metrics["H"]["mean_total_cost"])
        / metrics["parent"]["mean_total_cost"],
        "paired_cost_contrasts": contrasts,
        "independent_continuation_learners": 16,
        "winning_setting_seed_metrics": seed_metrics,
        "winning_setting_seed_parent_contrasts": seed_parent_contrasts,
        "winning_setting_seed_restart_contrasts": seed_restart_contrasts,
        "conditional_continuation_seed_cost_dispersion": {
            "mean": statistics.mean(costs),
            "sample_std": statistics.stdev(costs),
            "min": min(costs),
            "max": max(costs),
        },
        "sampling_uncertainty_note": "Cost intervals resample 500 whole paired rollout groups conditional on each frozen policy. Four winning-setting continuation seeds share pretrained source weights; they are not independent end-to-end training replications. Earlier attempts are historical development evidence.",
        "confirmation_never_reselected_policy": True,
        "provenance": provenance,
    }
    write_json(args.root / "final-results.json", result)
    write_json(args.root / "final-metrics.json", metrics[selected_name])


if __name__ == "__main__":
    main()
