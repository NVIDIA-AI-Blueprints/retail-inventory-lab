# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Analyze paired whole-group costs with nested action seeds and explicit limits."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from audit_io import sha256, write_json


def _effect(values: list[float]) -> dict[str, object]:
    """Report independent-group effects; flag the very small group count."""
    x = np.array(values)
    result: dict[str, object] = {
        "mean": float(x.mean()),
        "group_effects": values,
        "independent_groups": len(x),
        "bootstrap95": None,
    }
    if len(x) > 1:
        generator = np.random.default_rng(958990002)
        means = x[generator.integers(0, len(x), size=(20000, len(x)))].mean(1)
        result["bootstrap95"] = np.quantile(means, [0.025, 0.975]).tolist()
        result["uncertainty_warning"] = (
            "Only two independent groups: percentile bootstrap is fragile and cannot establish a calibrated population interval. Inspect both group effects."
        )
    else:
        result["uncertainty_warning"] = (
            "One independent screening group: population uncertainty is not estimable. Action repeats are nested."
        )
    return result


def _write_value_summary(root: Path) -> None:
    """Keep correlated diagnostic means and replicate tails distinct from uncertainty."""
    registration = json.loads((root / "registration.json").read_text())
    result = {
        "units": "negative native SKU cost / 100",
        "screening_scope": "One complete group32; fixed128 diagnostic SKUs; three nested action seeds. Descriptive means/RMS, not independent-observation confidence intervals.",
        "tail_scope": "Each selected policy has one independent2048-day continuing rollout. Tail sensitivity is an assumption, not a confidence interval or rigorous bound.",
        "subjects": {},
    }
    for subject, checkpoints in registration["checkpoints"].items():
        screen = {}
        for policy in checkpoints:
            paths = [
                root
                / "screen"
                / f"{subject}-{policy}-gates-{policy}-sampled-r{repeat}-g0.json"
                for repeat in range(3)
            ]
            records = [json.loads(path.read_text()) for path in paths]
            phases = {}
            for phase in records[0]["value"]["phases"]:
                rows = [record["value"]["phases"][phase] for record in records]
                entry = {
                    key: float(np.mean([row[key] for row in rows]))
                    for key in ("value_mean", "reward_mean")
                }
                for statistic in ("bellman", "advantage"):
                    moments = [row[statistic] for row in rows]
                    entry[statistic] = {
                        "mean": float(np.mean([m["mean"] for m in moments])),
                        "rms": math.sqrt(
                            float(np.mean([m["rms"] ** 2 for m in moments]))
                        ),
                        "negative_fraction": float(
                            np.mean([m["negative_fraction"] for m in moments])
                        ),
                        "replicate_quantiles_not_pooled": [
                            {"repeat": repeat, "p01": m["p01"], "p99": m["p99"]}
                            for repeat, m in enumerate(moments)
                        ],
                    }
                phases[phase] = entry
            screen[policy] = {
                "source_sha256": {str(path): sha256(path) for path in paths},
                "phases": phases,
            }
        long_path = (
            root / "value" / f"{subject}-selected-gates-selected-sampled-r0-g0.json"
        )
        long_record = json.loads(long_path.read_text())
        result["subjects"][subject] = {
            "screen_sampled": screen,
            "independent_continuing": {
                "source": str(long_path),
                "source_sha256": sha256(long_path),
                "diagnostic": long_record["value"],
            },
        }
    write_json(root / "value-summary.json", result)


def main() -> None:
    """Check complete pairing and persist comparisons separately by partition."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("runs/ppo-retraining-value-audit")
    )
    parser.add_argument("--partition", choices=("screen", "confirm"))
    parser.add_argument("--values-only", action="store_true")
    args = parser.parse_args()
    root = args.root
    if args.values_only:
        _write_value_summary(root)
        return
    registration = json.loads((root / "registration.json").read_text())
    summary = {}
    for partition in (args.partition,) if args.partition else ("screen", "confirm"):
        files = sorted((root / partition).glob("*.json"))
        if not files:
            continue
        records = [json.loads(path.read_text()) for path in files]
        for subject in ("mlp", "gnn"):
            rows = [row for row in records if row["subject"] == subject]
            if not rows:
                continue
            by_key = {
                (
                    row["policy"],
                    row["gate_policy"],
                    row["mode"],
                    row["repeat"],
                    row["group"],
                ): row
                for row in rows
            }
            groups = sorted({row["group"] for row in rows})
            if groups != list(
                range(len(registration["partitions"][partition][subject]))
            ):
                raise ValueError(f"Incomplete registered groups: {subject}/{partition}")
            for group in groups:
                paired = [row for row in rows if row["group"] == group]
                reference = paired[0]
                for row in paired:
                    if any(
                        row[key] != reference[key]
                        for key in (
                            "streams",
                            "labels",
                            "device",
                            "warmup",
                            "measurement",
                            "group_seed",
                        )
                    ):
                        raise ValueError(
                            f"Mismatched exogenous stream or protocol: {subject}/{partition}/{group}"
                        )
            policies = sorted(
                {(row["policy"], row["gate_policy"], row["mode"]) for row in rows}
            )
            metrics = {}
            for policy, gates, mode in policies:
                selected = [
                    row
                    for row in rows
                    if (row["policy"], row["gate_policy"], row["mode"])
                    == (policy, gates, mode)
                ]
                expected = len(groups) * (3 if mode == "sampled" else 1)
                if len(selected) != expected:
                    raise ValueError(f"Incomplete action repeats: {policy}/{mode}")
                costs = np.array(
                    [
                        episode["total_cost"]
                        for row in selected
                        for episode in row["episodes"]
                    ]
                )
                metrics[f"{policy}/gates={gates}/{mode}"] = {
                    "cost": float(costs.mean()),
                    "cost_std": float(costs.std(ddof=1)),
                    "cvar95": float(
                        np.sort(costs)[-math.ceil(0.05 * len(costs)) :].mean()
                    ),
                    "fill_percent": float(
                        np.mean([row["fill_percent"] for row in selected])
                    ),
                    "service_percent": float(
                        np.mean([row["service_percent"] for row in selected])
                    ),
                    "components": np.mean(
                        [row["component_costs"] for row in selected], axis=0
                    ).tolist(),
                    "onhand_pipeline": np.mean(
                        [row["mean_onhand_pipeline"] for row in selected], axis=0
                    ).tolist(),
                    "routes": np.mean(
                        [row["routes_per_episode"] for row in selected], axis=0
                    ).tolist(),
                    "route_costs": np.mean(
                        [row["route_costs_per_episode"] for row in selected], axis=0
                    ).tolist(),
                    "threshold_fractions": np.mean(
                        [row["threshold_fractions"] for row in selected], axis=0
                    ).tolist(),
                    "sigma": selected[0]["sigma"],
                    "component_columns": [
                        "holding",
                        "lost_sales",
                        "fixed_order",
                        "variable_order",
                        "shipping",
                    ],
                    "route_columns": selected[0]["route_columns"],
                    "route_cost_columns": selected[0]["route_cost_columns"],
                    "threshold_columns": selected[0]["threshold_columns"],
                    "exogenous_episodes": len(groups) * 32,
                    "action_repeats": 3 if mode == "sampled" else 1,
                }
            pairs = (
                registration["primary_pairs"][subject]
                if partition == "screen"
                else (
                    [["early", "selected"]]
                    if subject == "mlp"
                    else [["selected", "late"]]
                )
            )
            effects = {}
            for first, second in pairs:
                comparison = {}
                mode_deltas = {}
                for mode in ("deterministic", "sampled"):
                    repeats = range(3) if mode == "sampled" else range(1)
                    deltas, relative, seed_means = [], [], []
                    for group in groups:
                        before = [
                            by_key[first, first, mode, repeat, group]["cost_mean"]
                            for repeat in repeats
                        ]
                        after = [
                            by_key[second, second, mode, repeat, group]["cost_mean"]
                            for repeat in repeats
                        ]
                        delta = float(np.mean(after) - np.mean(before))
                        deltas.append(delta)
                        relative.append(100 * delta / np.mean(before))
                    for repeat in repeats:
                        seed_means.append(
                            float(
                                np.mean(
                                    [
                                        by_key[second, second, mode, repeat, group][
                                            "cost_mean"
                                        ]
                                        - by_key[first, first, mode, repeat, group][
                                            "cost_mean"
                                        ]
                                        for group in groups
                                    ]
                                )
                            )
                        )
                    comparison[mode] = {
                        "cost_change": _effect(deltas),
                        "percent_change": _effect(relative),
                        "action_repeat_effects": seed_means,
                    }
                    mode_deltas[mode] = deltas
                comparison["difference_of_changes_det_minus_sampled"] = _effect(
                    [
                        d - s
                        for d, s in zip(
                            mode_deltas["deterministic"], mode_deltas["sampled"]
                        )
                    ]
                )
                effects[f"{first}_to_{second}"] = comparison
            swaps = {}
            for policy, gates, mode in policies:
                if policy == gates:
                    continue
                deltas = [
                    by_key[policy, gates, mode, 0, group]["cost_mean"]
                    - by_key["selected", "selected", mode, 0, group]["cost_mean"]
                    for group in groups
                ]
                swaps[f"quantities={policy}/gates={gates}"] = {
                    "relative_to_selected_cost": _effect(deltas),
                    "percent_of_selected": 100
                    * float(np.mean(deltas))
                    / metrics["selected/gates=selected/deterministic"]["cost"],
                }
            first, second = (
                ("early", "selected") if subject == "mlp" else ("selected", "late")
            )
            factorial_values = {
                name: []
                for name in (
                    "gate_effect_with_source_quantities",
                    "gate_effect_with_later_quantities",
                    "quantity_effect_with_source_gates",
                    "quantity_effect_with_later_gates",
                    "interaction",
                )
            }
            for group in groups:
                source = by_key[first, first, "deterministic", 0, group]["cost_mean"]
                later = by_key[second, second, "deterministic", 0, group]["cost_mean"]
                later_gates = by_key[first, second, "deterministic", 0, group][
                    "cost_mean"
                ]
                later_quantities = by_key[second, first, "deterministic", 0, group][
                    "cost_mean"
                ]
                effects_at_group = (
                    later_gates - source,
                    later - later_quantities,
                    later_quantities - source,
                    later - later_gates,
                    later - later_gates - later_quantities + source,
                )
                for name, value in zip(factorial_values, effects_at_group):
                    factorial_values[name].append(value)
            summary[f"{subject}/{partition}"] = {
                "metrics": metrics,
                "checkpoint_effects": effects,
                "swaps": swaps,
                "deterministic_gate_quantity_factorial": {
                    name: _effect(values) for name, values in factorial_values.items()
                },
                "streams_exact": True,
                "groups": groups,
                "device": rows[0]["device"],
                "records": len(rows),
            }
    write_json(root / "summary.json", summary)
    if len(list((root / "value").glob("*.json"))) == 2:
        _write_value_summary(root)
    print(
        json.dumps(
            {
                key: {"effects": value["checkpoint_effects"], "swaps": value["swaps"]}
                for key, value in summary.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
