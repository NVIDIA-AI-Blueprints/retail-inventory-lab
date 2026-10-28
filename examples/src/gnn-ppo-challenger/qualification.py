# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage-specific native service/cost gates on matched complete evaluation groups."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from reference.artifacts import write_json

METRICS = (
    "mean_total_cost",
    "mean_fill_rate_percentage",
    "mean_service_level_percentage",
    "total_cost_std",
    "cvar_95_total_cost",
)


def _read(
    directory: Path,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], list[dict[str, object]]]:
    """Read all native episode records centrally; never average shard tails or SDs."""
    identity = json.loads((directory / "complete.json").read_text())
    full, late, streams = [], [], []
    for group in identity["groups"]:
        root = directory / f"group-{group['index']:03d}"
        data = torch.load(root / "details.pt", map_location="cpu", weights_only=True)
        if data["seeds"] != group["labels"]:
            raise ValueError("Evaluation group labels differ from registration")
        full.append(data["kpis"])
        late.append(data["late_kpis"])
        streams.append(json.loads((root / "streams.json").read_text()))
    return (
        {key: torch.cat([part[key] for part in full]) for key in full[0]},
        {key: torch.cat([part[key] for part in late]) for key in late[0]},
        streams,
    )


def summarize(kpis: dict[str, torch.Tensor]) -> dict[str, float]:
    """Summarize finite native values with sample SD and percentage service units."""
    cost = kpis["total_cost"].double()
    result = {
        "mean_total_cost": float(cost.mean()),
        "mean_fill_rate_percentage": float(kpis["fill_rate"].double().mean() * 100),
        "mean_service_level_percentage": float(
            kpis["service_level"].double().mean() * 100
        ),
        "total_cost_std": float(cost.std(correction=1)),
        "cvar_95_total_cost": float(
            cost.topk(math.ceil(0.05 * len(cost))).values.mean()
        ),
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("Nonfinite native evaluation metric")
    return result


def _cohort_metrics(
    kpis: dict[str, torch.Tensor], cohorts: dict[str, list[int]]
) -> dict[str, list[float]]:
    """Derive cohort fill/service from native demanded, lost, and stockout counters."""
    demand = kpis["cumulative_demand_by_node_sku"].double()
    lost = kpis["cumulative_lost_sales_by_node_sku"].double()
    stockouts = kpis["stockout_rate_by_node_sku"].double()
    result = {}
    for name, ids in cohorts.items():
        for retailer in range(demand.shape[1]):
            demanded_units = demand[:, retailer, ids].sum(-1)
            lost_units = lost[:, retailer, ids].sum(-1)
            fill = torch.where(
                demanded_units > 0, 1 - lost_units / demanded_units.clamp_min(1e-8), 1.0
            )
            service = 1 - stockouts[:, retailer, ids].mean(-1)
            result[f"{name}/retailer-{retailer}"] = [
                float(fill.mean() * 100),
                float(service.mean() * 100),
            ]
        demanded_units = demand[..., ids].sum((1, 2))
        lost_units = lost[..., ids].sum((1, 2))
        result[f"{name}/pooled"] = [
            float(
                torch.where(
                    demanded_units > 0,
                    1 - lost_units / demanded_units.clamp_min(1e-8),
                    1.0,
                ).mean()
                * 100
            ),
            float((1 - stockouts[..., ids].mean((1, 2))).mean() * 100),
        ]
    return result


def compare(
    candidate: Path,
    comparator: Path,
    cohorts: dict[str, list[int]],
    aggregate_margin: float = 0.1,
    pair_margin: float = 0.5,
    subgroup_gates: bool = True,
) -> dict[str, object]:
    """Require matched actual streams and apply separate native service margins."""
    ck, cl, cs = _read(candidate)
    rk, rl, rs = _read(comparator)
    if cs != rs:
        raise ValueError(
            "Actual demand/lead-time streams differ between evaluation arms"
        )
    c, r = summarize(ck), summarize(rk)
    late_c, late_r = summarize(cl), summarize(rl)
    gaps = {key: c[key] - r[key] for key in METRICS}
    late_gaps = {key: late_c[key] - late_r[key] for key in METRICS}
    failures = []
    for key in ("mean_fill_rate_percentage", "mean_service_level_percentage"):
        if gaps[key] < -aggregate_margin:
            failures.append(f"aggregate {key}")
        if late_gaps[key] < -aggregate_margin:
            failures.append(f"last-125-day {key}")
    cohort_c, cohort_r = _cohort_metrics(ck, cohorts), _cohort_metrics(rk, cohorts)
    subgroup_gaps = {
        name: [a - b for a, b in zip(values, cohort_r[name])]
        for name, values in cohort_c.items()
    }
    if subgroup_gates:
        for name, values in subgroup_gaps.items():
            if min(values) < -pair_margin:
                failures.append(f"subgroup {name}")
    cfill = ck["fill_rate_by_node_sku"].double() * 100
    rfill = rk["fill_rate_by_node_sku"].double() * 100
    demanded = ck["cumulative_demand_by_node_sku"] > 0
    if not torch.equal(demanded, rk["cumulative_demand_by_node_sku"] > 0):
        raise ValueError("Demanded pair sets differ on matched streams")
    c_zero = (cfill <= 0) & demanded
    r_zero = (rfill <= 0) & demanded
    active = demanded.any(0)
    c_min = float(cfill.mean(0)[active].min())
    r_min = float(rfill.mean(0)[active].min())
    persistent = int(((cfill.mean(0) <= 0) & active).sum())
    new_zeros = int((c_zero & ~r_zero).sum())
    if subgroup_gates:
        if persistent:
            failures.append("persistent zero-fill demanded pairs")
        if new_zeros:
            failures.append("new zero-fill episode/pairs")
        if c_min < r_min - pair_margin:
            failures.append("minimum mean pair fill")
    return {
        "candidate_metrics": c,
        "comparator_metrics": r,
        "native_metric_gaps": gaps,
        "relative_cost_percent": (c["mean_total_cost"] / r["mean_total_cost"] - 1)
        * 100,
        "late_metric_gaps": late_gaps,
        "subgroup_fill_service_gaps_pp": subgroup_gaps,
        "candidate_minimum_mean_pair_fill_percentage": c_min,
        "comparator_minimum_mean_pair_fill_percentage": r_min,
        "candidate_zero_fill_episode_pairs": int(c_zero.sum()),
        "persistent_zero_fill_pairs": persistent,
        "new_zero_fill_episode_pairs": new_zeros,
        "streams_identical": True,
        "service_failures": failures,
        "service_pass": not failures,
    }


def main() -> None:
    """Qualify a parent against its teacher and native reference; retain incumbent gaps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--incumbent", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--cohorts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cohorts = json.loads(args.cohorts.read_text())["cohorts"]
    teacher = compare(args.candidate, args.teacher, cohorts)
    incumbent = compare(args.candidate, args.incumbent, cohorts)
    baseline = compare(
        args.candidate,
        args.baseline,
        cohorts,
        aggregate_margin=0.5,
        subgroup_gates=False,
    )
    qualified = (
        teacher["service_pass"]
        and baseline["service_pass"]
        and teacher["relative_cost_percent"] <= 1.0
    )
    write_json(
        args.output,
        {
            "stage": "pre-PPO parent",
            "qualified": qualified,
            "teacher": teacher,
            "incumbent_record_only": incumbent,
            "native_baseline": baseline,
            "provenance": "512-episode primary development, 180+365 native days; these are not final policy metrics",
        },
    )
    print(
        json.dumps(
            {
                "qualified": qualified,
                "teacher_cost_gap_percent": teacher["relative_cost_percent"],
                "teacher_failures": teacher["service_failures"],
                "baseline_failures": baseline["service_failures"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
