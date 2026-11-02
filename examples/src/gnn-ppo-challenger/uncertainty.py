# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native final estimates and paired complete-group bootstrap for one frozen policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from qualification import _cohort_metrics, _read, compare, summarize
from reference.artifacts import sha256, write_json


def _observations(kpis: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return native per-episode observations, with fill and service in percent."""
    return {
        "cost": kpis["total_cost"].double(),
        "fill_percentage": kpis["fill_rate"].double() * 100,
        "service_percentage": kpis["service_level"].double() * 100,
    }


def _interval(values: torch.Tensor, indices: torch.Tensor) -> dict[str, float]:
    """Resample paired differences by complete independent groups of 32 episodes."""
    groups = values.reshape(-1, 32).mean(1)
    samples = groups[indices].mean(1)
    return {
        "point": float(values.mean()),
        "one_sided_95_lower": float(torch.quantile(samples, 0.05)),
        "two_sided_95_lower": float(torch.quantile(samples, 0.025)),
        "two_sided_95_upper": float(torch.quantile(samples, 0.975)),
    }


def main() -> None:
    """Accept only a completed fresh final partition; never relabel development."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--cohorts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    frozen = json.loads((args.evaluation / "frozen-before-final.json").read_text())
    if frozen["registration_sha256"] != sha256(args.registration / "groups.json"):
        raise ValueError("Final registration changed after freeze")
    groups = json.loads((args.registration / "groups.json").read_text())["final"]
    cohorts = json.loads(args.cohorts.read_text())["cohorts"]
    rng_record = json.loads((args.registration / "rng.json").read_text())
    rng = torch.Generator().manual_seed(rng_record["bootstrap_seed"])
    indices = torch.randint(
        len(groups), (rng_record["bootstrap_replicates"], len(groups)), generator=rng
    )
    arms = {}
    details = {}
    streams = None
    for name in ("selected", "teacher", "incumbent", "baseline", "parent"):
        path = args.evaluation / name
        protocol = json.loads((path / "complete.json").read_text())
        if (
            protocol["partition"] != "final"
            or protocol["episodes"] != 1024
            or protocol["groups"] != groups
        ):
            raise ValueError(f"Not the complete registered final partition: {name}")
        full, late, arm_streams = _read(path)
        if streams is not None and streams != arm_streams:
            raise ValueError(f"Actual demand/lead streams differ: {name}")
        streams = arm_streams
        details[name] = (_observations(full), _observations(late))
        startup = []
        for group in groups:
            data = torch.load(
                path / f"group-{group['index']:03d}" / "details.pt",
                weights_only=True,
                map_location="cpu",
            )
            startup.append(data["startup_kpis"])
        startup_kpis = {
            key: torch.cat([part[key] for part in startup]) for key in startup[0]
        }
        arms[name] = {
            "native_metrics": summarize(full),
            "last_125_native_metrics": summarize(late),
            "startup_180_native_metrics": summarize(startup_kpis),
            "native_cost_components": dict(
                zip(
                    (
                        "holding",
                        "lost_sales_penalty",
                        "fixed_ordering",
                        "variable_ordering",
                        "shipping",
                    ),
                    full["cost_by_component"].double().mean(0).tolist(),
                )
            ),
            "cohort_fill_service_percentage": _cohort_metrics(full, cohorts),
            "last_125_cohort_fill_service_percentage": _cohort_metrics(late, cohorts),
        }
    comparisons = {}
    for name in ("teacher", "incumbent", "baseline", "parent"):
        point = compare(
            args.evaluation / "selected",
            args.evaluation / name,
            cohorts,
            aggregate_margin=0.5 if name == "baseline" else 0.1,
            subgroup_gates=name != "baseline",
        )
        bounds = {}
        for period, index in (("full", 0), ("last_125", 1)):
            candidate, reference = details["selected"][index], details[name][index]
            for key in candidate:
                difference = (
                    reference[key] - candidate[key]
                    if key == "cost"
                    else candidate[key] - reference[key]
                )
                bounds[f"{period}/{key}"] = _interval(difference, indices)
        margin = 0.5 if name == "baseline" else 0.1
        confidence_pass = all(
            bounds[f"{period}/{metric}"]["one_sided_95_lower"] >= -margin
            for period in ("full", "last_125")
            for metric in ("fill_percentage", "service_percentage")
        )
        cost_pass = (
            point["relative_cost_percent"] <= -1
            and bounds["full/cost"]["one_sided_95_lower"] > 0
        )
        comparisons[name] = {
            "native_point_comparison": point,
            "paired_group_intervals": bounds,
            "aggregate_late_noninferiority_bounds_pass": confidence_pass,
            "one_percent_cost_and_positive_lower_bound_pass": cost_pass,
            "acceptance_pass": point["service_pass"]
            and confidence_pass
            and (cost_pass if name in ("teacher", "incumbent") else True),
        }
    write_json(
        args.output,
        {
            "final_metrics_available": True,
            "final_metrics": arms["selected"]["native_metrics"],
            "accepted": all(
                comparisons[name]["acceptance_pass"]
                for name in ("teacher", "incumbent", "baseline")
            ),
            "arms": arms,
            "comparisons": comparisons,
            "provenance": "1024 fresh native final episodes; frozen policy; 180 warmup + 365 measured; complete groups of 32",
            "bootstrap": {
                "replicates": len(indices),
                "seed": rng_record["bootstrap_seed"],
                "unit": "independent complete native group of 32",
                "paired": True,
            },
            "uncertainty_scope": "Conditional on one selected fitted seed and frozen policy; not training-seed uncertainty",
            "final_freeze_sha256": sha256(args.evaluation / "frozen-before-final.json"),
        },
    )


if __name__ == "__main__":
    main()
