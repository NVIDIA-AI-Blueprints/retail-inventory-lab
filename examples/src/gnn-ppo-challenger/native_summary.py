# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compact native evidence without treating days or SKUs as independent episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from qualification import _cohort_metrics, _read, summarize
from reference.artifacts import write_json


def main() -> None:
    """Summarize a completed, explicitly labelled native evaluation partition."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--cohorts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    protocol = json.loads((args.evaluation / "complete.json").read_text())
    cohorts = json.loads(args.cohorts.read_text())["cohorts"]
    full, late, _ = _read(args.evaluation)
    startup = []
    route_sum = torch.zeros(12, 4, dtype=torch.float64)
    for group in protocol["groups"]:
        data = torch.load(
            args.evaluation / f"group-{group['index']:03d}" / "details.pt",
            map_location="cpu",
            weights_only=True,
        )
        startup.append(data["startup_kpis"])
        route_sum += data["route_stats"].sum((0, 1))
    startup_kpis = {
        key: torch.cat([part[key] for part in startup]) for key in startup[0]
    }
    result = {
        "partition": protocol["partition"],
        "episodes": protocol["episodes"],
        "metrics": summarize(full),
        "last_125_metrics": summarize(late),
        "startup_180_metrics": summarize(startup_kpis),
        "cost_components": dict(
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
        "route_columns": [
            "requested_units",
            "realized_units",
            "active_sku_days",
            "constrained_sku_days",
        ],
        "route_mean_per_episode": (route_sum / protocol["episodes"]).tolist(),
        "source": "Inventory Lab native KPI tensors and realized transitions; service/fill in percent",
    }
    write_json(args.output, result)


if __name__ == "__main__":
    main()
