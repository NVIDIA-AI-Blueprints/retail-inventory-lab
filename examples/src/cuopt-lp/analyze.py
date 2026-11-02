# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize native cost/service evidence with episode-paired uncertainty."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common.comparison import compare_service_windows, summarize_late_service
from common.evaluation import write_json
from common.verify import compare, native_path, validate

NATIVE_EPISODE_METRICS = (
    "total_cost",
    "holding_cost",
    "lost_sales_cost",
    "fixed_cost",
    "variable_cost",
    "shipping_cost",
    "fill_rate",
    "service_level",
    "inventory_turns",
    "average_daily_total_cost",
    "average_daily_holding_cost",
    "average_daily_lost_sales_cost",
    "average_daily_fixed_order_cost",
    "average_daily_variable_order_cost",
    "average_daily_shipping_cost",
    "total_lost_units",
    "stockout_node_sku_days",
    "average_on_hand_units",
    "average_pipeline_units",
    "requested_order_frequency",
    "average_accepted_order_size",
    "total_requested_quantity",
    "total_accepted_quantity",
    "constraint_binding_frequency",
    "stockout_events",
)


def paired_interval(values: np.ndarray) -> dict:
    mean = float(values.mean())
    radius = float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))
    return {"mean": mean, "approx_95_ci": [mean - radius, mean + radius]}


def describe(root: Path) -> dict:
    records = pd.read_parquet(native_path(root) / "episodes.parquet")
    groups = torch.load(root / "native_kpis.pt", weights_only=True)
    counters = {
        name: torch.cat([group["kpis"][name] for group in groups])
        for name in groups[0]["kpis"]
    }
    counts = {
        name: float(counters[name].double().mean())
        for name in (
            "positive_requested_action_lines",
            "positive_accepted_action_lines",
            "constraint_binding_action_lines",
        )
    }
    counts["cancelled_positive_lines_mean"] = (
        counts["positive_requested_action_lines"]
        - counts["positive_accepted_action_lines"]
    )
    cost = counters["total_cost"].double()
    late = summarize_late_service(native_path(root) / "trajectories")
    return {
        "metrics": json.loads((root / "metrics.json").read_text()),
        "native_means": {
            name: float(records[name].mean()) for name in NATIVE_EPISODE_METRICS
        },
        "native_line_counts": counts,
        "cost_dispersion_from_native_counters": {
            "sample_sd": float(cost.std(correction=1)),
            "historical_population_sd": float(cost.std(correction=0)),
        },
        "late_fill_rate": late[0],
        "late_service_level": late[1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    pairing = compare(args.reference, args.candidate, identical=False)
    validate(args.candidate)
    frames = [
        pd.read_parquet(native_path(root) / "episodes.parquet")
        for root in (args.reference, args.candidate)
    ]
    differences = {
        name: paired_interval((frames[1][name] - frames[0][name]).to_numpy())
        for name in NATIVE_EPISODE_METRICS
    }
    line_counts = []
    for root in (args.reference, args.candidate):
        groups = torch.load(root / "native_kpis.pt", weights_only=True)
        counts = {
            name: torch.cat([group["kpis"][name] for group in groups]).double().numpy()
            for name in (
                "positive_requested_action_lines",
                "positive_accepted_action_lines",
                "constraint_binding_action_lines",
            )
        }
        counts["cancelled_positive_lines"] = (
            counts["positive_requested_action_lines"]
            - counts["positive_accepted_action_lines"]
        )
        line_counts.append(counts)
    line_differences = {
        name: paired_interval(line_counts[1][name] - line_counts[0][name])
        for name in line_counts[0]
    }
    pairs = compare_service_windows(args.reference, args.candidate).reset_index()
    exceptions = pairs[
        (pairs.fill_rate_delta_pp < 0) | (pairs.service_level_delta_pp < 0)
    ]
    write_json(
        args.output,
        {
            "pairing": pairing,
            "reference": describe(args.reference),
            "candidate": describe(args.candidate),
            "paired_differences": differences,
            "paired_line_count_differences": line_differences,
            "demanded_pair_windows": pairs.to_dict(orient="records"),
            "all_local_service_deteriorations": exceptions.to_dict(orient="records"),
            "uncertainty_convention": "Episode-paired mean +/- 1.96 sample SD/sqrt(n); fill/service are fractions here. Native cost SD uses sample convention. No inference across scenarios.",
        },
    )


if __name__ == "__main__":
    main()
