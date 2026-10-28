# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Paired uncertainty and subgroup diagnostics from completed native evidence.

Native metrics.json remains authoritative. Bootstrap calculations estimate
uncertainty of its statistics from native episode records; they do not score
transitions, recompute costs, or replace the native evaluation.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from analyze import paired_interval

from common.evaluation import write_json
from common.verify import compare, native_path, validate


def statistics(cost: np.ndarray, fill: np.ndarray, service: np.ndarray) -> dict:
    """Native statistical conventions, used only for resampling uncertainty."""
    size = cost.shape[-1]
    boundary = np.sort(cost, axis=-1)[..., math.ceil(0.95 * size) - 1]
    tail = boundary + np.maximum(cost - boundary[..., None], 0).mean(axis=-1) / 0.05
    return {
        "mean_total_cost": cost.mean(axis=-1),
        "mean_fill_rate_percentage": 100 * fill.mean(axis=-1),
        "mean_service_level_percentage": 100 * service.mean(axis=-1),
        "total_cost_std": cost.std(axis=-1, ddof=1),
        "cvar_95_total_cost": tail,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--cluster-size", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.resamples < 100:
        raise ValueError("At least 100 resamples required")
    compare(args.reference, args.candidate, identical=False)
    roots = (args.reference, args.candidate)
    frames = []
    points = []
    for root in roots:
        validate(root)
        frame = pd.read_parquet(native_path(root) / "episodes.parquet")
        native = json.loads((root / "metrics.json").read_text())
        derived = statistics(
            *[
                frame[name].to_numpy()
                for name in ("total_cost", "fill_rate", "service_level")
            ]
        )
        for key in native:
            np.testing.assert_allclose(derived[key], native[key], rtol=1e-10, atol=1e-7)
        frames.append(frame)
        points.append(native)
    size = len(frames[0])
    if size < 8:
        raise ValueError("Subgroup uncertainty requires at least eight episodes")
    rng = np.random.default_rng(20261015)
    if size % args.cluster_size:
        raise ValueError(
            "Bootstrap clusters must preserve complete native rollout groups"
        )
    group_count = size // args.cluster_size
    groups = rng.integers(0, group_count, size=(args.resamples, group_count))
    indices = (
        groups[..., None] * args.cluster_size + np.arange(args.cluster_size)
    ).reshape(args.resamples, size)
    draws = [
        statistics(
            *[
                frame[name].to_numpy()[indices]
                for name in ("total_cost", "fill_rate", "service_level")
            ]
        )
        for frame in frames
    ]
    intervals = {
        key: {
            "reference_native": points[0][key],
            "candidate_native": points[1][key],
            "candidate_percentile_95_ci": np.quantile(
                draws[1][key], [0.025, 0.975]
            ).tolist(),
            "paired_difference": points[1][key] - points[0][key],
            "paired_difference_percentile_95_ci": np.quantile(
                draws[1][key] - draws[0][key], [0.025, 0.975]
            ).tolist(),
        }
        for key in points[0]
    }
    windows = [
        pd.read_parquet(root / "demanded_pair_windows.parquet") for root in roots
    ]
    keys = ["episode_id", "window", "node_idx", "sku_id"]
    paired = windows[0].merge(
        windows[1],
        on=keys,
        suffixes=("_reference", "_candidate"),
        validate="one_to_one",
    )
    pair_intervals = []
    for (window, node, sku), group in paired.groupby(["window", "node_idx", "sku_id"]):
        pair_intervals.append(
            {
                "window": window,
                "node_idx": int(node),
                "sku_id": sku,
                **{
                    name + "_delta_pp": paired_interval(
                        100
                        * (
                            group[name + "_candidate"] - group[name + "_reference"]
                        ).to_numpy()
                    )
                    for name in ("fill_rate", "service_level")
                },
            }
        )
    # Exploratory demand-volume subgroups use identical reference-defined membership.
    groups = torch.load(args.reference / "native_kpis.pt", weights_only=True)
    demand = (
        torch.cat([group["kpis"]["cumulative_demand_by_node_sku"] for group in groups])
        .sum((1, 2))
        .numpy()
    )
    subgroups = []
    for quartile, members in enumerate(
        np.array_split(np.argsort(demand, kind="stable"), 4), start=1
    ):
        subgroups.append(
            {
                "demand_quartile": quartile,
                "episodes": len(members),
                "reference_demand_range": [
                    float(demand[members].min()),
                    float(demand[members].max()),
                ],
                "paired_differences": {
                    name: paired_interval(
                        (frames[1][name] - frames[0][name]).to_numpy()[members]
                    )
                    for name in (
                        "total_cost",
                        "holding_cost",
                        "lost_sales_cost",
                        "fixed_cost",
                        "fill_rate",
                        "service_level",
                    )
                },
            }
        )
    late = []
    for root in roots:
        trajectory = native_path(root) / "trajectories"
        costs = (
            torch.load(trajectory / "costs.pt", weights_only=True)[:, -125:]
            .double()
            .sum((1, 2))
            .numpy()
        )
        demand = torch.load(trajectory / "demand.pt", weights_only=True)[:, -125:]
        loss = torch.load(trajectory / "lost_sales.pt", weights_only=True)[:, -125:]
        late.append(
            {
                "total_cost": costs,
                "fill_rate": (
                    1 - loss.sum((1, 2, 3)) / demand.sum((1, 2, 3)).clamp_min(1e-8)
                ).numpy(),
                "service_level": (1 - (loss > 0).float().mean((1, 2, 3))).numpy(),
            }
        )
    write_json(
        args.output,
        {
            "bootstrap": {
                "resamples": args.resamples,
                "seed": 20261015,
                "unit": "paired episode"
                if args.cluster_size == 1
                else "paired native two-environment rollout group",
                "cluster_size": args.cluster_size,
                "interval": "percentile, approximate 95%; exploratory without multiplicity correction",
            },
            "native_metric_uncertainty": intervals,
            "demanded_pair_window_intervals": pair_intervals,
            "exploratory_demand_volume_subgroups": subgroups,
            "last_125_days": {
                name: {
                    "reference": float(late[0][name].mean()),
                    "candidate": float(late[1][name].mean()),
                    "paired_difference": paired_interval(late[1][name] - late[0][name]),
                }
                for name in late[0]
            },
            "convention": "Cost is native recorded cost. Mean paired CIs use 1.96 sample SD/sqrt(n). Fill/service outside bootstrap metric keys are fractions. Tail bootstrap uses exactly the upper 5% mass, with fractional boundary weight. Native point estimates are asserted equal before resampling.",
        },
    )


if __name__ == "__main__":
    main()
