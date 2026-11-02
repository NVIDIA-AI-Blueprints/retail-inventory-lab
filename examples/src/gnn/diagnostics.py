# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize native startup and training-defined demand cohorts after evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common.evaluation import write_json
from common.policy_bundle import load_policy_bundle
from common.verify import native_path


def _summarize_group(frame: pd.DataFrame) -> dict[str, float | int]:
    """Keep demand-weighted fill separate from equally weighted pair service."""
    pair_means = frame.groupby(["node_idx", "sku_id"])[
        ["fill_rate", "service_level"]
    ].mean()
    demand = float(frame.demand.sum())
    lost = float(frame.lost_sales.sum())
    return {
        "episode_pair_rows": len(frame),
        "distinct_pairs": len(pair_means),
        "demand_units": demand,
        "lost_units": lost,
        "demand_weighted_fill_percentage": 100 * (1 - lost / demand),
        "mean_pair_service_percentage": 100 * float(frame.service_level.mean()),
        "minimum_pair_mean_fill_percentage": 100 * float(pair_means.fill_rate.min()),
        "zero_fill_episode_pairs": int((frame.fill_rate == 0).sum()),
    }


def main() -> None:
    """Read saved native arrays; do not rerun the simulator or redefine its KPIs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--training-shard", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, _ = load_policy_bundle(args.bundle, device="cpu")
    bundle = torch.load(args.bundle, weights_only=True, map_location="cpu")
    graph = bundle["graph_contract"]
    raw = torch.load(
        args.training_shard, weights_only=True, map_location="cpu", mmap=True
    )["features"][0]
    start = 2 * graph["num_nodes"]
    stop = start + len(graph["retailer_indices"])
    daily_volume = raw[:, start:stop].sum(-1).numpy() * model.encoder.quantity_scale
    boundaries = np.quantile(daily_volume, [0.25, 0.5, 0.75])
    cohort_by_index = np.digitize(daily_volume, boundaries, right=True) + 1
    cohort_by_id = {
        sku_id: int(cohort_by_index[index])
        for sku_id, index in graph["sku_id_to_idx"].items()
    }
    frame = pd.read_parquet(args.evaluation / "demanded_pair_windows.parquet")
    frame["volume_quartile"] = frame.sku_id.map(cohort_by_id)
    if frame.volume_quartile.isna().any():
        raise ValueError("Evaluation SKU IDs differ from the supplied bundle")
    groups = []
    for keys, subset in frame.groupby(["window", "volume_quartile", "node_idx"]):
        window, quartile, node = keys
        groups.append(
            {
                "window": window,
                "volume_quartile": int(quartile),
                "node_idx": int(node),
                **_summarize_group(subset),
            }
        )
    native = native_path(args.evaluation)
    trajectory = native / "trajectories"
    demand = torch.load(trajectory / "demand.pt", weights_only=True, mmap=True)[:, :60]
    lost = torch.load(trajectory / "lost_sales.pt", weights_only=True, mmap=True)[
        :, :60
    ]
    startup_fill = 1 - lost.sum((1, 2, 3)) / demand.sum((1, 2, 3)).clamp_min(1e-8)
    startup_service = 1 - (lost > 0).float().mean((1, 2, 3))
    episodes = pd.read_parquet(native / "episodes.parquet")
    cost_columns = [
        "total_cost",
        "holding_cost",
        "lost_sales_cost",
        "fixed_cost",
        "variable_cost",
        "shipping_cost",
    ]
    write_json(
        args.output,
        {
            "scope": "Diagnostics from native saved arrays; official KPIs remain metrics.json",
            "evaluation": str(args.evaluation),
            "cohort_source": str(args.training_shard),
            "cohort_definition": "First training observation, summed retailer causal forecast mean",
            "daily_forecast_quartile_boundaries": boundaries.tolist(),
            "startup_first_60_saved_days": {
                "mean_episode_fill_percentage": 100 * float(startup_fill.mean()),
                "mean_episode_service_percentage": 100 * float(startup_service.mean()),
            },
            "native_mean_cost_components": episodes[cost_columns].mean().to_dict(),
            "subgroups": groups,
        },
    )


if __name__ == "__main__":
    main()
