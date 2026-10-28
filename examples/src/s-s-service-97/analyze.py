# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Report trajectory uncertainty and demanded-pair diagnostics after freezing."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common.comparison import compare_service_windows, summarize_late_service
from common.evaluation import write_json
from common.verify import compare, native_path


def _interval(values: np.ndarray, seed: int, group_size: int = 1) -> dict:
    """Percentile bootstrap whole trajectories or consecutive rollout pairs."""
    groups = values.reshape(-1, group_size).mean(axis=1)
    rng = np.random.default_rng(seed)
    means = groups[rng.integers(0, len(groups), size=(20000, len(groups)))].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "bootstrap_95_ci": np.quantile(means, [0.025, 0.975]).tolist(),
        "units": len(groups),
        "resamples": 20000,
        "seed": seed,
    }


def main() -> None:
    """Write native episode comparisons, confidence intervals and subgroup tails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    pairing = compare(args.parent, args.candidate, identical=False)
    child = pd.read_parquet(native_path(args.candidate) / "episodes.parquet")
    parent = pd.read_parquet(native_path(args.parent) / "episodes.parquet")
    vectors = {
        "service_percentage": child.service_level.to_numpy() * 100,
        "fill_percentage": child.fill_rate.to_numpy() * 100,
        "paired_cost_difference": (child.total_cost - parent.total_cost).to_numpy(),
        "paired_service_difference_pp": (
            child.service_level - parent.service_level
        ).to_numpy()
        * 100,
        "paired_fill_difference_pp": (child.fill_rate - parent.fill_rate).to_numpy()
        * 100,
    }
    uncertainty = {
        key: {
            "trajectory": _interval(value, 970042),
            "rollout_pair": _interval(value, 970042, 2),
        }
        for key, value in vectors.items()
    }
    windows = compare_service_windows(args.parent, args.candidate)
    windows.reset_index().to_csv(args.output / "paired-pair-windows.csv", index=False)
    subgroup = []
    for window in ["measurement", "late"]:
        frame = windows.loc[window]
        for node, group in frame.groupby(level="node_idx"):
            values = group.candidate_service_level * 100
            subgroup.append(
                {
                    "window": window,
                    "node_idx": int(node),
                    "pairs": len(group),
                    "service_mean_percentage": float(values.mean()),
                    "service_p05_percentage": float(values.quantile(0.05)),
                    "service_min_percentage": float(values.min()),
                    "pairs_below_97": int((values < 97).sum()),
                    "fill_mean_percentage": float(
                        group.candidate_fill_rate.mean() * 100
                    ),
                    "service_delta_pp": float(group.service_level_delta_pp.mean()),
                }
            )
    pd.DataFrame(subgroup).to_csv(args.output / "subgroups.csv", index=False)
    child.to_csv(args.output / "confirmation-episodes.csv", index=False)
    late = {}
    for name, path in [("parent", args.parent), ("candidate", args.candidate)]:
        fill, service = summarize_late_service(native_path(path) / "trajectories")
        late[name] = {
            "fill_percentage": fill * 100,
            "service_percentage": service * 100,
        }
    write_json(
        args.output / "comparison.json",
        {
            "pairing": pairing,
            "uncertainty": uncertainty,
            "late_window": late,
            "relative_cost_difference": float(
                child.total_cost.mean() / parent.total_cost.mean() - 1
            ),
            "service_margin_pp": float(child.service_level.mean() * 100 - 97),
            "confirmation_mean_pass": bool(child.service_level.mean() * 100 >= 97),
            "subgroups": subgroup,
            "interval_note": "Percentile bootstrap, whole trajectories; rollout-pair sensitivity respects shared group RNG. Conditional on fixed policy/scenario; no tuning on these data.",
        },
    )


if __name__ == "__main__":
    main()
