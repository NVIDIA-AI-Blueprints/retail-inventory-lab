# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare a candidate inventory policy with a reference using saved evaluations.

Inputs are evaluation directories produced by common.evaluation,
including handoff metadata, native episode records and trajectories, and
demanded_pair_windows.parquet. Stream pairing is checked through verify.compare()
before differences are calculated. Paired confidence intervals require equally
sized episode sets with at least two episodes.

Report mean and relative cost differences, an approximate paired 95% confidence
interval, and fill-rate/service-level changes in percentage points. Additional
diagnostics cover demanded node/SKU service windows, startup ordering during the
first 60 saved periods, service over the last 125 saved periods, and routes used
by the reference but never requested by the candidate. Shorter trajectories use
the available periods. These diagnostics do not replace native simulator KPIs.

CLI usage (from the repository root)::

    uv run python -m common.comparison runs/reference runs/candidate \
        --output runs/comparison

The CLI writes comparison.json and paired-pair-windows.csv, and prints the JSON
summary. Without --output, both files go into the candidate directory. Invalid
pairing or incompatible evidence raises an error and exits unsuccessfully.

PPO checkpoint selection also imports summarize(). That function returns the
summary dictionary and writes the paired-window CSV; its caller writes the JSON
and applies checkpoint qualification rules.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import Tensor

from common.evaluation import write_json
from common.verify import compare, native_path


def compare_service_windows(reference: Path, candidate: Path) -> pd.DataFrame:
    """Compare mean service for each demanded node/SKU in each saved window."""
    windows = []
    for name, root in (("reference", reference), ("candidate", candidate)):
        frame = pd.read_parquet(root / "demanded_pair_windows.parquet")
        grouped = frame.groupby(["window", "node_idx", "sku_id"])[
            ["fill_rate", "service_level"]
        ].mean()
        grouped.columns = [f"{name}_{column}" for column in grouped.columns]
        windows.append(grouped)

    comparison = windows[0].join(windows[1], how="outer")
    if comparison.isna().any().any():
        raise ValueError("Demanded node/SKU coverage differs between evaluations")
    for metric in ("fill_rate", "service_level"):
        comparison[f"{metric}_delta_pp"] = 100 * (
            comparison[f"candidate_{metric}"] - comparison[f"reference_{metric}"]
        )
    return comparison


def summarize_startup(actions: Tensor) -> dict[str, Any]:
    """Describe requested orders at startup and during the first 60 periods."""
    return {
        "initial_positive_action_lines_mean": float(
            (actions[:, 0] > 0).sum(-1).float().mean()
        ),
        "initial_requested_units_mean": float(actions[:, 0].sum(-1).mean()),
        "first_60_requested_units_mean": float(actions[:, :60].sum((1, 2)).mean()),
        "positive_lines_by_action": (actions > 0).sum((0, 1)).tolist(),
        "first_60_positive_lines_by_action": (actions[:, :60] > 0).sum((0, 1)).tolist(),
        "initial_positive_lines_by_action": (actions[:, 0] > 0).sum(0).tolist(),
        "initial_mean_requested_by_action": actions[:, 0].mean(0).tolist(),
    }


def summarize_late_service(trajectory_dir: Path) -> tuple[float, float]:
    """Return mean episode fill and service over the last 125 saved periods."""
    demand = torch.load(trajectory_dir / "demand.pt", weights_only=True)[:, -125:]
    lost_sales = torch.load(trajectory_dir / "lost_sales.pt", weights_only=True)[
        :, -125:
    ]
    fill_rate = 1 - lost_sales.sum((1, 2, 3)) / demand.sum((1, 2, 3)).clamp_min(1e-8)
    service_level = 1 - (lost_sales > 0).float().mean((1, 2, 3))
    return float(fill_rate.mean()), float(service_level.mean())


def summarize(
    reference: Path, candidate: Path, output: Path | None = None
) -> dict[str, Any]:
    """Compare paired evaluations without changing simulator-owned metrics."""
    output = candidate if output is None else output
    output.mkdir(parents=True, exist_ok=True)
    pairing = compare(reference, candidate, identical=False)
    reference_native = native_path(reference)
    candidate_native = native_path(candidate)
    reference_episodes = pd.read_parquet(reference_native / "episodes.parquet")
    candidate_episodes = pd.read_parquet(candidate_native / "episodes.parquet")
    if (
        len(reference_episodes) != len(candidate_episodes)
        or len(candidate_episodes) < 2
    ):
        raise ValueError(
            "Paired confidence intervals require equal episode counts of at least two"
        )

    cost_delta = candidate_episodes.total_cost - reference_episodes.total_cost
    margin = 1.96 * float(cost_delta.std(ddof=1)) / math.sqrt(len(cost_delta))
    mean_cost_delta = float(cost_delta.mean())
    relative_cost_delta = float(
        candidate_episodes.total_cost.mean() / reference_episodes.total_cost.mean() - 1
    )
    fill_delta = float(
        (candidate_episodes.fill_rate - reference_episodes.fill_rate).mean() * 100
    )
    service_delta = float(
        (candidate_episodes.service_level - reference_episodes.service_level).mean()
        * 100
    )

    service_windows = compare_service_windows(reference, candidate)
    service_windows.reset_index().to_csv(
        output / "paired-pair-windows.csv", index=False
    )
    reference_actions = torch.load(
        reference_native / "trajectories/actions.pt", weights_only=True
    )
    candidate_actions = torch.load(
        candidate_native / "trajectories/actions.pt", weights_only=True
    )
    teacher_active_routes = (reference_actions > 0).any((0, 1))
    candidate_active_routes = (candidate_actions > 0).any((0, 1))
    reference_late_fill, reference_late_service = summarize_late_service(
        reference_native / "trajectories"
    )
    candidate_late_fill, candidate_late_service = summarize_late_service(
        candidate_native / "trajectories"
    )

    return {
        "paired_stream_check": pairing,
        "episodes": len(cost_delta),
        "cost_relative_difference": relative_cost_delta,
        "paired_cost_difference_mean": mean_cost_delta,
        "paired_cost_difference_approx_95_ci": [
            mean_cost_delta - margin,
            mean_cost_delta + margin,
        ],
        "fill_delta_pp": fill_delta,
        "service_delta_pp": service_delta,
        "aggregate_fidelity_pass": abs(relative_cost_delta) <= 0.01
        and fill_delta >= -0.5
        and service_delta >= -0.5,
        "teacher_active_routes_never_requested": torch.where(
            teacher_active_routes & ~candidate_active_routes
        )[0].tolist(),
        "startup": {
            "reference": summarize_startup(reference_actions),
            "candidate": summarize_startup(candidate_actions),
        },
        "late_fill_delta_pp": 100 * (candidate_late_fill - reference_late_fill),
        "late_service_delta_pp": 100
        * (candidate_late_service - reference_late_service),
        "candidate_worst_pair_fill_rate": float(
            service_windows.candidate_fill_rate.min()
        ),
        "worst_pair_fill_delta_pp": float(service_windows.fill_rate_delta_pp.min()),
        "worst_pair_service_delta_pp": float(
            service_windows.service_level_delta_pp.min()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--output", type=Path, help="Separate comparison directory for multiple parents"
    )
    args = parser.parse_args()
    result = summarize(args.reference, args.candidate, args.output)
    write_json((args.output or args.candidate) / "comparison.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
