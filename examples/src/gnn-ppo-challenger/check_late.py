# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify derived last-125-day native KPIs against an independent physical-state continuation."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from bundle import GNNPolicy
from inventory_lab.config import load_scenario_components
from inventory_lab.sim.kpi import compute_episode_kpis
from reference.artifacts import load_bundle, write_json
from reference.collector import NativeCollector
from reference.evaluation import evaluate


def main() -> None:
    """Reconcile native counter differences against metric reset at measured day 240."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    p, d, _ = load_bundle(args.teacher, c)
    policy = GNNPolicy(p, d)
    labels = [51_310_000, 51_310_001]
    evaluate(c, p, policy, labels, args.output / "full")
    retained = torch.load(args.output / "full/details.pt", weights_only=True)[
        "late_kpis"
    ]
    col = NativeCollector(c, p, labels)
    with torch.no_grad():
        for day in range(545):
            if day == 420:
                inventory, pipeline = (
                    col.state.inventory.clone(),
                    col.state.pipeline.clone(),
                )
                col.state.reset_metrics()
                torch.testing.assert_close(
                    inventory, col.state.inventory, rtol=0, atol=0
                )
                torch.testing.assert_close(pipeline, col.state.pipeline, rtol=0, atol=0)
            col.advance(policy(col.state))
    actual = compute_episode_kpis(col.state, c.graph)
    errors = {}
    for key in (
        "fill_rate",
        "service_level",
        "fill_rate_by_node_sku",
        "stockout_rate_by_node_sku",
        "cumulative_demand_by_node_sku",
        "cumulative_lost_sales_by_node_sku",
        "total_cost",
        "cost_by_component",
    ):
        torch.testing.assert_close(actual[key], retained[key], rtol=2e-5, atol=1e-5)
        errors[key] = float((actual[key] - retained[key]).abs().max())
    write_json(
        args.output / "check.json",
        {
            "passed": True,
            "last_days": 125,
            "warmup_days": 180,
            "measured_days": 365,
            "native_counter_difference_vs_independent_metric_reset": errors,
            "rtol": 2e-5,
            "atol": 1e-5,
            "policy_quality_claim": False,
        },
    )


if __name__ == "__main__":
    main()
