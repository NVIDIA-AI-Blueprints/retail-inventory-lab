# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize retained native final diagnostics without changing policy selection."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from inventory_lab.config import load_scenario_components
from policy import nodes_for
from simulation import write_json


def _quantiles(value: torch.Tensor) -> dict[str, float]:
    """Describe a finite diagnostic distribution with fixed empirical quantiles."""
    values = value.double().flatten()
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite diagnostic")
    levels = torch.tensor([0, 0.01, 0.05, 0.5, 0.95, 0.99, 1], dtype=torch.float64)
    return dict(
        zip(
            ["min", "p01", "p05", "median", "p95", "p99", "max"],
            torch.quantile(values, levels).tolist(),
            strict=True,
        )
    )


def summarize(root: Path) -> dict[str, object]:
    """Read all 500 ordered groups and aggregate native counters, never inferred costs."""
    paths = sorted(root.glob("group-*.pt"))
    if len(paths) != 500:
        raise ValueError(
            "Final diagnostics require exactly 500 complete two-row groups"
        )
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    g = c.graph
    upstream = ~g.retailer_mask[g.edge_dst[g.action_edge]]
    sums: dict[str, torch.Tensor] = {}
    startup_cost = torch.zeros((), dtype=torch.float64)
    late_cost = torch.zeros((), dtype=torch.float64)
    late_demand = torch.zeros(4, 2000, dtype=torch.float64)
    late_lost = torch.zeros_like(late_demand)
    late_stockout = torch.zeros_like(late_demand)
    stockout = torch.zeros_like(late_demand)
    request_variances = []
    for path in paths:
        data = torch.load(path, map_location="cpu", weights_only=True)
        kpi = data["native_kpis"]
        if not (kpi["measured_step_count"] == 365).all():
            raise ValueError("Diagnostic measured horizon mismatch")
        for key, value in kpi.items():
            if value.ndim == 0:
                continue
            reduced = value.double().sum(0)
            sums[key] = sums.get(key, torch.zeros_like(reduced)) + reduced
        startup_cost += data["startup_kpis"]["total_cost"].double().sum()
        late = data["late_start_counters"]
        late_cost += (kpi["total_cost"] - late["total_cost"]).double().sum()
        late_demand += (
            (
                kpi["cumulative_demand_by_node_sku"]
                - late["cumulative_demand_by_node_sku"]
            )
            .double()
            .sum(0)
        )
        late_lost += (
            (
                kpi["cumulative_lost_sales_by_node_sku"]
                - late["cumulative_lost_sales_by_node_sku"]
            )
            .double()
            .sum(0)
        )
        final_stockout = data["final_stockout_steps"].double()
        stockout += final_stockout.sum(0)
        late_stockout += (final_stockout - late["stockout_steps"]).sum(0)
        variance = (
            data["request_sum_squares"] / 365 - (data["request_sum"] / 365).square()
        )
        # Cancellation can create tiny negative roundoff; retain and report it.
        request_variances.append(variance)
    variance = torch.cat(request_variances)
    demand = sums["cumulative_demand_by_node_sku"]
    lost = sums["cumulative_lost_sales_by_node_sku"]
    fill = torch.where(demand > 0, 1 - lost / demand, 1.0)
    service = 1 - stockout / (1000 * 365)
    scalar_means = {
        key: float(value / 1000) for key, value in sums.items() if value.ndim == 0
    }
    retailer_rows = []
    for row, node in enumerate(nodes_for(g, True)):
        retailer_rows.append(
            {
                "retailer": g.node_idx_to_name[node],
                "pooled_fill_percentage": float(
                    (1 - lost[row].sum() / demand[row].sum()) * 100
                ),
                "mean_service_percentage": float(service[row].mean() * 100),
                "sku_fill_percentage_quantiles": _quantiles(fill[row] * 100),
                "sku_service_percentage_quantiles": _quantiles(service[row] * 100),
            }
        )
    return {
        "episodes": 1000,
        "native_scalar_means": scalar_means,
        "mean_native_cost_by_component": (sums["cost_by_component"] / 1000).tolist(),
        "mean_startup_60_day_cost": float(startup_cost / 1000),
        "last_125_days": {
            "mean_total_cost": float(late_cost / 1000),
            "mean_daily_cost": float(late_cost / 125000),
            "pooled_fill_percentage": float(
                (1 - late_lost.sum() / late_demand.sum()) * 100
            ),
            "mean_service_percentage": float((1 - late_stockout / 125000).mean() * 100),
        },
        "retailers": retailer_rows,
        "daily_requested_quantity_variance": {
            "definition": "Per episode/action population variance over 365 measurement days; descriptive, not optimized",
            "upstream_mean": float(variance[:, upstream].mean()),
            "retailer_mean": float(variance[:, ~upstream].mean()),
            "minimum_including_roundoff": float(variance.min()),
            "upstream_distribution": _quantiles(variance[:, upstream]),
            "retailer_distribution": _quantiles(variance[:, ~upstream]),
        },
    }


def main() -> None:
    """Write behavior diagnostics only after full paired confirmation evidence exists."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    write_json(args.output, summarize(args.root))


if __name__ == "__main__":
    main()
