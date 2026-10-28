# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize native costs, demanded pairs and requested routes by demand class."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from analyze import paired_interval
from inventory_lab.config import load_scenario_components, scenario_components_digest
from inventory_lab.sim.policy_inputs import configured_policy_inputs
from inventory_lab.sim.state import SimState

from common.evaluation import write_json
from common.verify import compare, native_path


def _window_totals(tensor: torch.Tensor, start: int) -> torch.Tensor:
    """Sum recorded native values in bounded memory, without scoring transitions."""
    result = torch.zeros((tensor.shape[0], *tensor.shape[2:]), dtype=torch.float64)
    for day in range(start, tensor.shape[1], 32):
        result += tensor[:, day : day + 32].double().sum(dim=1)
    return result


def main() -> None:
    """Retain every demanded pair and summarize fixed forecast-defined SKU groups."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    compare(args.reference, args.candidate, identical=False)
    components = load_scenario_components(
        args.scenario, catalog_root="configs/scenarios", device="cpu"
    )
    graph = components.graph
    handoff = json.loads((args.candidate / "handoff.json").read_text())
    identity = handoff["execution_identity"]
    if identity["source_scenario_digest"] != components.scenario.digest or identity[
        "execution_digest"
    ] != scenario_components_digest(components):
        raise ValueError(
            "Diagnostic scenario differs from the evaluated native scenario"
        )
    state = SimState.zeros(
        2,
        graph,
        components.lead_time_module.L_max,
        "cpu",
        components.initial_inventory_template,
    )
    inputs = configured_policy_inputs(
        state,
        components.demand_sampler,
        components.lead_time_module,
        components.cost_module,
    )
    means = inputs.demand_forecast.mu[0].mean(dim=0).numpy()
    classes = np.empty(graph.num_skus, dtype=np.int64)
    for group, indices in enumerate(
        np.array_split(np.argsort(means, kind="stable"), 4), start=1
    ):
        classes[indices] = group
    sku_indices = {str(key): index for key, index in graph.sku_id_to_idx.items()}
    windows = [
        ("measurement", handoff["protocol"]["warmup_steps"]),
        ("late", handoff["horizon"] - 125),
    ]
    if windows[1][1] < windows[0][1]:
        raise ValueError("Subgroup diagnostics require at least 125 measured days")
    service_rows = []
    cost_rows = []
    route_rows = []
    pair_tables = []
    for label, root in [("reference", args.reference), ("candidate", args.candidate)]:
        pairs = pd.read_parquet(root / "demanded_pair_windows.parquet")
        positions = pairs.sku_id.astype(str).map(sku_indices)
        if positions.isna().any():
            raise ValueError("Native demanded-pair SKU mapping differs")
        pairs["demand_class"] = classes[positions.to_numpy(dtype=np.int64)]
        pairs["policy"] = label
        pair_tables.append(pairs)
        for keys, group in pairs.groupby(
            ["episode_id", "window", "node_idx", "demand_class"], sort=True
        ):
            episode, window, node, demand_class = keys
            service_rows.append(
                {
                    "policy": label,
                    "episode_id": int(episode),
                    "window": window,
                    "node_idx": int(node),
                    "demand_class": int(demand_class),
                    "fill_rate": 1 - float(group.lost_sales.sum() / group.demand.sum()),
                    "service_level": float(group.service_level.mean()),
                    "demand": float(group.demand.sum()),
                    "lost_sales": float(group.lost_sales.sum()),
                }
            )
        native = native_path(root) / "trajectories"
        detailed = torch.load(
            native / "costs_by_node_sku.pt", weights_only=True, mmap=True
        )
        actions = torch.load(native / "actions.pt", weights_only=True, mmap=True)
        native_costs = torch.load(native / "costs.pt", weights_only=True, mmap=True)
        if detailed.ndim != 5 or detailed.shape[-1] != 5:
            raise ValueError("Unexpected native detailed-cost tensor layout")
        for window, start in windows:
            totals = _window_totals(detailed, start)
            torch.testing.assert_close(
                totals.sum(dim=(1, 2, 3)),
                _window_totals(native_costs, start).sum(dim=1),
                rtol=2e-5,
                atol=1,
            )
            quantities = _window_totals(actions, start)
            for demand_class in range(1, 5):
                members = np.flatnonzero(classes == demand_class)
                grouped = totals[:, :, members].sum(dim=2)
                for episode in range(len(grouped)):
                    for node in range(graph.num_nodes):
                        cost_rows.append(
                            {
                                "policy": label,
                                "episode_id": episode,
                                "window": window,
                                "node_idx": node,
                                "demand_class": demand_class,
                                **{
                                    name: float(grouped[episode, node, column])
                                    for column, name in enumerate(
                                        (
                                            "holding",
                                            "lost_sales",
                                            "fixed_order",
                                            "variable_order",
                                            "shipping",
                                        )
                                    )
                                },
                                "total_cost": float(grouped[episode, node].sum()),
                            }
                        )
            for edge in range(graph.num_edges):
                indices = torch.where(graph.action_edge == edge)[0]
                volume = quantities[:, indices].sum(dim=1)
                for episode, quantity in enumerate(volume):
                    route_rows.append(
                        {
                            "policy": label,
                            "episode_id": episode,
                            "window": window,
                            "edge_idx": edge,
                            "source_idx": int(graph.edge_src[edge]),
                            "destination_idx": int(graph.edge_dst[edge]),
                            "requested_quantity": float(quantity),
                        }
                    )
    services = pd.DataFrame(service_rows)
    costs = pd.DataFrame(cost_rows)
    routes = pd.DataFrame(route_rows)
    pd.concat(pair_tables, ignore_index=True).to_parquet(
        args.output / "all_demanded_pairs.parquet", index=False
    )
    for name, frame in [
        ("service", services),
        ("cost", costs),
        ("requested_routes", routes),
    ]:
        frame.to_parquet(args.output / (name + "_episodes.parquet"), index=False)
    comparisons = {}
    for name, frame, groups, metrics in [
        (
            "store_demand_class_service",
            services,
            ["window", "node_idx", "demand_class"],
            ["fill_rate", "service_level", "lost_sales"],
        ),
        (
            "node_demand_class_cost",
            costs,
            ["window", "node_idx", "demand_class"],
            [
                "total_cost",
                "holding",
                "lost_sales",
                "fixed_order",
                "variable_order",
                "shipping",
            ],
        ),
        (
            "requested_routes",
            routes,
            ["window", "edge_idx", "source_idx", "destination_idx"],
            ["requested_quantity"],
        ),
    ]:
        rows = []
        for keys, group in frame.groupby(groups, sort=True):
            reference = (
                group[group.policy == "reference"].set_index("episode_id").sort_index()
            )
            candidate = (
                group[group.policy == "candidate"].set_index("episode_id").sort_index()
            )
            if not reference.index.equals(candidate.index):
                raise ValueError("Subgroup episode pairing differs")
            rows.append(
                {
                    **{
                        name: value.item() if isinstance(value, np.generic) else value
                        for name, value in zip(groups, keys, strict=True)
                    },
                    "metrics": {
                        metric: {
                            "reference": float(reference[metric].mean()),
                            "candidate": float(candidate[metric].mean()),
                            "paired_difference": paired_interval(
                                (candidate[metric] - reference[metric]).to_numpy()
                            ),
                        }
                        for metric in metrics
                    },
                }
            )
        comparisons[name] = rows
    write_json(
        args.output / "summary.json",
        {
            "scenario": args.scenario,
            "node_names": graph.node_idx_to_name,
            "demanded_pairs": graph.num_skus * len(graph.retailer_indices),
            "class_definition": "Four equal-size SKU groups ranked by native initial forecast mean across stores; fixed before inspecting policy outcomes.",
            "class_forecast_ranges": {
                str(group): [
                    float(means[classes == group].min()),
                    float(means[classes == group].max()),
                ]
                for group in range(1, 5)
            },
            "comparisons": comparisons,
            "interpretation": "Costs are sums of native recorded components using native node/SKU attribution. Route quantities are requested flows; global accepted-flow differences use native counters. Fill is demand-weighted within each subgroup; service averages the native exported pair windows (which omit windows with zero total demand). Full native tensors retain all pairs. Exploratory episode-paired intervals have no multiplicity correction.",
        },
    )


if __name__ == "__main__":
    main()
