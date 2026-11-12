# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a synthetic customer-scale retail bundle; no policy experiments are run."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

import yaml

from inventory_lab.config.scenario import scenario_bundle_digest
from inventory_lab.graph.compiler import CSV_HEADERS

DEFAULT_RECIPE = Path(__file__).parent / "scenario_inputs/customer_scale.yaml"


def _partition(items: list, fractions: list[float]) -> list[list]:
    """Largest-remainder rounding, with recipe order breaking ties."""
    if any(f < 0 for f in fractions) or not math.isclose(sum(fractions), 1.0):
        raise ValueError("Partition fractions must be nonnegative and sum to one")
    exact = [len(items) * f for f in fractions]
    counts = [math.floor(n) for n in exact]
    for i in sorted(range(len(counts)), key=lambda i: -(exact[i] - counts[i]))[:len(items) - sum(counts)]:
        counts[i] += 1
    result, offset = [], 0
    for count in counts:
        result.append(items[offset:offset + count])
        offset += count
    return result


def prepare(recipe_path: Path, preset: str, output_dir: Path, seed: int | None = None) -> dict:
    recipe = yaml.safe_load(recipe_path.read_text())
    counts = recipe["presets"][preset]
    suppliers, warehouses, skus, stores = (counts[key] for key in ("suppliers", "warehouses", "skus", "stores"))
    if any(type(n) is not int or n <= 0 for n in counts.values()):
        raise ValueError("Preset counts must be positive integers")
    if suppliers < 2 or warehouses < 2 or stores < warehouses:
        raise ValueError("Require at least two suppliers/warehouses and one store per warehouse")
    seed = recipe["seed"] if seed is None else seed
    rng = random.Random(seed)
    sku_ids = list(range(1, skus + 1))
    primary_count = (suppliers + 1) // 2
    alternate_count = suppliers - primary_count

    # Independent shuffles avoid coupling supplier, assortment and economic classes.
    assigned = rng.sample(sku_ids, skus)
    dual, single = _partition(assigned, [recipe["sourcing"]["dual_source_fraction"],
                                       1 - recipe["sourcing"]["dual_source_fraction"]])
    if skus < primary_count or len(dual) < alternate_count:
        raise ValueError("Not enough primary/dual-source SKUs for every supplier to participate")
    primary = {sku: i % primary_count for i, sku in enumerate(rng.sample(sku_ids, skus))}
    alternate = {sku: primary_count + i % alternate_count for i, sku in enumerate(dual)}

    assortment = recipe["assortment"]
    core, regional, selective = _partition(rng.sample(sku_ids, skus), [
        assortment["core_fraction"], assortment["regional_fraction"], assortment["selective_fraction"],
    ])
    if not core:
        raise ValueError("At least one core SKU is required for every store's backup route")
    regional_sets = [set(regional[r::warehouses]) for r in range(warehouses)]
    selective_count = math.ceil(len(selective) * assortment["selective_store_fraction"])
    if not 0 < assortment["selective_store_fraction"] <= 1 or selective_count * stores < len(selective):
        raise ValueError("Selective store coverage must allow every selective SKU to be stocked")
    selections = [set(rng.sample(selective, selective_count)) for _ in range(stores)]
    coverage = Counter(sku for selected in selections for sku in selected)
    for sku in selective:
        if not coverage[sku]:
            # Swap a duplicated selection, retaining each store's assortment size.
            for selected in selections:
                removable = sorted(k for k in selected if coverage[k] > 1)
                if removable:
                    old = rng.choice(removable)
                    selected.remove(old)
                    selected.add(sku)
                    coverage[old] -= 1
                    coverage[sku] += 1
                    break
    store_skus = [sorted(set(core) | regional_sets[t % warehouses] | selected)
                  for t, selected in enumerate(selections)]
    warehouse_skus = [sorted(set().union(*(set(store_skus[t]) for t in range(r, stores, warehouses))))
                      for r in range(warehouses)]

    speeds = recipe["demand"]["speeds"]
    classes = recipe["economics"]["classes"]
    speed_groups = _partition(sku_ids, [v["fraction"] for v in speeds.values()])
    base_mean, dispersion, speed_by_sku, class_by_sku = {}, {}, {}, {}
    for (speed, settings), group in zip(speeds.items(), speed_groups, strict=True):
        lo, hi = settings["mean_range"]
        for i, sku in enumerate(group):
            base_mean[sku] = lo + (hi - lo) * i / max(1, len(group) - 1)
            dispersion[sku] = settings["dispersion"]
            speed_by_sku[sku] = speed
        economic_groups = _partition(rng.sample(group, len(group)), [v["fraction"] for v in classes.values()])
        for name, members in zip(classes, economic_groups, strict=True):
            class_by_sku.update(dict.fromkeys(members, name))

    sizes = [rng.uniform(*recipe["demand"]["store_size_range"]) for _ in range(stores)]
    popularity = [{sku: rng.uniform(*recipe["demand"]["regional_popularity_range"]) for sku in sku_ids}
                  for _ in range(warehouses)]
    means = []
    for t, assortment_skus in enumerate(store_skus):
        raw = {sku: base_mean[sku] * popularity[t % warehouses][sku] for sku in assortment_skus}
        scale = recipe["demand"]["average_store_volume"] * sizes[t] / sum(raw.values())
        means.append({sku: value * scale for sku, value in raw.items()})
    regional_means = [{sku: sum(means[t].get(sku, 0) for t in range(r, stores, warehouses))
                       for sku in warehouse_skus[r]} for r in range(warehouses)]
    network_means = {sku: sum(m.get(sku, 0) for m in means) for sku in sku_ids}
    capacities = recipe["capacity"]
    supplier_caps = [0.0] * suppliers
    for sku, mean in network_means.items():
        supplier_caps[primary[sku]] += mean * capacities[
            "primary_dual_ratio" if sku in alternate else "single_source_ratio"
        ]
        if sku in alternate:
            supplier_caps[alternate[sku]] += mean * capacities["alternate_dual_ratio"]

    graph_id = f"customer_scale_{preset}_v1"
    tables = {name: [] for name in CSV_HEADERS}
    tables["compiled_graphs.csv"].append([graph_id, f"Synthetic customer-scale retail ({preset})"])
    for i, kind in enumerate(["SUPPLIER"] * suppliers + ["DC"] * warehouses + ["RETAILER"] * stores, 1):
        tables["compiled_nodes.csv"].append([graph_id, i, kind])
    lead_overrides, pool_lanes = {}, {i + 1: [] for i in range(suppliers + warehouses)}
    transport = recipe["economics"]["transport"]

    def lane(src: int, dst: int, members: list[int], role: str, rank: int, pool: int) -> None:
        if not members:
            return
        number = len(tables["compiled_edges.csv"]) + 1
        edge = f"E-{number}"
        kind = "INBOUND" if src <= suppliers else "DELIVERY"
        tables["compiled_edges.csv"].append([
            graph_id, edge, number, src, dst, kind, transport[role], 0, 0, "", rank,
        ])
        tables["compiled_edge_skus.csv"].extend([graph_id, edge, sku, ""] for sku in members)
        lead_overrides[edge] = {"probabilities": recipe["lead_times"][role]}
        pool_lanes[pool].append(number)

    for s in range(suppliers):
        assignment = primary if s < primary_count else alternate
        role = "primary_supplier" if s < primary_count else "alternate_supplier"
        rank = 1 if s < primary_count else 2
        for r in range(warehouses):
            lane(s + 1, suppliers + r + 1, [sku for sku in warehouse_skus[r] if assignment.get(sku) == s],
                 role, rank, s + 1)
    for r in range(warehouses):
        available = set(warehouse_skus[r])
        for t in range(stores):
            if r == t % warehouses:
                role, rank = "local", 1
            elif r == (t % warehouses + 1) % warehouses:
                role, rank = "backup", 2
            else:
                continue
            lane(suppliers + r + 1, suppliers + warehouses + t + 1,
                 [sku for sku in store_skus[t] if sku in available], role, rank, suppliers + r + 1)
    weekday_caps = supplier_caps + [sum(m.values()) * capacities["warehouse_weekday_ratio"] for m in regional_means]
    weekend_caps = supplier_caps + [sum(m.values()) * capacities["warehouse_weekend_ratio"] for m in regional_means]
    for pool, lanes in pool_lanes.items():
        for label, start, end, days, daily in (
            ("weekday", "2026-01-05", "2026-01-10", 5, weekday_caps[pool - 1]),
            ("weekend", "2026-01-10", "2026-01-12", 2, weekend_caps[pool - 1]),
        ):
            constraint = f"pool_{pool}_{label}"
            tables["compiled_capacity_constraints.csv"].append([graph_id, constraint, pool, start, end, days * daily])
            tables["compiled_capacity_constraint_members.csv"].extend(
                [graph_id, constraint, "LANE", number, 1] for number in lanes
            )

    demand = {"family": "negative_binomial", "nonnegative_projection": "clamp_zero", "integer_projection": "round",
              "target_nodes": {f"retailer_{t}": {"per_sku": {
                  sku: {"mean": mu, "std": math.sqrt(mu + mu * mu / dispersion[sku])} for sku, mu in m.items()
              }} for t, m in enumerate(means)}}
    holding = {f"supplier_{s}": {"default": 0.0} for s in range(suppliers)}
    lost_sales, fixed_order, inventory = {}, {}, {}
    for prefix, groups, holding_key, days_key in (
        ("dc", regional_means, "dc_holding", "dc"), ("retailer", means, "store_holding", "store"),
    ):
        for i, m in enumerate(groups):
            node = f"{prefix}_{i}"
            holding[node] = {"default": 0.0, "per_sku": {sku: classes[class_by_sku[sku]][holding_key] for sku in m}}
            if prefix == "retailer":
                lost_sales[node] = {"default": 0.0, "per_sku": {
                    sku: classes[class_by_sku[sku]]["lost_sales"] for sku in m
                }}
            fixed_order[node] = recipe["economics"]["fixed_order"][days_key]
            inventory[node] = {sku: math.ceil(mu * recipe["initial_stock_days"][days_key]) for sku, mu in m.items()}
    objective = {"reward_mode": "negative_total_cost", "holding_cost": holding, "lost_sales_penalty": lost_sales,
                 "fixed_order_cost": fixed_order, "variable_order_cost": {"default_per_unit": 0.0},
                 "shipping_cost": {"default_per_unit": 0.0}}
    support = [day for pmf in recipe["lead_times"].values() for day in pmf]
    lead_time = {"mode": "stochastic", "family": "categorical", "bucket_semantics": "discrete_arrival_buckets",
                 "clamp_min": min(support), "clamp_max": max(support), "integer_projection": "round",
                 "sampling_scope": "edge_day",
                 "edge_groups": {"INBOUND": {"probabilities": recipe["lead_times"]["primary_supplier"]},
                                 "DELIVERY": {"probabilities": recipe["lead_times"]["local"]}},
                 "edge_overrides": lead_overrides}
    documents = {"demand": demand, "lead_time": lead_time, "objective": objective,
                 "initial_state": {"inventory": inventory},
                 "supplier": {"mode": "uncapacitated", "infinite_stock": True, "capacity_per_period": None}}
    documents["scenario"] = {"schema_version": 1, "compiled_graph": "graph",
                             **{name: f"{name}.yaml" for name in documents}}
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "graph").mkdir()
    for filename, rows in tables.items():
        with (output_dir / "graph" / filename).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(CSV_HEADERS[filename])
            writer.writerows(rows)
    for name, document in documents.items():
        (output_dir / f"{name}.yaml").write_text(yaml.safe_dump(document, sort_keys=False))
    summary = {
        "preset": preset, "seed": seed, "counts": counts, "nodes": suppliers + warehouses + stores,
        "lanes": len(tables["compiled_edges.csv"]), "eligible_actions": len(tables["compiled_edge_skus.csv"]),
        "single_source_skus": len(single), "dual_source_skus": len(dual),
        "store_assortment_range": [min(map(len, store_skus)), max(map(len, store_skus))],
        "warehouse_assortment_range": [min(map(len, warehouse_skus)), max(map(len, warehouse_skus))],
        "stocked_store_sku_pairs": sum(map(len, store_skus)), "expected_daily_demand": sum(network_means.values()),
        "demand_mean_ranges": {speed: [min(values), max(values)] for speed in speeds
                               if (values := [mu for m in means for sku, mu in m.items()
                                              if speed_by_sku[sku] == speed])},
        "supplier_daily_capacity": sum(supplier_caps),
        "warehouse_weekday_capacity": sum(weekday_caps[suppliers:]),
        "warehouse_weekend_capacity": sum(weekend_caps[suppliers:]),
        "digest": scenario_bundle_digest(output_dir),
    }
    # Authoring metadata is informational and is outside the semantic bundle digest.
    metadata = {"summary": summary, "recipe": recipe, "store_size_factors": sizes,
                "sku_speed": speed_by_sku, "sku_class": class_by_sku,
                "assortment": {"core": sorted(core), "regional": [sorted(s) for s in regional_sets],
                               "selective": sorted(selective)}}
    (output_dir / "authoring.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    parser.add_argument("--preset", default="development")
    parser.add_argument("--seed", type=int, help="Override the recipe generation seed")
    parser.add_argument("--output-dir", required=True, type=Path, help="New standalone bundle directory")
    args = parser.parse_args()
    prepare(args.recipe.resolve(), args.preset, args.output_dir.resolve(), args.seed)


if __name__ == "__main__":
    main()
