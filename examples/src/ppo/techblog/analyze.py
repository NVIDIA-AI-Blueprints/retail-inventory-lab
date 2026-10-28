# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen matched-policy inference, original acceptance rules, and service diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from artifacts import (
    INITIAL_ACTOR_SHA256,
    UPLOADED_POLICY_SHA256,
    scenario_hashes,
    sha256,
    write_json,
)
from check import _equal
from inventory_lab.config import load_scenario_components
from inventory_lab.graph.types import CompiledGraph

BOOTSTRAP_SHA256 = "0ad625de73bdc8dfaa772ac406ade7ff4d57769cd84d37396e0774ec296226a1"
IMPORTED_SUBGROUPS_SHA256 = (
    "695e94716653396eff59994142c14c8f12921d7716cc7f9b48090205a06447b3"
)
METRIC_KEYS = [
    "mean_total_cost",
    "mean_fill_rate_percentage",
    "mean_service_level_percentage",
    "total_cost_std",
    "cvar_95_total_cost",
]


def _interval(values: torch.Tensor) -> dict[str, object]:
    """Return marginal percentile intervals over paired whole-trajectory resamples."""
    return {
        "two_sided_95": torch.quantile(
            values, torch.tensor([0.025, 0.975], dtype=values.dtype)
        ).tolist(),
        "one_sided_95_lower": float(torch.quantile(values, 0.05)),
        "one_sided_95_upper": float(torch.quantile(values, 0.95)),
    }


def _resample(
    kpis: dict[str, torch.Tensor], indices: torch.Tensor
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Compute the original mean, sample SD, and upper-50 cost tail statistics."""
    cost = kpis["total_cost"].double()
    fill = kpis["fill_rate"].double() * 100
    service = kpis["service_level"].double() * 100
    sampled = cost[indices]
    samples = {
        "cost": sampled.mean(1),
        "fill_pp": fill[indices].mean(1),
        "service_pp": service[indices].mean(1),
        "cost_std": sampled.std(1, correction=1),
        "cost_cvar95": sampled.topk(50, dim=1).values.mean(1),
    }
    points = {
        "cost": float(cost.mean()),
        "fill_pp": float(fill.mean()),
        "service_pp": float(service.mean()),
        "cost_std": float(cost.std(correction=1)),
        "cost_cvar95": float(cost.topk(50).values.mean()),
    }
    return samples, points


def _groups(
    graph: CompiledGraph,
) -> list[tuple[str, torch.Tensor, list[int], torch.Tensor]]:
    """Construct the original 27 overlapping SKU, store, region, and crossed groups."""
    classes = {
        name: torch.tensor(
            [
                index
                for key, index in graph.sku_id_to_idx.items()
                if (
                    "fast"
                    if (int(key) - 1) % 1000 < 200
                    else "medium"
                    if (int(key) - 1) % 1000 < 700
                    else "slow"
                )
                == name
            ]
        )
        for name in ["fast", "medium", "slow"]
    }
    all_skus = torch.arange(2000)
    stores = graph.retailer_indices.tolist()
    names = [graph.node_idx_to_name[index] for index in stores]
    groups = [
        (f"class:{name}", torch.arange(graph.num_nodes), list(range(4)), skus)
        for name, skus in classes.items()
    ]
    for index, node in enumerate(stores):
        groups.append(
            (f"store:{names[index]}", torch.tensor([node]), [index], all_skus)
        )
        for name, skus in classes.items():
            groups.append(
                (
                    f"store:{names[index]}/class:{name}",
                    torch.tensor([node]),
                    [index],
                    skus,
                )
            )
    for region, selected in [
        (
            "A",
            [
                index
                for index, name in enumerate(names)
                if name in ["retailer_0", "retailer_1"]
            ],
        ),
        (
            "B",
            [
                index
                for index, name in enumerate(names)
                if name in ["retailer_2", "retailer_3"]
            ],
        ),
    ]:
        dc = graph.node_name_to_idx["dc_0" if region == "A" else "dc_1"]
        nodes = torch.tensor([dc] + [stores[index] for index in selected])
        groups.append((f"region:{region}", nodes, selected, all_skus))
        for name, skus in classes.items():
            groups.append((f"region:{region}/class:{name}", nodes, selected, skus))
    return groups


def _pair_diagnostics(
    kpis: dict[str, torch.Tensor],
) -> tuple[dict[str, object], torch.Tensor]:
    """Summarize native pair fill with explicit demand coverage and episode zeros."""
    demand = kpis["cumulative_demand_by_node_sku"].double()
    fill = kpis["fill_rate_by_node_sku"].double() * 100
    demanded = demand > 0
    count = demanded.sum(0)
    valid = count > 0
    pair_mean = torch.where(demanded, fill, 0.0).sum(0) / count.clamp_min(1)
    return {
        "demanded_pair_count": int(valid.sum()),
        "demanded_episode_pair_count": int(demanded.sum()),
        "no_demand_episode_pair_count": int((~demanded).sum()),
        "zero_fill_episode_pairs": int(((fill <= 0) & demanded).sum()),
        "zero_mean_fill_pairs": int(((pair_mean <= 0) & valid).sum()),
        "pairs_below_90pct_mean_fill": int(((pair_mean < 90) & valid).sum()),
        "minimum_mean_pair_fill_percentage": float(pair_mean[valid].min()),
        "minimum_demanded_episode_pair_fill_percentage": float(fill[demanded].min()),
        "pair_mean_definition": "mean native episode pair fill over episodes with positive pair demand",
        "thresholds_are_descriptive_only": True,
    }, pair_mean


def main() -> None:
    """Analyze only a frozen selection and publish metrics from the new policy alone."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--bootstrap-indices", type=Path, required=True)
    parser.add_argument("--imported-subgroups", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    selection = json.loads(args.selection.read_text())
    if sha256(args.bootstrap_indices) != BOOTSTRAP_SHA256:
        raise ValueError("Bootstrap indices differ from the authoritative upload")
    bootstrap = torch.load(
        args.bootstrap_indices, weights_only=True, map_location="cpu"
    )
    indices = bootstrap["indices"]
    if indices.shape != (10000, 1000) or bootstrap["trajectory_seeds"] != list(
        range(80000, 81000)
    ):
        raise ValueError("Original trajectory pairing is required")
    names = ["new", "uploaded", "imitation", "baseline", "relocated"]
    summaries = {
        name: json.loads((args.evaluations / name / "summary.json").read_text())
        for name in names
    }
    streams = {
        name: json.loads((args.evaluations / name / "streams.json").read_text())
        for name in names
    }
    protocols = {
        name: json.loads((args.evaluations / name / "protocol.json").read_text())
        for name in names
    }
    provenance = {
        name: json.loads((args.evaluations / name / "provenance.json").read_text())
        for name in names
    }
    seeds = list(range(80000, 81000))
    expected_protocol = {
        "seeds": seeds,
        "groups": [seeds[start : start + 32] for start in range(0, 1000, 32)],
        "world_size": 1,
        "warmup": 180,
        "measurement": 365,
        "randomness_version": 4,
    }
    for key, value in expected_protocol.items():
        if protocols["new"].get(key) != value:
            raise ValueError(f"Final evaluation violates original protocol: {key}")
    context_keys = [
        "evaluation_sha256",
        "scenario_files",
        "torch",
        "python",
        "inventory_lab",
        "device",
        "gpu_name",
    ]
    for name in names:
        if protocols[name] != protocols["new"] or streams[name] != streams["new"]:
            raise ValueError(f"Unmatched actual evaluation streams/protocol: {name}")
        for key in context_keys:
            if provenance[name][key] != provenance["new"][key]:
                raise ValueError(f"Unmatched evaluation context: {name}/{key}")
        if summaries[name]["count"] != 1000:
            raise ValueError(f"Incomplete evaluation: {name}")
    if provenance["uploaded"]["policy_sha256"] != UPLOADED_POLICY_SHA256:
        raise ValueError("Uploaded comparator differs from the authoritative policy")
    if provenance["imitation"]["policy_sha256"] != INITIAL_ACTOR_SHA256:
        raise ValueError("Imitation comparator differs from original initialization")
    if provenance["baseline"]["policy"] != "baseline":
        raise ValueError("Baseline comparator did not use the native baseline")
    if provenance["new"]["policy_sha256"] != selection["policy_sha256"]:
        raise ValueError("Evaluation did not use the frozen development winner")
    if provenance["relocated"]["policy_sha256"] != selection["policy_sha256"]:
        raise ValueError("Relocated evaluation used different policy bytes")
    if "relocated-policy" not in provenance["relocated"].get("loader_source", ""):
        raise ValueError("Relocated replay did not load the relocated source")
    data = {
        name: torch.load(
            args.evaluations / name / "details.pt",
            map_location="cpu",
            weights_only=True,
        )
        for name in names
    }
    for name in names:
        if data[name]["seeds"] != list(range(80000, 81000)):
            raise ValueError(f"Wrong trajectory label order: {name}")
        torch.testing.assert_close(
            data[name]["costs_by_node_sku"].sum((1, 2, 3)),
            data[name]["kpis"]["total_cost"].double(),
            rtol=2e-6,
            atol=0.001,
        )
    exact_tensors = _equal(
        data["new"], data["relocated"], "relocated.full_1000_details"
    )
    _equal(
        json.loads((args.evaluations / "new/episodes.json").read_text()),
        json.loads((args.evaluations / "relocated/episodes.json").read_text()),
        "relocated.full_1000_rows",
    )
    write_json(
        args.output / "relocated-reload.json",
        {
            "passed": True,
            "native_rows_exact": 1000,
            "exact_tensors": exact_tensors,
            "actual_streams_exact": True,
            "policy_sha256": selection["policy_sha256"],
            "loader_source": provenance["relocated"]["loader_source"],
        },
    )
    del data["relocated"]
    samples = {}
    points = {}
    for name in ["new", "imitation", "baseline"]:
        samples[name], points[name] = _resample(data[name]["kpis"], indices)
    comparisons = {}
    for baseline in ["imitation", "baseline"]:
        result = {}
        for key in samples["new"]:
            result[key] = {
                "point_difference": points["new"][key] - points[baseline][key],
                **_interval(samples["new"][key] - samples[baseline][key]),
            }
        relative = (samples["new"]["cost"] - samples[baseline]["cost"]) / samples[
            baseline
        ]["cost"]
        result["relative_mean_cost_change"] = {
            "point_difference": points["new"]["cost"] / points[baseline]["cost"] - 1,
            **_interval(relative),
        }
        comparisons[baseline] = result
    criteria = {
        "cost_vs_imitation_upper_le_minus_1pct": comparisons["imitation"][
            "relative_mean_cost_change"
        ]["one_sided_95_upper"]
        <= -0.01,
        "cost_vs_baseline_upper_le_zero": comparisons["baseline"][
            "relative_mean_cost_change"
        ]["one_sided_95_upper"]
        <= 0,
    }
    for baseline in ["imitation", "baseline"]:
        for metric in ["fill_pp", "service_pp"]:
            criteria[f"{metric}_vs_{baseline}_lower_ge_minus_0.1pp"] = (
                comparisons[baseline][metric]["one_sided_95_lower"] >= -0.1
            )
    write_json(args.output / "paired-intervals.json", comparisons)
    write_json(
        args.output / "criteria.json",
        {
            "criteria": criteria,
            "all_primary_criteria_pass": all(criteria.values()),
            "bootstrap_resamples": 10000,
            "bootstrap_indices_sha256": BOOTSTRAP_SHA256,
            "sampling_unit": "whole paired trajectory",
            "interval_scope": "marginal; no joint or familywise confidence claim",
            "fallback_unsuitable": selection["fallback_unsuitable"],
        },
    )
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    if scenario_hashes(components) != provenance["new"]["scenario_files"]:
        raise ValueError("Subgroup analysis scenario differs from evaluation inputs")
    groups = []
    specifications = _groups(components.graph)
    subgroup_values = {name: {} for name in data}
    for label, nodes, stores, skus in specifications:
        item = {
            "group": label,
            "sku_count": len(skus),
            "store_count": len(stores),
            "policies": {},
            "paired_differences": {},
        }
        group_values = {}
        for name in ["new", "uploaded", "imitation", "baseline"]:
            kpis = data[name]["kpis"]
            demand = (
                kpis["cumulative_demand_by_node_sku"][:, stores][:, :, skus]
                .double()
                .sum((1, 2))
            )
            lost = (
                kpis["cumulative_lost_sales_by_node_sku"][:, stores][:, :, skus]
                .double()
                .sum((1, 2))
            )
            fill = torch.where(demand > 0, 100 * (1 - lost / demand), 100.0)
            stockout = (
                (
                    kpis["stockout_rate_by_node_sku"][:, stores][:, :, skus].double()
                    * 365
                )
                .round()
                .sum((1, 2))
            )
            service = 100 * (1 - stockout / (len(stores) * len(skus) * 365))
            cost = data[name]["costs_by_node_sku"][:, nodes][:, :, skus].sum((1, 2, 3))
            group_values[name] = torch.stack([cost, fill, service], 1)
            subgroup_values[name][label] = group_values[name]
            item["policies"][name] = {
                "mean_cost": float(cost.mean()),
                "mean_fill_percentage": float(fill.mean()),
                "pooled_fill_percentage": float(100 * (1 - lost.sum() / demand.sum())),
                "mean_service_percentage": float(service.mean()),
                "mean_lost_units": float(lost.mean()),
            }
        for baseline in ["imitation", "baseline"]:
            delta = group_values["new"] - group_values[baseline]
            item["paired_differences"][baseline] = {
                metric: {
                    "point_difference": float(delta[:, column].mean()),
                    **_interval(delta[:, column][indices].mean(1)),
                }
                for column, metric in enumerate(["cost", "fill_pp", "service_pp"])
            }
            item["paired_differences"][baseline]["descriptive_preservation_flag"] = all(
                float(delta[:, column].mean()) >= -0.5 for column in [1, 2]
            )
        groups.append(item)
    write_json(
        args.output / "subgroups.json",
        {
            "groups": groups,
            "scope": "27 overlapping descriptive groups; marginal intervals without multiplicity adjustment",
        },
    )
    torch.save(subgroup_values, args.output / "subgroup-trajectory-values.pt")
    if args.imported_subgroups is not None:
        if sha256(args.imported_subgroups) != IMPORTED_SUBGROUPS_SHA256:
            raise ValueError("Imported subgroup evidence differs from the upload")
        imported = torch.load(
            args.imported_subgroups, map_location="cpu", weights_only=True
        )
        replay = {}
        tolerance = torch.tensor([1e-5, 1e-10, 1e-10], dtype=torch.float64)
        for current, original in [
            ("uploaded", "ppo"),
            ("imitation", "imitation"),
            ("baseline", "dynamicss"),
        ]:
            if subgroup_values[current].keys() != imported[original].keys():
                raise ValueError(f"Imported subgroup definitions differ: {original}")
            replay[current] = {}
            for label, values in subgroup_values[current].items():
                reference = imported[original][label]
                if reference.shape != (1000, 3) or not torch.isfinite(reference).all():
                    raise ValueError(f"Invalid imported subgroup: {original}/{label}")
                delta = (values - reference).abs()
                replay[current][label] = {
                    "exact_values": torch.equal(values, reference),
                    "max_absolute_error_cost_fill_service": delta.max(
                        0
                    ).values.tolist(),
                    "within_float64_reduction_tolerance": bool(
                        (delta <= tolerance).all()
                    ),
                }
        write_json(
            args.output / "imported-subgroup-replay.json",
            {
                "source_sha256": IMPORTED_SUBGROUPS_SHA256,
                "trajectories_per_group": 1000,
                "groups_per_policy": 27,
                "absolute_tolerance_cost_fill_service": tolerance.tolist(),
                "reason_for_tolerance": "Original GPU and current CPU float64 attribution reductions may differ in summation order.",
                "policies": replay,
            },
        )
    pairs = {}
    pair_means = {}
    for name in ["new", "uploaded", "imitation", "baseline"]:
        pairs[name], pair_means[name] = _pair_diagnostics(data[name]["kpis"])
    for baseline in ["imitation", "baseline", "uploaded"]:
        delta = pair_means["new"] - pair_means[baseline]
        pairs["new"][f"vs_{baseline}"] = {
            "minimum_pair_fill_delta_pp": float(delta.min()),
            "pairs_losing_over_5pp": int((delta < -5).sum()),
            "pairs_losing_over_0.5pp": int((delta < -0.5).sum()),
        }
    write_json(args.output / "pair-service.json", pairs)
    torch.save(pair_means, args.output / "pair-mean-fill.pt")
    diagnostics = {}
    for name in data:
        routes = data[name]["route_stats"]
        stock = data[name]["average_sku_onhand_pipeline"]
        diagnostics[name] = {
            "route_requested_units": routes[:, :, :, 0].sum((0, 1)).tolist(),
            "route_realized_units": routes[:, :, :, 1].sum((0, 1)).tolist(),
            "route_positive_request_counts": routes[:, :, :, 2].sum((0, 1)).tolist(),
            "route_constraint_gap_counts": routes[:, :, :, 3].sum((0, 1)).tolist(),
            "alternate_requested_units": float(routes[:, :, 1::2, 0].sum()),
            "alternate_realized_units": float(routes[:, :, 1::2, 1].sum()),
            "mean_onhand_units": float(stock[:, :, 0].sum(1).mean()),
            "mean_pipeline_units": float(stock[:, :, 1].sum(1).mean()),
            "by_class": {
                label.split(":")[1]: {
                    "route_requested_units": routes[:, skus, :, 0].sum((0, 1)).tolist(),
                    "route_realized_units": routes[:, skus, :, 1].sum((0, 1)).tolist(),
                    "route_positive_request_counts": routes[:, skus, :, 2]
                    .sum((0, 1))
                    .tolist(),
                    "route_constraint_gap_counts": routes[:, skus, :, 3]
                    .sum((0, 1))
                    .tolist(),
                    "native_cost_by_destination_and_component": data[name][
                        "costs_by_node_sku"
                    ][:, :, skus]
                    .sum((0, 2))
                    .tolist(),
                }
                for label, _, _, skus in specifications
                if label.startswith("class:")
            },
        }
    write_json(args.output / "behavior.json", diagnostics)
    targets = {
        "mean_total_cost": 15873802.263,
        "mean_fill_rate_percentage": 99.09737191200256,
        "mean_service_level_percentage": 98.78854553699493,
        "total_cost_std": 76263.64596306301,
        "cvar_95_total_cost": 16036308.26,
    }
    write_json(
        args.output / "techblog-gaps.json",
        {
            name: {
                key: {
                    "measured": summaries[name][key],
                    "imported_target": target,
                    "difference": summaries[name][key] - target,
                }
                for key, target in targets.items()
            }
            for name in ["uploaded", "new"]
        },
    )
    write_json(
        args.output / "final-metrics.json",
        {key: summaries["new"][key] for key in METRIC_KEYS},
    )
    write_json(
        args.output / "metric-provenance.json",
        {
            "policy_sha256": selection["policy_sha256"],
            "source": "new frozen learner only",
            "evaluation": str(args.evaluations / "new"),
            "trajectories": 1000,
            "initial_actor_sha256": "d29abf52056f27ef70848058ef7b75427ccd986e394284ef462f718d3a7a4801",
            "imported_metrics_used_as_new_metrics": False,
        },
    )


if __name__ == "__main__":
    main()
