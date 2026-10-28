# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Audit and qualify saved evaluations without running or selecting a policy.

The service-repair contract uses 32 or 64 episodes, complete ordered CPU pairs,
60 warmup + 365 measurement days, and a separate final-125-day service window.
Native counters and trajectories remain authoritative. This module adds evidence
validation, fixed qualification thresholds, and paired uncertainty reporting.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from inventory_lab.config import load_scenario_components
from qualification import QualificationRule, ServiceWindow, qualify

from common.evaluation import read_protocol, sha256, write_json
from common.verify import compare, validate

IDENTITY_COLUMNS = [
    "episode_id",
    "seed",
    "master_seed",
    "rollout_seed",
    "randomness_contract_version",
    "randomness_scope",
    "rollout_group_seed",
    "rank",
    "world_size",
    "batch_row",
    "batch_cycle",
    "rollout_batch_size",
    "demand_seed",
    "actual_lead_time_seed",
]
# Two-sided 95% Student-t critical values for the registered 32/64 episode
# protocols and their 16/32 intact rollout groups. No extra runtime dependency.
T_CRITICAL_975 = {15: 2.131449545559323, 31: 2.0395134463964077, 63: 1.998340542520741}


def _read(path: Path) -> dict[str, Any]:
    """Read native heterogeneous JSON; validate consumed fields at their boundary."""
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected an evidence mapping: {path}")
    return value


@dataclass
class EvaluationEvidence:
    """Validated saved native evidence, with compact per-window diagnostics."""

    root: Path
    handoff: dict[str, Any]
    episodes: pd.DataFrame
    pair_means: dict[str, pd.DataFrame]
    aggregates: dict[str, tuple[float, float]]
    audit: dict[str, object]


def _window_evidence(
    root: Path, episodes: pd.DataFrame, node_indices: list[int], sku_ids: list[int]
) -> tuple[dict[str, pd.DataFrame], dict[str, tuple[float, float]], dict[str, object]]:
    """Reconcile demanded-pair tables with actual daily tensors in bounded chunks.

    Native export omits zero-demand episode/pairs. They are counted separately,
    never converted to zero fill; every declared pair must have observed demand.
    Qualification uses the saved episode-mean ratios, matching the public export.
    """
    handoff = _read(root / "handoff.json")
    trajectory = root / handoff["native_output"] / "trajectories"
    demand = torch.load(trajectory / "demand.pt", mmap=True, weights_only=True)
    lost = torch.load(trajectory / "lost_sales.pt", mmap=True, weights_only=True)
    expected_shape = (len(episodes), 425, len(node_indices), len(sku_ids))
    if tuple(demand.shape) != expected_shape or lost.shape != demand.shape:
        raise ValueError("Native demand/loss axes differ from scenario and protocol")
    frame = pd.read_parquet(root / "demanded_pair_windows.parquet")
    keys = ["episode_id", "node_idx", "sku_id"]
    if set(frame.window) != {"measurement", "late"}:
        raise ValueError("Missing or unexpected service window")
    if frame.duplicated(["window", *keys]).any():
        raise ValueError("Duplicate episode/pair/window records")
    expected = pd.MultiIndex.from_product(
        [episodes.episode_id, node_indices, sku_ids], names=keys
    )
    pair_axis = pd.MultiIndex.from_product([node_indices, sku_ids], names=keys[1:])
    pair_means, aggregates, diagnostics = {}, {}, {}
    for window, start in (("measurement", 60), ("late", 300)):
        demands, losses, service = [], [], []
        aggregate_fill, aggregate_service = [], []
        for offset in range(0, len(episodes), 2):
            daily_demand = demand[offset : offset + 2, start:]
            daily_loss = lost[offset : offset + 2, start:]
            if not bool(
                torch.isfinite(daily_demand).all()
                & torch.isfinite(daily_loss).all()
                & (daily_demand >= 0).all()
                & (daily_loss >= 0).all()
                & (daily_loss <= daily_demand).all()
            ):
                raise ValueError("Invalid native daily demand/loss")
            demands.append(daily_demand.sum(1).numpy().reshape(2, -1))
            losses.append(daily_loss.sum(1).numpy().reshape(2, -1))
            service.append(
                (1 - (daily_loss > 0).float().mean(1)).numpy().reshape(2, -1)
            )
            aggregate_fill.extend(
                (1 - daily_loss.sum((1, 2, 3)) / daily_demand.sum((1, 2, 3))).tolist()
            )
            aggregate_service.extend(
                (1 - (daily_loss > 0).float().mean((1, 2, 3))).tolist()
            )
        demand_totals = np.concatenate(demands).astype(np.float64).ravel()
        loss_totals = np.concatenate(losses).astype(np.float64).ravel()
        positive = demand_totals > 0
        part = frame.loc[frame.window == window].set_index(keys).sort_index()
        expected_present = expected[positive]
        if not part.index.equals(expected_present):
            raise ValueError(f"Demanded episode/pair coverage differs: {window}")
        columns = ["demand", "lost_sales", "fill_rate", "service_level"]
        if not np.isfinite(part[columns].to_numpy()).all():
            raise ValueError("Nonfinite pair statistics")
        np.testing.assert_allclose(
            part.demand, demand_totals[positive], rtol=2e-5, atol=1e-4
        )
        np.testing.assert_allclose(
            part.lost_sales, loss_totals[positive], rtol=2e-5, atol=1e-4
        )
        fill = 1 - loss_totals[positive] / demand_totals[positive]
        np.testing.assert_allclose(part.fill_rate, fill, rtol=0, atol=2e-6)
        np.testing.assert_allclose(
            part.service_level,
            np.concatenate(service).ravel()[positive],
            rtol=0,
            atol=2e-7,
        )
        if (
            not part.fill_rate.between(0, 1).all()
            or not part.service_level.between(0, 1).all()
        ):
            raise ValueError("Pair rates outside [0,1]")
        grouped = part.groupby(["node_idx", "sku_id"])[
            ["fill_rate", "service_level"]
        ].mean()
        if not grouped.index.equals(pair_axis):
            raise ValueError("Not every scenario retailer/SKU pair has observed demand")
        pair_means[window] = grouped
        if window == "measurement":
            np.testing.assert_allclose(
                aggregate_fill, episodes.fill_rate, rtol=0, atol=2e-6
            )
            np.testing.assert_allclose(
                aggregate_service, episodes.service_level, rtol=0, atol=2e-6
            )
            aggregates[window] = (
                float(episodes.fill_rate.mean()),
                float(episodes.service_level.mean()),
            )
        else:
            aggregates[window] = (
                float(np.mean(aggregate_fill)),
                float(np.mean(aggregate_service)),
            )
        diagnostics[window] = {
            "days": 425 - start,
            "pair_count": len(grouped),
            "demanded_episode_pairs": int(positive.sum()),
            "no_demand_episode_pairs": int((~positive).sum()),
            "zero_fill_episode_pairs": int((part.fill_rate == 0).sum()),
            "episode_pairs_below90pct_fill": int((part.fill_rate < 0.9).sum()),
            "minimum_episode_pair_fill": float(part.fill_rate.min()),
            "zero_mean_fill_pairs": int((grouped.fill_rate == 0).sum()),
            "mean_fill_pairs_below90pct": int((grouped.fill_rate < 0.9).sum()),
            "pair_mean_fill_quantiles": {
                str(q): float(grouped.fill_rate.quantile(q))
                for q in (0, 0.01, 0.05, 0.5, 0.95, 1)
            },
            "minimum_episode_aggregate_fill": float(min(aggregate_fill)),
            "minimum_episode_aggregate_service": float(min(aggregate_service)),
            "complete_pair_trajectory_reconciliation": True,
        }
    return pair_means, aggregates, diagnostics


def audit_evaluation(
    root: Path, evaluation: Path, scenario: str, catalog: Path
) -> EvaluationEvidence:
    """Audit one complete 32/64-episode native evaluation and all trajectory hashes."""
    protocol = read_protocol(evaluation)
    handoff = _read(root / "handoff.json")
    if protocol.num_episodes not in (32, 64) or (
        protocol.warmup_steps,
        protocol.measurement_steps,
    ) != (60, 365):
        raise ValueError(
            "Qualification audit requires the registered 32/64 episode, 60+365-day contract"
        )
    if handoff["protocol"] != protocol.model_dump(mode="json"):
        raise ValueError("Saved evaluation does not match the explicit protocol")
    if (
        handoff["runtime"] != {"device": "cpu", "num_envs": 2, "world_size": 1}
        or handoff["horizon"] != 425
    ):
        raise ValueError("Qualification audit requires CPU/world1/two-env/425 days")
    completion = _read(root / "completion.json")
    if (
        completion["exit_status"] != 0
        or completion["episodes"] != protocol.num_episodes
    ):
        raise ValueError("Evaluation is incomplete")
    native = root / handoff["native_output"]
    manifest = _read(native / "manifest.json")
    if manifest["config_snapshot"]["scenario"]["reference"]["id"] != scenario:
        raise ValueError("Evaluation scenario differs")
    components = load_scenario_components(scenario, catalog_root=catalog, device="cpu")
    nodes = components.graph.retailer_indices.tolist()
    skus = sorted(
        components.graph.sku_id_to_idx, key=components.graph.sku_id_to_idx.get
    )
    episodes = pd.read_parquet(native / "episodes.parquet")
    if (
        episodes.master_seed.tolist() != protocol.episode_seeds
        or episodes.episode_id.tolist() != list(range(protocol.num_episodes))
    ):
        raise ValueError("Episode labels/order are incomplete or changed")
    expected_batch_rows = [0, 1] * (protocol.num_episodes // 2)
    if (
        episodes.batch_row.tolist() != expected_batch_rows
        or not episodes.batch_cycle.eq(0).all()
        or not episodes.rollout_batch_size.eq(2).all()
        or not episodes.world_size.eq(1).all()
        or not episodes["rank"].eq(0).all()
        or not episodes.groupby("rollout_group_seed").size().eq(2).all()
        or not np.equal(
            episodes.rollout_group_seed.to_numpy()[::2],
            episodes.rollout_group_seed.to_numpy()[1::2],
        ).all()
    ):
        raise ValueError("Episodes are not complete consecutive ordered rollout pairs")
    counters = torch.load(root / "native_kpis.pt", weights_only=True)
    if [g["episode_seeds"] for g in counters] != [
        protocol.episode_seeds[i : i + 2] for i in range(0, protocol.num_episodes, 2)
    ]:
        raise ValueError("Native counter groups differ from ordered episode pairs")
    for name in (
        "total_cost",
        "fill_rate",
        "service_level",
        "holding_cost",
        "lost_sales_cost",
        "fixed_cost",
        "variable_cost",
        "shipping_cost",
    ):
        values = torch.cat([g["kpis"][name] for g in counters]).numpy()
        np.testing.assert_array_equal(values, episodes[name].to_numpy())
    if not np.isfinite(episodes.select_dtypes(include="number").to_numpy()).all():
        raise ValueError("Nonfinite native episode values")
    expected_trajectories = {
        "actions.pt",
        "costs.pt",
        "costs_by_node_sku.pt",
        "demand.pt",
        "inventory.pt",
        "inventory_after_arrivals.pt",
        "lead_times.pt",
        "lost_sales.pt",
        "realized_inbound_shipments_by_node_sku.pt",
    }
    if set(handoff["trajectory_sha256"]) != expected_trajectories:
        raise ValueError("The nine native trajectories are required")
    if handoff["execution_identity"] != manifest["execution_identity"] or handoff[
        "execution_identity"
    ] != _read(native / "execution_identity.json"):
        raise ValueError("Persisted execution identities disagree")
    actual_hashes = {}
    for name, expected_hash in handoff["trajectory_sha256"].items():
        actual_hashes[name] = sha256(native / "trajectories" / name)
        if actual_hashes[name] != expected_hash:
            raise ValueError(f"Saved native trajectory changed: {name}")
    validation = validate(root)
    pairs, aggregates, windows = _window_evidence(root, episodes, nodes, skus)
    metrics = _read(root / "metrics.json")
    summary = _read(native / "summary.json")["metrics"]
    native_metrics = {
        "mean_total_cost": summary["total_cost"]["mean"],
        "mean_fill_rate_percentage": summary["fill_rate"]["mean"] * 100,
        "mean_service_level_percentage": summary["service_level"]["mean"] * 100,
        "total_cost_std": summary["total_cost"]["std"],
        "cvar_95_total_cost": summary["cvar_95"]["value"],
    }
    if metrics != native_metrics or not all(math.isfinite(v) for v in metrics.values()):
        raise ValueError("Exported headline metrics differ from native summary")
    audit = {
        "root": str(root),
        "native_output": str(native),
        "validation": validation,
        "metrics": metrics,
        "windows": windows,
        "trajectory_sha256": actual_hashes,
        "protocol_sha256": sha256(evaluation),
        "handoff_sha256": sha256(root / "handoff.json"),
        "pair_axes": {"retailer_node_indices": nodes, "sku_ids_by_index": skus},
        "native_episode_cost_and_service_counters_exact": True,
        "ordered_two_environment_groups": True,
        "execution_identity": handoff["execution_identity"],
    }
    return EvaluationEvidence(root, handoff, episodes, pairs, aggregates, audit)


def _cost_intervals(
    reference: pd.DataFrame, candidate: pd.DataFrame
) -> dict[str, object]:
    """Return episode and intact-group Student-t intervals for paired cost differences."""
    delta = candidate.total_cost.to_numpy() - reference.total_cost.to_numpy()
    groups = pd.Series(delta).groupby(candidate.rollout_group_seed.to_numpy()).mean()
    mean = float(delta.mean())
    episode_sem = float(delta.std(ddof=1)) / math.sqrt(len(delta))
    group_sem = float(groups.std(ddof=1)) / math.sqrt(len(groups))
    episode_margin = T_CRITICAL_975[len(delta) - 1] * episode_sem
    group_margin = T_CRITICAL_975[len(groups) - 1] * group_sem
    return {
        "candidate_minus_reference_cost_mean": mean,
        "cost_reduction_fraction": float(
            1 - candidate.total_cost.mean() / reference.total_cost.mean()
        ),
        "episode_count": len(delta),
        "rollout_group_count": len(groups),
        "episode_student_t_95_ci": [mean - episode_margin, mean + episode_margin],
        "episode_normal_approx_95_ci": [
            mean - 1.96 * episode_sem,
            mean + 1.96 * episode_sem,
        ],
        "rollout_group_student_t_95_ci": [mean - group_margin, mean + group_margin],
        "student_t_degrees_of_freedom": [len(delta) - 1, len(groups) - 1],
        "savings_supported_both_intervals": mean + episode_margin < 0
        and mean + group_margin < 0,
    }


def compare_evaluations(
    reference: EvaluationEvidence,
    candidate: EvaluationEvidence,
    output: Path,
    rule: QualificationRule,
) -> dict[str, object]:
    """Verify actual paired streams, assess the fixed rule, and persist all pair deltas."""
    if reference.handoff["protocol"] != candidate.handoff["protocol"]:
        raise ValueError("Qualification does not permit partial reference prefixes")
    pd.testing.assert_frame_equal(
        reference.episodes[IDENTITY_COLUMNS], candidate.episodes[IDENTITY_COLUMNS]
    )
    pairing = compare(reference.root, candidate.root, identical=False)
    costs = _cost_intervals(reference.episodes, candidate.episodes)
    windows, tables, diagnostics = {}, [], {}
    for name in ("measurement", "late"):
        table = (
            reference.pair_means[name]
            .add_prefix("reference_")
            .join(candidate.pair_means[name].add_prefix("candidate_"), how="outer")
        )
        if table.isna().any().any():
            raise ValueError("Pair axes differ between policies")
        for metric in ("fill_rate", "service_level"):
            table[f"{metric}_delta_pp"] = 100 * (
                table[f"candidate_{metric}"] - table[f"reference_{metric}"]
            )
        ref_fill, ref_service = reference.aggregates[name]
        fill, service = candidate.aggregates[name]
        windows[name] = ServiceWindow(
            len(table),
            100 * (fill - ref_fill),
            100 * (service - ref_service),
            float(table.candidate_fill_rate.min()),
            float(table.fill_rate_delta_pp.min()),
            int(table.candidate_fill_rate.eq(0).sum()),
        )
        table["window"] = name
        tables.append(table.reset_index())
        diagnostics[name] = {
            "pairs_losing_more_than5pp": int((table.fill_rate_delta_pp < -5).sum()),
            "pairs_with_fill_decline": int((table.fill_rate_delta_pp < 0).sum()),
            "pairs_with_service_decline": int((table.service_level_delta_pp < 0).sum()),
            "worst_pair_service_delta_pp": float(table.service_level_delta_pp.min()),
            "worst_fill_pairs": table.nsmallest(5, "fill_rate_delta_pp")
            .reset_index()
            .to_dict("records"),
        }
    reduction = 1 - float(
        candidate.episodes.total_cost.mean() / reference.episodes.total_cost.mean()
    )
    result = {
        "reference": str(reference.root),
        "candidate": str(candidate.root),
        "paired_actual_streams": pairing,
        "cost": costs,
        "qualification": qualify(reduction, windows, rule),
        "pair_diagnostics": diagnostics,
        "qualification_reference_note": "The service-repair decision is authoritative only against native SS; parent/old-PPO comparisons are separate diagnostics.",
    }
    output.mkdir(parents=True, exist_ok=False)
    pd.concat(tables, ignore_index=True).to_csv(
        output / "paired-pair-windows.csv", index=False
    )
    write_json(output / "comparison.json", result)
    return result


def main() -> None:
    """Check one frozen candidate; never search or copy a replacement checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--catalog", type=Path, default=Path("configs/scenarios"))
    parser.add_argument(
        "--rule", choices=("historical", "service-repair"), required=True
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    reference = audit_evaluation(
        args.reference, args.evaluation, args.scenario, args.catalog
    )
    candidate = audit_evaluation(
        args.candidate, args.evaluation, args.scenario, args.catalog
    )
    result = compare_evaluations(reference, candidate, args.output, args.rule)
    write_json(args.output / "reference-audit.json", reference.audit)
    write_json(args.output / "candidate-audit.json", candidate.audit)
    print(json.dumps(result["qualification"]))
    if not result["qualification"]["qualified"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
