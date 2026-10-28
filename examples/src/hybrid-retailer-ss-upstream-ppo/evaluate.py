# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate reloadable heuristic or hybrid policies with native canonical checks."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import torch
from inventory_lab.config import RuntimeConfig, load_scenario_components
from inventory_lab.evaluation import run_scenario_evaluation
from inventory_lab.policies import BaselineSSPolicy
from policy import FrozenSS, load_bundle, load_thresholds
from simulation import evaluate, write_json

from common.evaluation import read_protocol


def main() -> None:
    """Run compact paired evidence, optionally verify canonical native aggregates."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--parent-source", type=Path)
    parser.add_argument("--parent-policy", type=Path)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--canonical", action="store_true")
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device=args.device
    )
    if args.parent_source:
        if args.parent_policy is None:
            raise ValueError("Exact parent source requires its frozen YAML bundle")
        spec = importlib.util.spec_from_file_location(
            "frozen_parent_policy", args.parent_source
        )
        if spec is None or spec.loader is None:
            raise ValueError("Cannot load frozen parent policy source")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        policy = module.load_policy(args.parent_policy, c.graph)
    elif args.bundle:
        policy = load_bundle(args.bundle, c)
    elif args.policy:
        policy = FrozenSS(c.graph, load_thresholds(args.policy))
    else:
        policy = BaselineSSPolicy(c.graph)
    protocol = read_protocol(args.protocol)
    metrics = evaluate(
        c,
        policy,
        list(protocol.episode_seeds),
        args.output,
        days=protocol.warmup_steps + protocol.measurement_steps,
        warmup=protocol.warmup_steps,
        diagnostics=args.diagnostics,
    )
    if args.canonical:
        result = run_scenario_evaluation(
            scenario_components=c,
            policy=policy,
            runtime=RuntimeConfig(device=args.device, num_envs=2, world_size=1),
            evaluation_protocol=protocol,
            horizon=protocol.warmup_steps + protocol.measurement_steps,
            store_trajectories=False,
            retain_rollout_results=True,
            include_node_sku_records=False,
        )
        summary = result.summary
        canonical = {
            "mean_total_cost": summary["total_cost"]["mean"],
            "mean_fill_rate_percentage": summary["fill_rate"]["mean"] * 100,
            "mean_service_level_percentage": summary["service_level"]["mean"] * 100,
            "total_cost_std": summary["total_cost"]["std"],
            "cvar_95_total_cost": summary["cvar_95"]["value"],
        }
        for key in canonical:
            if abs(canonical[key] - metrics[key]) > 1e-7:
                raise ValueError(
                    f"Canonical native mismatch {key}: {canonical[key]} vs {metrics[key]}"
                )
        rows = json.loads((args.output / "episodes.json").read_text())
        for row, native in zip(rows, result.episode_records, strict=True):
            if row["total_cost"] != native["total_cost"]:
                raise ValueError("Native episode mismatch")
        write_json(args.output / "canonical-metrics.json", canonical)
        write_json(args.output / "canonical-episodes.json", result.episode_records)
        write_json(args.output / "canonical-summary.json", summary)
        torch.save(
            [r.batched_kpis for r in result.rollout_results],
            args.output / "canonical-native-kpis.pt",
        )
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
