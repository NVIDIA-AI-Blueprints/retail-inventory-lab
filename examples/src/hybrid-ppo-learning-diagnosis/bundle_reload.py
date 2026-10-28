# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone relocated-bundle evaluation using only public Inventory Lab APIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from inventory_lab.config import (
    EvaluationProtocol,
    RuntimeConfig,
    load_scenario_components,
)
from inventory_lab.evaluation import run_scenario_evaluation
from policy import load_bundle


def main() -> None:
    """Reload from this directory without importing training or repository helpers."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root=args.catalog, device=args.device
    )
    bundle = Path(__file__).parent
    policy = load_bundle(bundle, c)
    protocol = EvaluationProtocol.model_validate(
        yaml.safe_load(args.protocol.read_text())
    )
    result = run_scenario_evaluation(
        scenario_components=c,
        policy=policy,
        runtime=RuntimeConfig(device=args.device, num_envs=2, world_size=1),
        evaluation_protocol=protocol,
        horizon=protocol.warmup_steps + protocol.measurement_steps,
        store_trajectories=False,
        retain_rollout_results=False,
        include_node_sku_records=False,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(result.summary, indent=2))
    (args.output / "episodes.json").write_text(
        json.dumps(result.episode_records, indent=2)
    )
    (args.output / "provenance.json").write_text(
        json.dumps(
            {
                "bundle": str(bundle),
                "loader": str(Path(__file__).resolve()),
                "catalog": str(args.catalog),
                "device": args.device,
                "training_imports": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
