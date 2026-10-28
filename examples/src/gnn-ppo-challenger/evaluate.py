# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shard complete native evaluation groups across eight GPUs, preserving streams."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from bundle import GNNPolicy, from_checkpoint, load
from inventory_lab.config import (
    BaselineSSPolicyConfig,
    RuntimeConfig,
    load_scenario_components,
    resolve_launcher_runtime,
)
from inventory_lab.distributed import init_resolved_runtime
from inventory_lab.policies import build_policy
from reference.artifacts import load_bundle, sha256, write_json
from reference.evaluation import evaluate
from reference.features import Projection


def main() -> None:
    """Evaluate one registered partition; no quality metric feeds training gradients."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy",
        choices=["checkpoint", "gnn-bundle", "ppo-bundle", "baseline"],
        required=True,
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument(
        "--partition", choices=["development", "selection", "final"], required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.partition != "development":
        raise ValueError(
            "Selection/final require a frozen-lineage gate; this developer entry point currently permits development only"
        )
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = resolve_launcher_runtime(
        RuntimeConfig(device="cuda", num_envs=256, world_size=8)
    )
    info = init_resolved_runtime(runtime)
    if info.rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device=runtime.device
    )
    if args.policy == "checkpoint":
        policy = from_checkpoint(args.checkpoint, c)
        p = policy.projection
    elif args.policy == "gnn-bundle":
        policy = load(args.checkpoint, c)
        p = policy.projection
    elif args.policy == "ppo-bundle":
        p, d, _ = load_bundle(args.checkpoint, c)
        policy = GNNPolicy(p, d)
    else:
        p = Projection(c)
        config = BaselineSSPolicyConfig.model_validate(
            yaml.safe_load(Path("configs/policies/baseline_ss.yaml").read_text())
        )
        policy = build_policy(config, c.graph)
    groups = json.loads((args.registration / "groups.json").read_text())[args.partition]
    for group in groups[info.rank :: info.world_size]:
        evaluate(
            c, p, policy, group["labels"], args.output / f"group-{group['index']:03d}"
        )
    dist.barrier()
    if info.rank == 0:
        identity = (
            sha256(args.checkpoint / "policy.pt")
            if args.policy.endswith("bundle")
            else sha256(args.checkpoint)
            if args.checkpoint is not None
            else sha256(Path("configs/policies/baseline_ss.yaml"))
        )
        write_json(
            args.output / "complete.json",
            {
                "policy": args.policy,
                "policy_sha256": identity,
                "partition": args.partition,
                "group_size": 32,
                "groups": groups,
                "episodes": len(groups) * 32,
                "warmup_days": 180,
                "measurement_days": 365,
                "registration_sha256": sha256(args.registration / "groups.json"),
                "source": "Inventory Lab compute_episode_kpis and native records; development only",
            },
        )


if __name__ == "__main__":
    main()
