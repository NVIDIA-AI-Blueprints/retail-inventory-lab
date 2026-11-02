# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a frozen PPO bundle, pristine imitation, or native baseline."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import torch
from artifacts import load_bundle, load_imitation, scenario_hashes, sha256, write_json
from evaluation import evaluate
from features import Projection
from inventory_lab.config import BaselineSSPolicyConfig, load_scenario_components
from inventory_lab.policies import build_policy

from common.evaluation import read_protocol


def main() -> None:
    """Run an explicit native evaluation protocol and retain complete provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy", choices=["bundle", "imitation", "baseline"], required=True
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--catalog", type=Path, default=Path("configs/scenarios"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    protocol = read_protocol(args.evaluation)
    if protocol.measurement_steps is None or protocol.episode_seeds is None:
        raise ValueError(
            "Explicit measurement days and ordered seed labels are required"
        )
    protocol.validate_for_execution(
        horizon=protocol.warmup_steps + protocol.measurement_steps, world_size=1
    )
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root=args.catalog, device=args.device
    )
    policy_hash = None
    if args.policy == "baseline":
        projection = Projection(components)
        policy = build_policy(
            BaselineSSPolicyConfig(kind="baseline_ss_policy"), components.graph
        )
    elif args.policy == "imitation":
        if args.checkpoint is None:
            raise ValueError(
                "Imitation requires --checkpoint pointing to the verified original bundle"
            )
        policy = load_imitation(args.checkpoint, components)
        projection = policy.projection
        policy_hash = sha256(args.checkpoint / "actor.pt")
    else:
        if args.checkpoint is None:
            raise ValueError("PPO requires --checkpoint pointing to a frozen bundle")
        projection, distribution, _ = load_bundle(args.checkpoint, components)
        policy_hash = sha256(args.checkpoint / "policy.pt")

        def policy(state):
            """Decode the frozen gate probabilities and conditional medians."""
            return projection.native(distribution.decode(projection(state)))

    started = time.perf_counter()
    summary = evaluate(
        components,
        projection,
        policy,
        protocol.episode_seeds,
        args.output,
        warmup=protocol.warmup_steps,
        measurement=protocol.measurement_steps,
    )
    write_json(
        args.output / "provenance.json",
        {
            "command": sys.argv,
            "policy": args.policy,
            "policy_sha256": policy_hash,
            "loader_source": str(Path(load_bundle.__code__.co_filename).resolve()),
            "evaluation_sha256": sha256(args.evaluation),
            "scenario_files": scenario_hashes(components),
            "torch": torch.__version__,
            "python": platform.python_version(),
            "inventory_lab": json.loads(
                importlib.metadata.distribution("inventory-lab").read_text(
                    "direct_url.json"
                )
            ),
            "device": args.device,
            "gpu_name": torch.cuda.get_device_name() if args.device == "cuda" else None,
            "elapsed_seconds": time.perf_counter() - started,
        },
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
