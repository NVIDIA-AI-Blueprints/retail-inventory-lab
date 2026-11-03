# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a saved imitation policy with Inventory Lab metrics."""

import argparse
from pathlib import Path

from inventory_lab.config import DEFAULT_SCENARIO_ID, load_scenario_components

from common.evaluation import evaluate, read_protocol, sha256
from common.policy_bundle import (
    GatedPolicy,
    family,
    validate_policy_bundle_for_scenario,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO_ID)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="Optional custom catalog; defaults to packaged scenarios",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-envs", type=int, default=2)
    args = parser.parse_args()
    components = load_scenario_components(
        args.scenario, catalog_root=args.catalog, device=args.device
    )
    validate_policy_bundle_for_scenario(args.checkpoint, scenario_components=components)
    policy = GatedPolicy.from_checkpoint(args.checkpoint, device=args.device)
    evaluate(
        components=components,
        policy=policy,
        protocol=read_protocol(args.evaluation),
        output=args.output,
        device=args.device,
        num_envs=args.num_envs,
        identity={
            "family": family(policy.model),
            "checkpoint_sha256": sha256(args.checkpoint),
            "stochastic": False,
        },
        input_paths=(
            args.checkpoint,
            args.evaluation,
            Path("uv.lock"),
            Path("pyproject.toml"),
        ),
    )


if __name__ == "__main__":
    main()
