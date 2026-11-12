# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate Inventory Lab's native untuned (s,S) reference."""

import argparse
from pathlib import Path

import yaml
from inventory_lab.config import (
    DEFAULT_SCENARIO_ID,
    BaselineSSPolicyConfig,
    load_scenario_components,
)
from inventory_lab.policies import build_policy

from common.evaluation import evaluate, read_protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO_ID)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="Optional custom catalog; defaults to packaged scenarios",
    )
    parser.add_argument(
        "--policy", type=Path, default=Path("configs/policies/baseline_ss.yaml")
    )
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-envs", type=int, default=2)
    args = parser.parse_args()
    config = BaselineSSPolicyConfig.model_validate(
        yaml.safe_load(args.policy.read_text())
    )
    components = load_scenario_components(
        args.scenario, catalog_root=args.catalog, device=args.device
    )
    evaluate(
        components=components,
        policy=build_policy(config, components.graph),
        protocol=read_protocol(args.evaluation),
        output=args.output,
        identity={
            "family": "native_baseline_ss",
            "untuned": True,
            "config": config.model_dump(mode="json"),
        },
        device=args.device,
        num_envs=args.num_envs,
        input_paths=(
            args.policy,
            args.evaluation,
            Path("uv.lock"),
            Path("pyproject.toml"),
        ),
    )


if __name__ == "__main__":
    main()
