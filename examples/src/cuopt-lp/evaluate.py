# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export/reload an LP policy, then run unchanged native evaluation."""

import argparse
import sys
from pathlib import Path

from config import LPConfig
from inventory_lab.config import DEFAULT_SCENARIO_ID, load_scenario_components

from common.evaluation import evaluate, read_protocol, sha256
from policy import RollingLPPolicy, export_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver-python", default=sys.executable)
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO_ID)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="Optional custom catalog; defaults to packaged scenarios",
    )
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--policy", type=Path)
    sources.add_argument("--bundle", type=Path)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    parser.add_argument("--num-envs", type=int, choices=[2], default=2)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    components = load_scenario_components(
        args.scenario, catalog_root=args.catalog, device=args.device
    )
    if args.policy:
        bundle = args.output.with_name(args.output.name + "-policy.json")
        bundle.parent.mkdir(parents=True, exist_ok=True)
        export_bundle(bundle, LPConfig.read(args.policy), components)
    else:
        bundle = args.bundle
    policy = RollingLPPolicy.load(bundle, components, args.solver_python)
    try:
        evaluate(
            components=components,
            policy=policy,
            protocol=read_protocol(args.evaluation),
            output=args.output,
            device=args.device,
            num_envs=args.num_envs,
            identity={
                "family": "cuopt_rolling_horizon_lp",
                "bundle_sha256": sha256(bundle),
                "config": policy.config.model_dump(),
            },
            input_paths=(
                bundle,
                args.evaluation,
                Path("uv.lock"),
                Path("pyproject.toml"),
            ),
        )
    finally:
        if args.output.exists():
            policy.save_diagnostics(args.output)
        policy.solver.close()


if __name__ == "__main__":
    main()
