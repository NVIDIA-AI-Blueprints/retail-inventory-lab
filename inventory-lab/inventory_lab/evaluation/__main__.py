# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command-line entrypoint for explicit portable policy evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from inventory_lab.evaluation.portable import evaluate_policy_bundle


def main(argv: list[str] | None = None) -> int:
    """Run the native evaluator and report a concise failure on stderr."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--policy-seed", type=int, default=0)
    parser.add_argument("--request-id")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Containment root for linked policy code/assets (default: current directory)",
    )
    arguments = parser.parse_args(argv)
    try:
        evaluate_policy_bundle(
            bundle_directory=arguments.bundle,
            scenario=arguments.scenario,
            catalog_root=arguments.catalog,
            protocol_path=arguments.protocol,
            horizon=arguments.horizon,
            output_directory=arguments.output,
            device=arguments.device,
            num_envs=arguments.num_envs,
            policy_seed=arguments.policy_seed,
            request_id=arguments.request_id,
            project_root=arguments.project_root,
        )
    except Exception as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 1
    print(arguments.output / "evaluation.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
