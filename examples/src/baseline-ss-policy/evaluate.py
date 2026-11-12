# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate and reload the retained baseline-ss-policy policy with native simulator KPIs."""

from pathlib import Path

from inventory_lab.config import BaselineSSPolicyConfig
from inventory_lab.policies import build_policy

from common.research_evaluation import load_components, parser, read_policy, run


def main() -> None:
    """Run a fresh evaluation without modifying historical evidence."""
    p = parser(__doc__)
    p.add_argument(
        "--policy",
        type=Path,
        default=Path(__file__).with_name("assets") / "policy.json",
    )

    args = p.parse_args()
    config = read_policy(args.policy)
    settings = config.get("parameters", config)
    components = load_components(args.device)
    policy = build_policy(
        BaselineSSPolicyConfig.model_validate(settings), components.graph
    )
    run(
        args,
        components,
        policy,
        slug="baseline-ss-policy",
        inputs=(args.policy,),
        settings=settings,
    )


if __name__ == "__main__":
    main()
