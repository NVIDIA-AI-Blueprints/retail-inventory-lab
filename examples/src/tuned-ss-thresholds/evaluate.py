# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate and reload the retained tuned-ss-thresholds policy with native simulator KPIs."""

from pathlib import Path

from common.research_evaluation import load_components, parser, read_policy, run
from common.tuned_ss_policy import TunedSSPolicy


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
    policy = TunedSSPolicy(components.graph, settings)
    run(
        args,
        components,
        policy,
        slug="tuned-ss-thresholds",
        inputs=(args.policy,),
        settings=settings,
    )


if __name__ == "__main__":
    main()
