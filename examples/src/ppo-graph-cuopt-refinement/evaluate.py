# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reload the selected PPO cohort/refill controller and evaluate native KPIs."""

from pathlib import Path

import torch

from common.research_evaluation import load_components, parser, run
from policy import RLPolicy, validate_checkpoint


def main() -> None:
    """Evaluate historical selected weights or a newly saved continuation."""
    p = parser(__doc__)
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).with_name("assets") / "selected.pt",
    )
    args = p.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    validate_checkpoint(state)
    components = load_components(args.device)
    policy = RLPolicy(components.graph, state["config"]["parameters"], args.checkpoint)
    run(
        args,
        components,
        policy,
        slug="ppo-graph-cuopt-refinement",
        inputs=(args.checkpoint,),
    )


if __name__ == "__main__":
    main()
