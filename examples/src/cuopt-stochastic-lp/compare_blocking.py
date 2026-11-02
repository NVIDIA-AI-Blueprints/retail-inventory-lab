# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare numerical root variants with an isolated authoritative native step."""

import argparse
import copy
import hashlib
from pathlib import Path

import numpy as np
import torch
from benchmark import _restore, _write
from inventory_lab.config import load_scenario_components
from inventory_lab.sim.transition import step


def main() -> None:
    """Report root, realized activation and cost differences without rollout claims."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-root", required=True, type=Path)
    parser.add_argument("--blocked-root", required=True, type=Path)
    parser.add_argument("--states", required=True, type=Path)
    parser.add_argument("--day", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    snapshot = torch.load(args.states, weights_only=True)[args.day]
    initial = _restore(snapshot, components)
    roots = {"joint": np.load(args.joint_root), "blocked": np.load(args.blocked_root)}
    states, records = {}, {}
    for name, root in roots.items():
        state = copy.deepcopy(initial)
        action = torch.from_numpy(root).repeat(2, 1)
        step(
            state,
            action,
            components.graph,
            components.demand_sampler,
            components.lead_time_module,
            episode_length=425,
            cost_module=components.cost_module,
            generator=torch.Generator().manual_seed(7394990),
        )
        states[name] = state
        records[name] = {
            "root_sha256": hashlib.sha256(root.tobytes()).hexdigest(),
            "positive_requested_lines": int((root > 0).sum()),
            "positive_realized_lines_environment_zero": int(
                (state.realized_shipments[0] > 0).sum()
            ),
            "native_costs_environment_zero": dict(
                zip(
                    [
                        "holding",
                        "lost_sales",
                        "fixed_order",
                        "variable_order",
                        "shipping",
                    ],
                    state.costs[0].tolist(),
                    strict=True,
                )
            ),
        }
    assert torch.equal(states["joint"].demand, states["blocked"].demand)
    difference = roots["blocked"] - roots["joint"]
    _write(
        args.output,
        {
            "scope": "One isolated native step at a saved causal development state; not an evaluator episode or a final metric",
            "day": args.day,
            "native_draw_seed": 7394990,
            "same_realized_demand": True,
            "records": records,
            "maximum_absolute_root_difference": float(np.abs(difference).max()),
            "root_l1_difference": float(np.abs(difference).sum()),
            "different_positive_line_flags": int(
                np.count_nonzero((roots["joint"] > 0) != (roots["blocked"] > 0))
            ),
            "native_cost_delta_environment_zero": (
                states["blocked"].costs[0] - states["joint"].costs[0]
            ).tolist(),
            "deployment_approved": False,
        },
    )


if __name__ == "__main__":
    main()
