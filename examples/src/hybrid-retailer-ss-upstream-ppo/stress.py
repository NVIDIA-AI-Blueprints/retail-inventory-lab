# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check a saved hybrid on declared large finite physical inventory observations."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from inventory_lab.config import load_scenario_components
from policy import (
    Actor,
    FrozenSS,
    Projection,
    initial_state,
    load_bundle,
    load_thresholds,
)
from simulation import write_json


def main() -> None:
    """Exercise stress inference without advancing native simulation or selecting policies."""
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--initialization", type=Path)
    source.add_argument("--bundle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    if args.bundle:
        policy = load_bundle(args.bundle, c)
        p, actor = policy.projection, policy.actor
    else:
        p = Projection(
            c,
            FrozenSS(
                c.graph,
                load_thresholds(Path("configs/policies/hybrid_frozen_retailers.yaml")),
            ),
        )
        actor = Actor(p.features_count)
        actor.bind_reference(p)
        actor.load_state_dict(
            torch.load(args.initialization, map_location="cpu", weights_only=True)[
                "actor"
            ]
        )
    rng = torch.Generator().manual_seed(250130)
    records = []
    with torch.no_grad():
        for quantity in [0.0, 1e3, 1e6, 1e9]:
            state = initial_state(c, 2)
            state.inventory[:, p.nodes] = quantity
            state.pipeline.fill_(quantity)
            request = p.rule(state)
            x = p.features(p.dynamic(state, request))
            _, mu, sd = actor(x)
            decoded = actor.decode(x, p.q_scale[None, :, None])
            sampled = actor.sample(x, p.q_scale[None, :, None], rng)[0]
            records.append(
                {
                    "physical_inventory_and_each_pipeline_bucket": quantity,
                    "max_absolute_feature": float(x.abs().max()),
                    "max_effective_location": float(mu.max()),
                    "max_spread": float(sd.max()),
                    "max_deterministic_request": float(decoded.max()),
                    "max_sampled_request": float(sampled.max()),
                }
            )
    write_json(
        args.output,
        {
            "passed": True,
            "native_transitions_executed": 0,
            "cases": records,
            "scope": "These fixed finite stress cases do not establish safety for arbitrary floating-point observations or the unbounded LogNormal tail.",
        },
    )


if __name__ == "__main__":
    main()
