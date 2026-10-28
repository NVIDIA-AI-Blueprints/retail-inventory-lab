# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only diagnosis of initialization and early PPO route movement."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from inventory_lab.config import load_scenario_components
from policy import Actor, FrozenSS, Hybrid, Projection, initial_state, load_thresholds
from simulation import write_json


def main() -> None:
    """Compare trained head rows and finite gate support without changing a policy."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--initialization", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    data = torch.load(args.bundle / "policy.pt", map_location="cpu", weights_only=True)
    projection = Projection(
        c, FrozenSS(c.graph, load_thresholds(args.bundle / "retailers.yaml"))
    )
    for key, value in projection.state_dict().items():
        torch.testing.assert_close(
            value,
            data["projection"][key],
            rtol=1e-6 if value.is_floating_point() else 0,
            atol=1e-6 if value.is_floating_point() else 0,
        )
    projection.load_state_dict(data["projection"])
    actor = Actor(projection.features_count)
    actor.load_state_dict(data["actor"])
    policy = Hybrid(projection, actor)
    initial = torch.load(args.initialization, map_location="cpu", weights_only=True)[
        "actor"
    ]
    final = policy.actor.state_dict()
    changes = {
        key: (final[key] - initial[key])
        .reshape(final[key].shape[0], -1)
        .abs()
        .sum(1)
        .tolist()
        for key in (
            "gates.weight",
            "quantities.weight",
            "gates.bias",
            "quantities.bias",
        )
    }
    state = initial_state(c, 2)
    p = policy.projection
    x = p.features(p.dynamic(state, p.rule(state)))
    with torch.no_grad():
        z, mu, sd = policy.actor(x)
    write_json(
        args.output,
        {
            "head_absolute_change": changes,
            "initial_state_gate_probability_min": z.sigmoid()
            .flatten(0, 1)
            .min(0)
            .values.tolist(),
            "initial_state_gate_probability_max": z.sigmoid()
            .flatten(0, 1)
            .max(0)
            .values.tolist(),
            "initial_state_gate_probability_mean": z.sigmoid().mean((0, 1)).tolist(),
            "sigma": sd.tolist(),
            "feature_min": float(x.min()),
            "feature_max": float(x.max()),
            "quantity_log_min": mu.flatten(0, 1).min(0).values.tolist(),
            "quantity_log_max": mu.flatten(0, 1).max(0).values.tolist(),
        },
    )


if __name__ == "__main__":
    main()
