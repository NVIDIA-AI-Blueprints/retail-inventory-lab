# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Matched development contrasts; never used as confirmation or selection data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from inventory_lab.config import load_scenario_components
from policy import FixedGateActor, load_bundle
from repair import complete_returns
from simulation import Collector, evaluate, write_json


class SampledPolicy:
    """Independent quantity sampling with the same frozen deterministic gates."""

    def __init__(self, policy, seed):
        self.policy = policy
        self.rng = torch.Generator(device=policy.projection.static.device).manual_seed(
            seed
        )

    @torch.no_grad()
    def __call__(self, state):
        p = self.policy.projection
        req = p.rule(state)
        x = p.features(p.dynamic(state, req))
        q = self.policy.actor.sample(x, p.q_scale[None, :, None], self.rng)[0]
        return p.compose(req, q)


def compare(c, policy, labels, seeds, output):
    """Compare median deployment to independent action repeats on common exogenous streams."""
    result = {
        "deterministic": evaluate(c, policy, labels, output / "deterministic"),
        "sampled": [],
    }
    groups = json.loads((output / "deterministic/groups.json").read_text())
    for repeat, seed in enumerate(seeds):
        dest = output / f"sampled-{repeat}"
        result["sampled"].append(evaluate(c, SampledPolicy(policy, seed), labels, dest))
        assert json.loads((dest / "groups.json").read_text()) == groups
    write_json(output / "contrast.json", result)
    return result


@torch.no_grad()
def baseline_diagnostics(c, policy, critic, labels, seed, output):
    """Measure state-only baseline error on separate complete sampled trajectories."""
    col = Collector(c, labels, hash_streams=True)
    sampled = SampledPolicy(policy, seed)
    values, rewards = [], []
    for _ in range(425):
        p = policy.projection
        req = p.rule(col.state)
        values.append(critic(p.features(p.dynamic(col.state, req))))
        rewards.append(col.advance(sampled(col.state)))
    returns = complete_returns(torch.stack(rewards))
    baseline = torch.stack(values)
    write_json(
        output,
        {
            "labels": labels,
            "stream_hashes": col.hashes(),
            "phase_diagnostics_only": True,
            "time_features": False,
            "phases": [
                {
                    "days": [a, b],
                    "rmse": float(
                        (returns[a:b] - baseline[a:b]).square().mean().sqrt()
                    ),
                    "mean_return": float(returns[a:b].mean()),
                    "mean_baseline": float(baseline[a:b].mean()),
                }
                for a, b in [(0, 60), (60, 150), (150, 250), (250, 350), (350, 425)]
            ],
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    m = json.loads(args.manifest.read_text())
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cuda"
    )
    policy = load_bundle(args.bundle, c)
    if not isinstance(policy.actor, FixedGateActor):
        policy.actor = FixedGateActor.from_source(policy.actor, policy.projection)
    compare(
        c, policy, m["development_labels"], m["development_action_seeds"], args.output
    )


if __name__ == "__main__":
    main()
