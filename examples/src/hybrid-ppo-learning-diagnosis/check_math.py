# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent numerical oracles for the frozen PPO data path."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from inventory_lab.config import load_scenario_components
from policy import Actor, load_bundle
from simulation import Collector, write_json
from training import gae


def main() -> None:
    """Check hand returns, physical densities, indices and native state snapshots."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(946300001)
    r = torch.tensor([-1.0, -2.0, -3.0, -4.0])[:, None]
    v = torch.tensor([10.0, 20.0, 30.0, 40.0])[:, None]
    s = torch.tensor([20.0, 999.0, 40.0, 50.0])[:, None]
    t = torch.tensor([False, True, False, False])[:, None]
    adv, ret = gae(r, v, s, t)
    expected = torch.tensor([9 + 0.95 * -22, -22, 7 + 0.95 * 6, 6])[:, None]
    torch.testing.assert_close(adv, expected)
    torch.testing.assert_close(ret, expected + v)
    z = torch.tensor([-0.7, 0.2, 1.1, -2.0], dtype=torch.float64)
    mu = torch.tensor([0.3, -0.5, 0.2, 0.9], dtype=torch.float64)
    sd = torch.tensor([0.1, 0.2, 0.25, 0.15], dtype=torch.float64)
    scale = torch.tensor([2.0, 5.0, 7.0, 11.0], dtype=torch.float64)
    u = mu + sd * torch.tensor([-0.3, 0.5, 0.7, -1.0], dtype=torch.float64)
    g = torch.tensor([True, False, True, False])
    physical = scale * u.exp()
    oracle = (
        torch.distributions.Bernoulli(logits=z).log_prob(g.double())
        + torch.where(
            g,
            torch.distributions.LogNormal(mu + scale.log(), sd).log_prob(physical),
            0.0,
        )
    ).sum()
    lp = Actor.likelihood(g, u, z, mu, sd, scale)
    # BCE in subject explicitly casts labels to float32, so allow that precision.
    torch.testing.assert_close(lp, oracle, atol=2e-7, rtol=0)
    newz, newmu, newsd = z + 0.15, mu - 0.03, sd * 1.1
    analytic = (
        torch.distributions.kl_divergence(
            torch.distributions.Bernoulli(logits=z),
            torch.distributions.Bernoulli(logits=newz),
        )
        + z.sigmoid()
        * torch.distributions.kl_divergence(
            torch.distributions.LogNormal(mu + scale.log(), sd),
            torch.distributions.LogNormal(newmu + scale.log(), newsd),
        )
    ).sum()
    draws = 200000
    gates = torch.rand(draws, 4) < z.sigmoid()
    logs = mu + sd * torch.randn(draws, 4)
    sampled_kl = (
        Actor.likelihood(gates, logs, z.expand_as(logs), mu, sd, scale)
        - Actor.likelihood(gates, logs, newz.expand_as(logs), newmu, newsd, scale)
    ).mean()
    if abs(float(sampled_kl - analytic)) > 0.005:
        raise ValueError("Monte Carlo KL differs from distribution oracle")
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root=args.frozen / "scenario", device="cpu"
    )
    hybrid = load_bundle(args.frozen / "checkpoints/source", c)
    col = Collector(c, [946300010, 946300011], hash_streams=True)
    p = hybrid.projection
    requests = p.rule(col.state)
    dynamic = p.dynamic(col.state, requests)
    preserved = dynamic.clone()
    x = p.features(dynamic)
    idx = torch.randperm(2 * c.graph.num_skus)[:100]
    torch.testing.assert_close(
        x.reshape(-1, x.shape[-1])[idx],
        p.features(dynamic.reshape(-1, 24)[idx], idx % c.graph.num_skus),
        rtol=0,
        atol=0,
    )
    reward = col.advance(hybrid(col.state))
    torch.testing.assert_close(dynamic, preserved, rtol=0, atol=0)
    if torch.count_nonzero(reward):
        raise ValueError("Warmup reward not zero")
    loaded = load_bundle(args.frozen / "checkpoints/source", c)
    torch.testing.assert_close(loaded(col.state), hybrid(col.state), rtol=0, atol=0)
    # Exact same observable state assigned two finite objective phases: critic inputs alias.
    early_phase_features = p.features(p.dynamic(col.state, p.rule(col.state)))
    col.day = 424
    late_phase_features = p.features(p.dynamic(col.state, p.rule(col.state)))
    torch.testing.assert_close(
        early_phase_features, late_phase_features, rtol=0, atol=0
    )
    write_json(
        args.output,
        {
            "passed": True,
            "gae_hand_case": adv.flatten().tolist(),
            "density_oracle_error": float(lp - oracle),
            "analytic_kl": float(analytic),
            "sampled_kl_200000": float(sampled_kl),
            "state_snapshot_unchanged_after_native_step": True,
            "flattened_static_sku_indices_exact": True,
            "bundle_reload_actions_exact": True,
            "warmup_reward_zero": True,
            "critic_inputs_exclude_phase": True,
            "seed": 946300001,
            "native_steps": 1,
        },
    )


if __name__ == "__main__":
    main()
