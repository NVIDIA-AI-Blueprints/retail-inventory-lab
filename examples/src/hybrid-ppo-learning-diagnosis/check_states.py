# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure distribution changes on identical saved observations and audit moments."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from continuation import tensor_hash
from inventory_lab.config import load_scenario_components
from policy import load_bundle
from simulation import write_json


@torch.no_grad()
def main() -> None:
    """Compare same-state gates, quantities and KL independently of state visitation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    batch = torch.load(args.trajectory, weights_only=True)
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root=args.frozen / "scenario", device="cpu"
    )
    source = load_bundle(args.frozen / "checkpoints/source", c)
    results = {}
    for label in ["source", "early", "low_early", "low_late", "high_late"]:
        hybrid = load_bundle(args.frozen / "checkpoints" / label, c)
        differences = []
        kls = []
        for dynamic in batch["dynamic"][::8]:
            x = source.projection.features(dynamic)
            z0, m0, s0 = source.actor(x)
            z1, m1, s1 = hybrid.actor(x)
            probability = z0.sigmoid()
            b0 = torch.distributions.Bernoulli(logits=z0.double())
            b1 = torch.distributions.Bernoulli(logits=z1.double())
            ones, zeros = torch.ones_like(z0), torch.zeros_like(z0)
            bernoulli_kl = probability.double() * (
                b0.log_prob(ones) - b1.log_prob(ones)
            ) + (1 - probability.double()) * (b0.log_prob(zeros) - b1.log_prob(zeros))
            kl = (
                bernoulli_kl
                + probability
                * torch.distributions.kl_divergence(
                    torch.distributions.Normal(m0.double(), s0.double()),
                    torch.distributions.Normal(m1.double(), s1.double()),
                )
            ).sum(-1)
            kls.append(kl.flatten())
            differences.append(
                torch.stack(
                    [
                        ((z0 >= 0) != (z1 >= 0)).float().mean((0, 1)),
                        ((z0 < 0) & (z1 >= 0)).float().mean((0, 1)),
                        (z1.sigmoid() - z0.sigmoid()).mean((0, 1)),
                        (m1 - m0).mean((0, 1)),
                        (
                            source.projection.q_scale[None, :, None]
                            * (m1.exp() - m0.exp())
                        ).mean((0, 1)),
                    ]
                )
            )
        kl = torch.cat(kls)
        saved = torch.load(
            args.frozen / "checkpoints" / label / "training-state.pt",
            weights_only=False,
            map_location="cpu",
        )
        for key, value in hybrid.actor.state_dict().items():
            torch.testing.assert_close(value, saved["actor"][key], rtol=0, atol=0)
        for key, value in source.actor.state_dict().items():
            if key.startswith("reference_") or key in ["prior", "scale", "alternate"]:
                torch.testing.assert_close(
                    value, hybrid.actor.state_dict()[key], rtol=0, atol=0
                )
        results[label] = {
            "same_state_columns": [
                "gate_flip_fraction",
                "gate_off_to_on_fraction",
                "gate_probability_delta",
                "log_median_delta",
                "physical_median_delta",
            ],
            "same_state": torch.stack(differences).mean(0).tolist(),
            "joint_kl": {
                "mean": float(kl.mean()),
                "p99": float(torch.quantile(kl, 0.99)),
                "p999": float(torch.quantile(kl, 0.999)),
                "max": float(kl.max()),
            },
            "actor_matches_training_state": True,
            "reference_buffers_match_source": True,
            "critic_hash": tensor_hash(saved["critic"]),
            "optimizer_steps": {
                name: sorted({float(s["step"]) for s in saved[name]["state"].values()})
                for name in ["actor_optimizer", "critic_optimizer"]
            },
            "updates": saved["updates"],
            "collector_day": saved["collector"]["day"],
        }
    write_json(args.output, results)


if __name__ == "__main__":
    main()
