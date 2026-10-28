# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent full-return calibration and policy-gradient direction diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from inventory_lab.config import load_scenario_components
from policy import load_bundle
from simulation import write_json
from training import gae


def main() -> None:
    """Compare phase-corrected values and actor gradients on independent trajectories."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train = torch.load(args.training, weights_only=True)
    cal = torch.load(args.calibration, weights_only=True)
    offset = (cal["mc"] - cal["value"]).mean(1, keepdim=True)
    offset_next = torch.cat([offset[1:], torch.zeros_like(offset[:1])])
    original, _ = gae(
        train["reward"][:128],
        train["value"][:128],
        train["successor"][:128],
        train["terminal"][:128],
    )
    corrected, _ = gae(
        train["reward"][:128],
        train["value"][:128] + offset[:128],
        train["successor"][:128] + offset_next[:128],
        train["terminal"][:128],
    )
    monte_carlo = train["mc"][:128] - train["value"][:128] - offset[:128]
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root=args.frozen / "scenario", device="cpu"
    )
    hybrid = load_bundle(args.frozen / "checkpoints/source", c)
    p, actor = hybrid.projection, hybrid.actor
    parameters = [param for param in actor.parameters() if param.requires_grad]
    gradients = {}
    route_gradients = {}
    count = original.numel()
    for name, advantage in [
        ("original", original),
        ("phase_corrected", corrected),
        ("monte_carlo", monte_carlo),
    ]:
        actor.zero_grad(set_to_none=True)
        for start in range(0, count, 8192):
            idx = torch.arange(start, min(start + 8192, count))
            sku = idx % c.graph.num_skus
            x = p.features(train["dynamic"][:128].reshape(-1, 24)[idx], sku)
            z, mu, sd = actor(x, sku)
            lp = actor.likelihood(
                train["gate"][:128].reshape(-1, 4)[idx],
                train["u"][:128].reshape(-1, 4)[idx],
                z,
                mu,
                sd,
                p.q_scale[sku, None],
            )
            loss = -(lp * advantage.flatten()[idx]).sum() / count
            loss.backward()
        gradients[name] = torch.cat(
            [param.grad.flatten().clone() for param in parameters]
        )
        route_gradients[name] = {
            "gate_bias_loss_gradient": actor.gates.bias.grad.tolist(),
            "quantity_bias_loss_gradient": actor.quantities.bias.grad.tolist(),
        }
    gradient_report = {}
    for name, gradient in gradients.items():
        gradient_report[name] = {
            "norm": float(gradient.norm()),
            "cosine_to_mc": float(
                torch.nn.functional.cosine_similarity(
                    gradient, gradients["monte_carlo"], dim=0
                )
            ),
            "dot_with_mc": float(gradient @ gradients["monte_carlo"]),
            **route_gradients[name],
        }
    phase_report = {}
    for lo, hi in [(0, 60), (60, 128), (128, 256), (256, 384), (384, 425)]:
        raw = train["value"][lo:hi] - train["mc"][lo:hi]
        calibrated = raw + offset[lo:hi]
        phase_report[f"{lo}:{hi}"] = {
            "original_rmse": float(raw.square().mean().sqrt()),
            "phase_corrected_rmse": float(calibrated.square().mean().sqrt()),
            "original_bias": float(raw.mean()),
            "phase_corrected_bias": float(calibrated.mean()),
        }
    scale = -cal["mc"][60].mean(0)
    order = scale.argsort()
    sku_report = []
    for bucket in order.chunk(5):
        sku_report.append(
            {
                "skus": bucket.tolist(),
                "cost_per_sku_scaled": float(scale[bucket].mean()),
                "original_value_rmse": float(
                    (train["value"][:, :, bucket] - train["mc"][:, :, bucket])
                    .square()
                    .mean()
                    .sqrt()
                ),
                "corrected_value_rmse": float(
                    (
                        train["value"][:, :, bucket]
                        + offset[:, :, bucket]
                        - train["mc"][:, :, bucket]
                    )
                    .square()
                    .mean()
                    .sqrt()
                ),
            }
        )
    write_json(
        args.output,
        {
            "phases": phase_report,
            "cost_quintiles": sku_report,
            "gradients": gradient_report,
            "original_vs_corrected_gradient_cosine": float(
                torch.nn.functional.cosine_similarity(
                    gradients["original"], gradients["phase_corrected"], dim=0
                )
            ),
            "caveat": "One trajectory; MC direction is a noisy finite-sample diagnostic, not an exact expected policy gradient.",
        },
    )


if __name__ == "__main__":
    main()
