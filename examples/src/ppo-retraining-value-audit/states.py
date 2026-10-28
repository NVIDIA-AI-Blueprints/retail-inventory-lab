# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare cumulative gate/quantity drift on the same small frozen state sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from audit_io import load_policy, modules, sha256, write_json
from inventory_lab.config import load_scenario_components


@torch.no_grad()
def main() -> None:
    """Measure cumulative KL and threshold movement without changing trajectories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", choices=("mlp", "gnn"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = Path("runs/ppo-retraining-value-audit")
    registration = json.loads((root / "registration.json").read_text())
    loaded = modules(args.subject, root / "frozen" / args.subject / "source")
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    sample_path = root / "screen" / f"{args.subject}-fixed-states.pt"
    sample = torch.load(sample_path, weights_only=True)
    dynamic = sample["dynamic"].reshape(-1, 12)
    sku = sample["sku"].repeat(len(sample["dynamic"]) * 2)
    parameters, critics, scales = {}, {}, {}
    for name in registration["checkpoints"][args.subject]:
        p, d, critic = load_policy(args.subject, root, name, components, loaded)
        features = p.features(dynamic, sku)
        full_parameters = d.parameters_at(features, sku)
        chunked = [
            d.parameters_at(features[begin : begin + 2048], sku[begin : begin + 2048])
            for begin in range(0, len(features), 2048)
        ]
        for index in range(3):
            torch.testing.assert_close(
                torch.cat([part[index] for part in chunked]),
                full_parameters[index],
                rtol=0,
                atol=0,
            )
        parameters[name] = tuple(t.double() for t in full_parameters)
        critics[name] = critic(features).double()
        scales[name] = d.q_scale[sku, None].double()
    comparisons = {}
    for old_name, new_name in registration["primary_pairs"][args.subject]:
        oldp, oldq, oldmu, oldsd = parameters[old_name]
        lp, lq, mu, sd = parameters[new_name]
        normal_kl = (
            (sd / oldsd).log()
            + (oldsd.square() + (oldmu - mu).square()) / (2 * sd.square())
            - 0.5
        )
        gate_kl = oldp.exp() * (oldp - lp) + oldq.exp() * (oldq - lq)
        quantity_kl = oldp.exp() * normal_kl
        kl = (gate_kl + quantity_kl).sum(-1)
        old_on, new_on = oldp >= oldq, lp >= lq
        comparisons[f"{old_name}_to_{new_name}"] = {
            "joint_kl_mean": float(kl.mean()),
            "joint_kl_p99": float(torch.quantile(kl, 0.99)),
            "joint_kl_max": float(kl.max()),
            "gate_kl_by_route": gate_kl.mean(0).tolist(),
            "quantity_kl_by_route": quantity_kl.mean(0).tolist(),
            "gate_probability_change_by_route": (lp.exp() - oldp.exp())
            .mean(0)
            .tolist(),
            "off_to_on_by_route": (~old_on & new_on).double().mean(0).tolist(),
            "on_to_off_by_route": (old_on & ~new_on).double().mean(0).tolist(),
            "median_change_units_by_route": (
                scales[new_name] * (mu.exp() - oldmu.exp())
            )
            .mean(0)
            .tolist(),
            "source_on_fraction": old_on.double().mean(0).tolist(),
            "later_on_fraction": new_on.double().mean(0).tolist(),
        }
    write_json(
        root / f"states-{args.subject}.json",
        {
            "sample_sha256": sha256(sample_path),
            "state_policy": "early deterministic",
            "sample_rows": len(dynamic),
            "chunked_parameters_exact_on_dynamic_state_sample": True,
            "days": sample["days"],
            "labels": sample["labels"],
            "sku_indices": sample["sku"].tolist(),
            "comparisons": comparisons,
            "critic_means": {
                name: float(value.mean()) for name, value in critics.items()
            },
            "limits": "Two environments, 128 fixed SKUs, every 32nd day; descriptive fixed-state drift, not independent policy-quality observations.",
        },
    )


if __name__ == "__main__":
    main()
