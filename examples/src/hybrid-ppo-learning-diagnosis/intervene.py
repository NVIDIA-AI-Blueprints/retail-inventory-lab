# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One matched PPO update isolating independently calibrated phase value offsets."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from continuation import ContinuationTrainer
from inventory_lab.config import load_scenario_components
from policy import export_bundle, load_bundle
from simulation import write_json
from training import gae


def moments(x: torch.Tensor) -> dict[str, float]:
    """Summarize advantages without conflating bias and variance."""
    return {
        "mean": float(x.mean()),
        "std": float(x.std()),
        "rms": float(x.square().mean().sqrt()),
        "negative_fraction": float((x < 0).float().mean()),
    }


def main() -> None:
    """Hold actor, optimizer moments, rollout and shuffles fixed across treatments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    training = torch.load(args.training, weights_only=True)
    calibration = torch.load(args.calibration, weights_only=True)
    # Estimated independently for each SKU. No action from the training trajectory
    # enters this phase correction; exact sampled MC advantages are NOT used.
    correction = (calibration["mc"] - calibration["value"]).mean(1, keepdim=True)
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root=args.frozen / "scenario", device="cpu"
    )
    source = args.frozen / "checkpoints/source"
    state = torch.load(
        source / "training-state.pt", weights_only=False, map_location="cpu"
    )
    results = {}
    # A first 128-day rollout matches the source branch phase, with two rather
    # than 32 environments to keep this a bounded CPU causal diagnostic.
    base = {key: value[:128].clone() for key, value in training.items() if key != "mc"}
    old_adv, old_ret = gae(
        base["reward"], base["value"], base["successor"], base["terminal"]
    )
    corrected_adv, corrected_ret = gae(
        base["reward"],
        base["value"] + correction[:128],
        base["successor"] + correction[1:129],
        base["terminal"],
    )
    for label, adv, ret in [
        ("untouched", old_adv, old_ret),
        ("phase_corrected", corrected_adv, corrected_ret),
    ]:
        hybrid = load_bundle(source, c)
        manifest = {
            "actor_lr": 1e-5,
            "clip": 0.2,
            "rng_seed": 946400001,
            "seed": 946400001,
            "training_labels": [946400010 + i for i in range(64)],
            "remaining_updates": 1,
            "critic_only_updates": 0,
            "U_spent": 283,
        }
        trainer = ContinuationTrainer(c, hybrid.projection, hybrid.actor, manifest)
        trainer.critic.load_state_dict(state["critic"])
        trainer.actor_optimizer.load_state_dict(copy.deepcopy(state["actor_optimizer"]))
        trainer.critic_optimizer.load_state_dict(
            copy.deepcopy(state["critic_optimizer"])
        )
        trainer.actor_optimizer.param_groups[0]["lr"] = 1e-5
        trainer.actor_optimizer.param_groups[1]["lr"] = 1e-6
        trainer.num_envs = 2
        batch = dict(base)
        batch["advantage"] = adv / adv.square().mean().sqrt().clamp_min(1e-8)
        # Critic fitting cannot affect this actor update and uses original frozen
        # targets in BOTH arms. Only actor advantage construction changes.
        batch["returns"] = old_ret
        before = trainer.actor_hash()
        outcome = trainer.update(batch)
        out = args.output / label
        export_bundle(out, hybrid, source / "retailers.yaml")
        trainer.save(out / "training-state.pt")
        loaded = load_bundle(out, c)
        x = hybrid.projection.features(base["dynamic"][0])
        with torch.no_grad():
            torch.testing.assert_close(
                loaded.actor.decode(x, hybrid.projection.q_scale[None, :, None]),
                hybrid.actor.decode(x, hybrid.projection.q_scale[None, :, None]),
                rtol=0,
                atol=0,
            )
        results[label] = {
            "before": before,
            "advantage": moments(adv),
            "normalized_advantage": moments(batch["advantage"]),
            "update": outcome,
            "bundle_reload_exact": True,
        }
    write_json(
        args.output / "results.json",
        {
            "description": "Independent phase/SKU MC residual offset in GAE only; original critic targets and all actor optimization settings held fixed",
            "training": str(args.training),
            "calibration": str(args.calibration),
            "training_days": 425,
            "actor_rollout_days": 128,
            "actor_sku_transitions": 512000,
            "arms": results,
        },
    )


if __name__ == "__main__":
    main()
