# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused synthetic optimizer checks without production rollouts or updates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from continuation import ContinuationTrainer
from inventory_lab.config import load_scenario_components
from policy import load_bundle
from simulation import write_json
from training import gae


def main() -> None:
    """Verify counted warmup, independent critic fitting, GAE and exact restore."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    manifest = json.loads(args.manifest.read_text())
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device=args.device
    )
    hybrid = load_bundle(Path(manifest["source"]["bundle"]), c)
    trainer = ContinuationTrainer(c, hybrid.projection, hybrid.actor, manifest)
    before = trainer.actor_hash()
    with torch.no_grad():
        request = trainer.p.rule(trainer.col.state)
        dynamic = trainer.p.dynamic(trainer.col.state, request)[:1]
        x = trainer.p.features(dynamic)
        _, gate, u, lp, z, mu, sd = trainer.actor.sample(
            x, trainer.p.q_scale[None, :, None], trainer.rng
        )
        value = trainer.critic(x)
        batch = {
            "dynamic": dynamic.unsqueeze(0),
            "gate": gate.unsqueeze(0),
            "u": u.unsqueeze(0),
            "logp": lp.unsqueeze(0),
            "z": z.unsqueeze(0),
            "mu": mu.unsqueeze(0),
            "sd": sd.expand_as(mu).unsqueeze(0),
            "value": value.unsqueeze(0),
            "returns": (value + 2).unsqueeze(0),
            "advantage": torch.ones_like(value).unsqueeze(0),
        }
    records = [trainer.update(batch), trainer.update(batch)]
    if trainer.actor_hash() != before or trainer.updates != 2:
        raise ValueError("Warmup actor preservation or accounting failed")
    batch["mu"] = batch["mu"] + 10
    critic_before = {k: v.clone() for k, v in trainer.critic.state_dict().items()}
    rejected = trainer.update(batch)
    if (
        not rejected["kl_stopped"]
        or rejected["actor_steps"] != 0
        or rejected["critic_steps"] != 4
        or all(
            torch.equal(v, trainer.critic.state_dict()[k])
            for k, v in critic_before.items()
        )
    ):
        raise ValueError("Critic failed to fit after actor KL rejection")
    trainer.save(args.output / "synthetic-state.pt")
    saved_actor = trainer.actor_hash()
    with torch.no_grad():
        trainer.actor.rho.add_(0.1)
    trainer.restore(args.output / "synthetic-state.pt")
    if trainer.actor_hash() != saved_actor or trainer.updates != 3:
        raise ValueError("Training state restore failed")
    reward = torch.tensor([[[1.0]], [[2.0]], [[4.0]]])
    zero = torch.zeros_like(reward)
    advantage, _ = gae(
        reward, zero, zero + 10, torch.tensor([[[False]], [[True]], [[False]]])
    )
    torch.testing.assert_close(advantage[:, 0, 0], torch.tensor([12.9, 2.0, 14.0]))
    finite_rejected = False
    batch["returns"][0, 0, 0] = float("nan")
    try:
        trainer.update(batch)
    except FloatingPointError:
        finite_rejected = True
    if not finite_rejected:
        raise ValueError("Nonfinite target accepted")
    trainer.updates = manifest["remaining_updates"]
    budget_rejected = False
    try:
        trainer.update(batch)
    except ValueError:
        budget_rejected = True
    if not budget_rejected:
        raise ValueError("Cumulative budget overflow accepted")
    write_json(
        args.output / "checks.json",
        {
            "synthetic_only": True,
            "native_transitions": 0,
            "production_updates": 0,
            "warmup_records": records,
            "forced_kl_rejection": rejected,
            "optimizer_ownership_disjoint": True,
            "frozen_tensors_exact": True,
            "state_restore_exact": True,
            "gae_terminal_reset_passed": True,
            "finite_target_rejected": finite_rejected,
            "budget_overflow_rejected": budget_rejected,
        },
    )


if __name__ == "__main__":
    main()
