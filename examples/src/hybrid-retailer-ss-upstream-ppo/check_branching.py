# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify independent branches inherit exact trained state without simulation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from config import Recipe
from continuation import ContinuationTrainer, tensor_hash
from inventory_lab.config import load_scenario_components
from policy import load_bundle
from simulation import write_json


def main() -> None:
    """Check all settings, common model/moments, separate storage and fresh RNGs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    declaration = json.loads(args.manifest.read_text())
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device=args.device
    )
    source = torch.load(
        declaration["source"]["training_state"],
        map_location=args.device,
        weights_only=False,
    )
    records = []
    previous = None
    for trial in declaration["trials"]:
        manifest = {**{k: v for k, v in declaration.items() if k != "trials"}, **trial}
        recipe = Recipe.read(Path(trial["config"]))
        if (
            recipe.protocol.optimizer.lr != trial["actor_lr"]
            or recipe.protocol.training.clip_ratio != trial["clip"]
        ):
            raise ValueError("Branch native configuration mismatch")
        policy = load_bundle(Path(declaration["source"]["bundle"]), c)
        trainer = ContinuationTrainer(c, policy.projection, policy.actor, manifest)
        trainer.inherit(Path(declaration["source"]["training_state"]))
        for name in ("actor", "critic"):
            for key, value in getattr(trainer, name).state_dict().items():
                torch.testing.assert_close(value, source[name][key], rtol=0, atol=0)
            if tensor_hash(
                getattr(trainer, name + "_optimizer").state_dict()["state"]
            ) != tensor_hash(source[name + "_optimizer"]["state"]):
                raise ValueError("Inherited optimizer moments differ")
        if previous is not None:
            if (
                next(trainer.actor.parameters()).data_ptr()
                == next(previous.actor.parameters()).data_ptr()
                or trainer.col.state.inventory.data_ptr()
                == previous.col.state.inventory.data_ptr()
            ):
                raise ValueError("Branches share mutable tensors")
            for network in ("actor", "critic"):
                current = next(
                    iter(getattr(trainer, network + "_optimizer").state.values())
                )["exp_avg"]
                other = next(
                    iter(getattr(previous, network + "_optimizer").state.values())
                )["exp_avg"]
                if current.data_ptr() == other.data_ptr():
                    raise ValueError("Branches share optimizer moments")
        records.append(
            {
                "setting": trial["setting"],
                "seed": trial["seed"],
                "actor_sha256": trainer.actor_hash(),
                "critic_sha256": tensor_hash(trainer.critic.state_dict()),
                "actor_moments_sha256": tensor_hash(
                    trainer.actor_optimizer.state_dict()["state"]
                ),
                "critic_moments_sha256": tensor_hash(
                    trainer.critic_optimizer.state_dict()["state"]
                ),
                "action_rng_sha256": tensor_hash({"state": trainer.rng.get_state()}),
                "actor_shuffle_sha256": tensor_hash(
                    {"state": trainer.shuffle.get_state()}
                ),
                "critic_shuffle_sha256": tensor_hash(
                    {"state": trainer.critic_shuffle.get_state()}
                ),
                "group_seed": trainer.col.seed,
                "actor_lr": trainer.actor_optimizer.param_groups[0]["lr"],
                "spread_lr": trainer.actor_optimizer.param_groups[1]["lr"],
                "clip": trainer.clip,
            }
        )
        trainer.updates = manifest["remaining_updates"]
        try:
            trainer.update({})
        except ValueError:
            pass
        else:
            raise ValueError("Budget overflow was accepted")
        previous = trainer
    for key in (
        "actor_sha256",
        "critic_sha256",
        "actor_moments_sha256",
        "critic_moments_sha256",
    ):
        if len({row[key] for row in records}) != 1:
            raise ValueError("Branches do not share exact source state")
    for key in (
        "action_rng_sha256",
        "actor_shuffle_sha256",
        "critic_shuffle_sha256",
        "group_seed",
    ):
        if len({row[key] for row in records}) != 16:
            raise ValueError("Branch RNG streams are not independent")
    write_json(
        args.output,
        {
            "passed": True,
            "native_transitions": 0,
            "production_updates": 0,
            "independent_mutable_storage": True,
            "matching_model_and_optimizer_moments": True,
            "independent_rngs": True,
            "budget_rejection_passed": True,
            "branches": records,
        },
    )


if __name__ == "__main__":
    main()
