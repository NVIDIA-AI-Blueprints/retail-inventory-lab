# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Train fixed-gate quantity PPO with complete native episode returns."""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import torch
from config import Recipe
from continuation import file_hash, tensor_hash
from inventory_lab.config import load_scenario_components
from policy import FixedGateActor, Hybrid, export_bundle, load_bundle
from repair import RepairTrainer
from repair_development import baseline_diagnostics, compare
from simulation import evaluate, write_json

from common.evaluation import read_protocol


def main() -> None:
    """Run a counted segment, then restore its full state for sustained training."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--setting", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = json.loads(args.manifest.read_text())
    if "trials" in manifest:
        trial = next(
            row
            for row in manifest["trials"]
            if row["setting"] == args.setting and row["seed"] == args.seed
        )
        manifest = {
            **{k: v for k, v in manifest.items() if k != "trials"},
            **trial,
            "training_config_sha256": trial["config_sha256"],
            "reset": manifest["optimizer_initialization"],
        }
    recipe_path = Path(
        manifest.get("config", "configs/training/hybrid_ppo_continuation.yaml")
    )
    recipe = Recipe.read(recipe_path)
    if (
        file_hash(recipe_path) != manifest["training_config_sha256"]
        or recipe.protocol.training.total_steps != 400 * 32 * 425
        or recipe.protocol.optimizer.lr != manifest.get("actor_lr", 1e-5)
        or recipe.protocol.training.clip_ratio != manifest.get("clip", 0.2)
    ):
        raise ValueError("Continuation recipe differs from frozen declaration")
    if not 1 <= manifest["remaining_updates"] <= 400:
        raise ValueError(
            "Repair budget must be at most400 NEW complete-episode updates"
        )
    source = Path(manifest["source"]["bundle"])
    if (
        file_hash(source / "policy.pt") != manifest["source"]["policy_sha256"]
        or file_hash(source / "retailers.yaml") != manifest["retailer_sha256"]
    ):
        raise ValueError("Source identity changed")
    c = load_scenario_components(
        recipe.scenario, catalog_root="configs/scenarios", device=args.device
    )
    policy = load_bundle(source, c)
    policy.actor = FixedGateActor.from_source(policy.actor, policy.projection)
    trainer = RepairTrainer(c, policy.projection, policy.actor, manifest)
    stop_at = (
        args.stop_at if args.stop_at is not None else manifest["remaining_updates"]
    )
    if not 0 < stop_at <= manifest["remaining_updates"]:
        raise ValueError("Segment exceeds remaining update budget")
    if args.resume:
        trainer.restore(args.resume)
        histories = json.loads((args.output / "history.json").read_text())
        selection = json.loads((args.output / "selection.json").read_text())
        if histories[-1]["update"] != trainer.updates:
            raise ValueError("Refuse an unaccounted rollback to an earlier state")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        if "training_state" in manifest["source"]:
            trainer.inherit(Path(manifest["source"]["training_state"]))
        histories = []
        starting = {
            "update": 0,
            "source_update": manifest["source"]["update"],
            "bundle": str(source),
            "metrics": manifest["source"]["metrics"],
        }
        selection = {
            "selected": starting,
            "all": [starting],
            "criterion": "minimum validation mean native total cost; ties earlier continuation update",
        }
        write_json(args.output / "manifest.json", manifest)
        write_json(
            args.output / "effective-recipe.json", recipe.model_dump(mode="json")
        )
        write_json(
            args.output / "initial-state.json",
            {
                "actor_sha256": trainer.actor_hash(),
                "reset": manifest["reset"],
                "remaining_updates": manifest["remaining_updates"],
                "critic_sha256": tensor_hash(trainer.critic.state_dict()),
                "actor_optimizer_moments_sha256": tensor_hash(
                    trainer.actor_optimizer.state_dict()["state"]
                ),
                "critic_optimizer_moments_sha256": tensor_hash(
                    trainer.critic_optimizer.state_dict()["state"]
                ),
                "clip": trainer.clip,
                "actor_lr": trainer.actor_optimizer.param_groups[0]["lr"],
                "spread_lr": 0.0,
                "sampling_rng_sha256": tensor_hash({"rng": trainer.rng.get_state()}),
                "shuffle_rng_sha256": tensor_hash({"rng": trainer.shuffle.get_state()}),
                "group_seed": trainer.col.seed,
            },
        )
    validation_labels = list(
        read_protocol(Path(manifest["validation_protocol"])).episode_seeds
    )
    started = time.monotonic()
    for update in range(trainer.updates + 1, stop_at + 1):
        begin = time.monotonic()
        try:
            batch = trainer.collect()
            stats = trainer.update(batch)
            del batch
        except (ValueError, RuntimeError, FloatingPointError, AssertionError) as error:
            trainer.save_failure(args.output / "first-invalid.pt", error)
            write_json(
                args.output / "failure.json",
                {
                    "attempted_new_update": update,
                    "completed_new_updates": trainer.updates,
                    "error": repr(error),
                },
            )
            raise
        if file_hash(source / "retailers.yaml") != manifest["retailer_sha256"]:
            raise ValueError("Frozen retailer hash changed")
        stats.update(
            seconds=time.monotonic() - begin,
            segment_elapsed_seconds=time.monotonic() - started,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            peak_gpu_bytes=torch.cuda.max_memory_allocated()
            if args.device == "cuda"
            else 0,
        )
        histories.append(stats)
        write_json(args.output / "history.json", histories)
        print(json.dumps(stats), flush=True)
        if update % 16 == 0 or update == stop_at:
            bundle = args.output / f"checkpoint-{update:04d}"
            export_bundle(
                bundle, Hybrid(trainer.p, trainer.actor), source / "retailers.yaml"
            )
            trainer.save(bundle / "training-state.pt")
            reloaded = load_bundle(bundle, c)
            torch.testing.assert_close(
                policy(trainer.col.state), reloaded(trainer.col.state), rtol=0, atol=0
            )
            expected = policy(trainer.col.state).clone()
            original_hash = trainer.actor_hash()
            original_rng = trainer.rng.get_state().clone()
            trainer.restore(bundle / "training-state.pt")
            torch.testing.assert_close(
                expected, policy(trainer.col.state), rtol=0, atol=0
            )
            torch.testing.assert_close(
                original_rng, trainer.rng.get_state(), rtol=0, atol=0
            )
            if trainer.actor_hash() != original_hash:
                raise ValueError("Complete state restore changed actor")
            write_json(
                bundle / "state-restore-check.json",
                {
                    "actor_exact": True,
                    "actions_exact": True,
                    "sampling_rng_exact": True,
                    "exogenous_prefix_hashes_exact": True,
                    "collector_day": trainer.col.day,
                    "new_updates": trainer.updates,
                    "phase_new_updates": trainer.updates,
                },
            )
            metrics = evaluate(
                c, reloaded, validation_labels, args.output / f"validation-{update:04d}"
            )
            row = {"update": update, "bundle": str(bundle), "metrics": metrics}
            selection["all"].append(row)
            if (
                metrics["mean_total_cost"]
                < selection["selected"]["metrics"]["mean_total_cost"]
            ):
                selection["selected"] = row
            write_json(args.output / "selection.json", selection)
            if update in manifest["development_checkpoints"] or update == stop_at:
                destination = args.output / f"development-{update:04d}"
                compare(
                    c,
                    reloaded,
                    manifest["development_labels"],
                    manifest["development_action_seeds"],
                    destination,
                )
                baseline_diagnostics(
                    c,
                    reloaded,
                    trainer.critic,
                    manifest["development_labels"][:2],
                    manifest["development_action_seeds"][0],
                    destination / "baseline.json",
                )

        if time.monotonic() - started > manifest.get("max_segment_seconds", 10 * 3600):
            raise RuntimeError("Declared segment time budget exceeded")
    write_json(
        args.output / f"segment-{stop_at:04d}.json",
        {
            "new_updates": trainer.updates,
            "phase_new_updates": trainer.updates,
            "complete_budget": trainer.updates == manifest["remaining_updates"],
            "seconds": time.monotonic() - started,
            "valid": True,
        },
    )
    write_json(
        args.output / "training-streams.json",
        trainer.stream_evidence
        + [
            {
                "labels": trainer.col.labels,
                "days": trainer.col.day,
                "hashes": trainer.col.hashes(),
            }
        ],
    )


if __name__ == "__main__":
    main()
