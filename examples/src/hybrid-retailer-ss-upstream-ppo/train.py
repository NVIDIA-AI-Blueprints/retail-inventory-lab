# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Clone native upstream control, train finite PPO, and select by cost alone."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import torch
from config import Recipe
from inventory_lab.config import load_scenario_components
from inventory_lab.config.scenario import ScenarioComponents
from policy import (
    Actor,
    FrozenSS,
    Hybrid,
    Projection,
    export_bundle,
    load_bundle,
    load_thresholds,
)
from simulation import Collector, evaluate, write_json
from training import Trainer, gae


def clone(c: ScenarioComponents, p: Projection, root: Path, labels: list[int]) -> Path:
    """Fit only native upstream labels on predeclared training-only trajectories."""
    root.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(250128)
    actor = Actor(p.features_count).to(c.graph.device)
    col = Collector(c, labels, hash_streams=True)
    dynamic = []
    targets = []
    for day in range(425):
        request = p.rule(col.state)
        if day % 8 == 0:
            dynamic.append(p.dynamic(col.state, request))
            targets.append(request[:, p.mapping])
        col.advance(request, detailed=False)
    data = torch.stack(dynamic).reshape(-1, 24)
    target = torch.stack(targets).reshape(-1, 4)
    opt = torch.optim.Adam(actor.parameters(), lr=0.0003)
    rng = torch.Generator(device=c.graph.device).manual_seed(250128)
    history = []
    for epoch in range(10):
        losses = []
        order = torch.randperm(data.shape[0], device=c.graph.device, generator=rng)
        for start in range(0, len(order), 8192):
            idx = order[start : start + 8192]
            sku = idx % c.graph.num_skus
            z, mu, _ = actor(p.features(data[idx], sku))
            gate = target[idx] > 0
            u = (target[idx] / p.q_scale[sku, None]).clamp_min(1e-8).log()
            gate_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                z, gate.float()
            )
            quantity_loss = ((mu - u).square() * gate).sum() / gate.sum().clamp_min(1)
            loss = gate_loss + quantity_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                actor.parameters(), 0.5, error_if_nonfinite=True
            )
            opt.step()
            losses.append(loss.detach())
        history.append({"epoch": epoch + 1, "loss": float(torch.stack(losses).mean())})
        write_json(root / "history.json", history)
    positive = (target > 0).sum(0)
    if not (positive[[0, 2]] > 0).all() or (positive[[1, 3]] != 0).any():
        raise ValueError(
            "Native clone positive coverage violates primary-route contract"
        )
    actor.bind_reference(p)
    with torch.no_grad():
        initial_sku = (
            torch.arange(min(len(data), 65536), device=c.graph.device)
            % c.graph.num_skus
        )
        initial_x = p.features(data[: len(initial_sku)], initial_sku)
        initial_z, initial_mu, _ = actor(initial_x, initial_sku)
        initial_median = p.q_scale[initial_sku, None] * initial_mu.exp()
    write_json(
        root / "coverage.json",
        {
            "positive_labels_by_route": positive.tolist(),
            "positive_labels_per_sku_min_by_route": (
                target.reshape(-1, c.graph.num_skus, 4) > 0
            )
            .sum(0)
            .amin(0)
            .tolist(),
            "initial_median_max_by_route": initial_median.amax(0).tolist(),
            "initial_gate_probability_mean_by_route": initial_z.sigmoid()
            .mean(0)
            .tolist(),
            "total_labels_per_route": len(target),
            "alternative_quantity_heads_have_no_positive_labels": True,
            "prior_min_by_route": actor.prior.amin(0).tolist(),
            "prior_max_by_route": actor.prior.amax(0).tolist(),
        },
    )
    torch.save(
        {
            "action_contract": "native_clone_reference_alternative_medians_v1",
            "actor": actor.state_dict(),
            "quantity_normalization": "signed_log1p_after_forecast_scaling",
        },
        root / "initialization.pt",
    )
    write_json(
        root / "data.json",
        {
            "labels": labels,
            "stream_hashes": col.hashes(),
            "retained_days": list(range(0, 425, 8)),
            "rows": len(data),
            "epochs": 10,
        },
    )
    return root / "initialization.pt"


def main() -> None:
    """Run one declared learner with immutable retailer evidence and bounded time."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--retailers", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--initialization", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--setting", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--updates", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    declaration = json.loads(args.manifest.read_text())
    recipe = Recipe.read(
        Path(f"configs/training/hybrid_ppo_setting_{args.setting}.yaml")
    )
    c = load_scenario_components(
        recipe.scenario, catalog_root="configs/scenarios", device=args.device
    )
    p = Projection(c, FrozenSS(c.graph, load_thresholds(args.retailers)))
    if args.initialize:
        clone(c, p, args.output, declaration["labels"]["cloning"])
        return
    args.output.mkdir(parents=True, exist_ok=False)
    frozen_hash = hashlib.sha256(args.retailers.read_bytes()).hexdigest()
    write_json(args.output / "effective-recipe.json", recipe.model_dump(mode="json"))
    write_json(
        args.output / "run-config.json",
        {
            "setting": args.setting,
            "seed": args.seed,
            "pilot": args.pilot,
            "smoke": args.smoke,
            "retailer_sha256": frozen_hash,
            "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "initialization_sha256": hashlib.sha256(
                args.initialization.read_bytes()
            ).hexdigest()
            if args.initialization
            else None,
        },
    )
    torch.manual_seed(args.seed)
    actor = Actor(p.features_count).to(c.graph.device)
    if args.initialization:
        initialization = torch.load(
            args.initialization, map_location=c.graph.device, weights_only=True
        )
        if (
            initialization.get("quantity_normalization")
            != "signed_log1p_after_forecast_scaling"
        ):
            raise ValueError(
                "Initialization observation normalization does not match this recipe"
            )
        if (
            initialization.get("action_contract")
            != "native_clone_reference_alternative_medians_v1"
        ):
            raise ValueError("Incompatible initialization action contract")
        actor.bind_reference(p)
        actor.load_state_dict(initialization["actor"])
    elif not args.smoke:
        raise ValueError("Predeclared cloning initialization required")
    if args.smoke and not args.initialization:
        actor.bind_reference(p)
    index = args.setting * 4 + args.seed - 42
    key = "smoke" if args.smoke else "pilot" if args.pilot else f"train_{index:02d}"
    lr, clip = declaration["training"]["settings"][args.setting]
    if (
        lr != recipe.protocol.optimizer.lr
        or clip != recipe.protocol.training.clip_ratio
    ):
        raise ValueError("Training configuration disagrees with frozen predeclaration")
    trainer = Trainer(
        c,
        p,
        actor,
        declaration["labels"][key],
        args.seed,
        lr,
        clip,
        num_envs=2 if args.smoke else recipe.runtime.num_envs,
        rollout=8 if args.smoke else recipe.protocol.training.rollout_length,
        epochs=1 if args.smoke else recipe.protocol.training.update_epochs,
    )
    max_updates = 3 if args.smoke else 64 if args.pilot else 404
    if args.updates is not None:
        if not 1 <= args.updates <= max_updates:
            raise ValueError("Update override exceeds declared phase budget")
        max_updates = args.updates
    max_seconds = (2 if args.pilot else 8) * 3600
    start = time.monotonic()
    histories = []
    selections = []
    best = None
    # A hand-computed reset case protects finite-horizon bootstrap semantics.
    reward = torch.tensor([[[1.0]], [[2.0]], [[4.0]]])
    zero = torch.zeros_like(reward)
    terminal = torch.tensor([[[False]], [[True]], [[False]]])
    adv, _ = gae(reward, zero, torch.ones_like(reward) * 10, terminal)
    torch.testing.assert_close(adv[:, 0, 0], torch.tensor([12.9, 2.0, 14.0]))
    for update in range(1, max_updates + 1):
        iteration_start = time.monotonic()
        try:
            batch = trainer.collect()
            stats = trainer.update(batch)
        except (ValueError, RuntimeError, FloatingPointError, AssertionError) as error:
            trainer.save_failure(args.output / "first-invalid.pt", error)
            write_json(
                args.output / "failure.json",
                {"update": update, "error": repr(error), "completed": False},
            )
            raise
        del batch
        if hashlib.sha256(args.retailers.read_bytes()).hexdigest() != frozen_hash:
            raise ValueError("Frozen retailer file changed during PPO")
        stats.update(
            seconds=time.monotonic() - iteration_start,
            elapsed_seconds=time.monotonic() - start,
            peak_gpu_bytes=torch.cuda.max_memory_allocated()
            if args.device == "cuda"
            else 0,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        histories.append(stats)
        write_json(args.output / "history.json", histories)
        print(json.dumps(stats), flush=True)
        ending = update == max_updates or time.monotonic() - start >= max_seconds
        if update % 16 == 0 or ending:
            bundle = args.output / f"checkpoint-{update:04d}"
            export_bundle(bundle, Hybrid(p, actor), args.retailers)
            reloaded = load_bundle(bundle, c)
            torch.testing.assert_close(
                Hybrid(p, actor)(trainer.col.state),
                reloaded(trainer.col.state),
                rtol=0,
                atol=0,
            )
            val = evaluate(
                c,
                reloaded,
                declaration["labels"]["smoke"]
                if args.smoke
                else declaration["labels"]["ppo_validation"],
                args.output / f"validation-{update:04d}",
                days=8 if args.smoke else 425,
                warmup=0 if args.smoke else 60,
            )
            row = {
                "update": update,
                "bundle": str(bundle),
                "metrics": val,
                "retailer_sha256": frozen_hash,
            }
            selections.append(row)
            if (
                best is None
                or val["mean_total_cost"] < best["metrics"]["mean_total_cost"]
            ):
                best = row
            write_json(
                args.output / "selection.json",
                {
                    "selected": best,
                    "all": selections,
                    "criterion": "minimum mean native total cost; ties earlier update",
                },
            )
            torch.save(
                {
                    "actor": actor.state_dict(),
                    "critic": trainer.critic.state_dict(),
                    "optimizer": trainer.optimizer.state_dict(),
                    "update": update,
                    "sampling_rng": trainer.rng.get_state(),
                    "shuffle_rng": trainer.shuffle.get_state(),
                },
                args.output / "last-training-state.pt",
            )
        if ending:
            break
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
    write_json(
        args.output / "completion.json",
        {
            "updates": trainer.updates,
            "planned_updates": max_updates,
            "complete_budget": trainer.updates == max_updates,
            "seconds": time.monotonic() - start,
            "retailer_sha256": frozen_hash,
            "all_routes_sampled": bool((trainer.support > 0).all()),
            "finite_and_valid": True,
        },
    )


if __name__ == "__main__":
    main()
