# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fine-tune an explicit imitation parent with the fixed per-SKU PPO recipe."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from anchor import ImitationAnchor
from collection import NativeSimulator
from config import PPOConfig
from inventory_lab.config import (
    load_scenario_components,
    resolve_launcher_runtime,
    scenario_components_digest,
)
from inventory_lab.distributed import allreduce_sum, init_resolved_runtime
from objective import generalised_advantage, pooled_advantage_rms, ppo_objective
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel

from common.evaluation import sha256, write_json
from common.gated_mlp_policy.model import GatedActorCritic
from common.policy_bundle import (
    load_policy_bundle,
    save_policy_bundle,
    validate_policy_bundle_for_scenario,
)


def _labels(start: int, count: int, rank: int) -> list[int]:
    return list(range(start + rank * count, start + (rank + 1) * count))


def _checkpoint(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


@torch.no_grad()
def collect_rollout(
    model: GatedActorCritic,
    simulator: NativeSimulator,
    length: int,
    reward_scale: float,
    *,
    next_cycle: int,
    seed_start: int,
    rank: int,
    global_num_envs: int,
) -> tuple[dict[str, Tensor], int]:
    model.eval()
    storage: dict[str, list[Tensor]] = {
        name: []
        for name in (
            "features",
            "gates",
            "latents",
            "log_prob",
            "values",
            "next_values",
            "rewards",
            "resets",
        )
    }
    reconciliation = torch.zeros((), device=simulator.device)
    costs = torch.zeros(5, device=simulator.device)
    demand = torch.zeros((), device=simulator.device)
    lost = torch.zeros((), device=simulator.device)
    for _ in range(length):
        features = model.features_from_state(simulator.state)
        sampled = model.sample(features)
        sku_reward, reset, native_reward = simulator.step(sampled["action"])
        # Compute V(final) before any physical reset. No future draws are exposed.
        next_features = model.features_from_state(simulator.state)
        next_value = model(next_features)[2]
        for name, value in (
            ("features", features),
            ("gates", sampled["gates"]),
            ("latents", sampled["latents"]),
            ("log_prob", sampled["log_prob"]),
            ("values", sampled["value"]),
            ("next_values", next_value),
            ("rewards", sku_reward / reward_scale),
            ("resets", reset),
        ):
            storage[name].append(value.clone())
        reconciliation = torch.maximum(
            reconciliation, (sku_reward.sum(-1) - native_reward).abs().max()
        )
        costs += simulator.state.costs.sum(0)
        demand += simulator.state.demand.sum()
        lost += simulator.state.lost_sales.sum()
        if simulator.period == simulator.horizon:
            labels = _labels(
                seed_start + next_cycle * global_num_envs, simulator.num_envs, rank
            )
            simulator.reset(labels)
            next_cycle += 1
    result = {name: torch.stack(values) for name, values in storage.items()}
    result["native_cost_components"] = costs
    result["demand_units"] = demand
    result["lost_units"] = lost
    result["reward_reconciliation_max_abs"] = reconciliation
    return result, next_cycle


def train_ppo(
    model: GatedActorCritic,
    training_model: nn.Module,
    simulator: NativeSimulator,
    *,
    config: PPOConfig,
    output_dir: Path,
    rank: int,
    world_size: int,
    seed: int,
    global_num_envs: int,
    metadata: dict[str, Any],
) -> None:
    settings = config.protocol.training
    length, updates = settings.rollout_length, config.updates
    warmups, epochs = config.critic_warmup_rollouts, settings.update_epochs
    reward_scale = config.reward_scale
    checkpoint_every = config.protocol.checkpoint_every_updates
    num_skus = model.eligible_mask.shape[0]
    minibatch_size = settings.minibatch_size
    if minibatch_size <= 0 or minibatch_size % (world_size * num_skus):
        raise ValueError("PPO minibatch_size must divide world_size × num_skus exactly")
    rows_per_batch = minibatch_size // (world_size * num_skus)
    local_rows = simulator.num_envs * length
    if local_rows % rows_per_batch:
        raise ValueError(
            "A PPO rollout must contain an integer number of complete minibatches"
        )
    anchor = None
    anchor_config = config.imitation_anchor
    if anchor_config is not None and anchor_config.coefficient > 0:
        anchor = ImitationAnchor(
            model,
            simulator.state,
            max_retailer_demand=anchor_config.max_retailer_demand,
        )
        anchor.validate_distributed(rows_per_batch, world_size)
        if rank == 0:
            write_json(
                output_dir / "imitation-anchor.json",
                {
                    **anchor.describe(rows_per_batch),
                    "coefficient": anchor_config.coefficient,
                    "parent_bundle_sha256": metadata["parent_bundle_sha256"],
                },
            )
    actor_optimizer = torch.optim.Adam(
        model.actor_parameters(),
        lr=config.protocol.optimizer.lr,
        eps=config.protocol.optimizer.eps or 1e-8,
    )
    critic_optimizer = torch.optim.Adam(
        model.critic_parameters(),
        lr=config.critic_optimizer.lr,
        eps=config.critic_optimizer.eps or 1e-8,
    )
    shuffle = torch.Generator(device=simulator.device).manual_seed(
        seed + 900_000 + rank
    )
    seed_start = 1_000_000 + seed * 100_000
    next_cycle = 1
    if rank == 0:
        write_json(
            output_dir / "workload.json",
            {
                "world_size": world_size,
                "global_num_envs": global_num_envs,
                "num_skus": num_skus,
                "rollout_length": length,
                "global_network_transitions_per_rollout": global_num_envs * length,
                "global_sku_transitions_per_rollout": global_num_envs
                * length
                * num_skus,
                "global_sku_minibatch": minibatch_size,
                "local_environment_rows_per_minibatch": rows_per_batch,
                "maximum_optimizer_steps_per_rollout_per_rank": epochs
                * local_rows
                // rows_per_batch,
                "actor_updates": updates,
                "critic_warmup_rollouts": warmups,
                "global_actor_network_transitions": updates * global_num_envs * length,
                "administrative_cutoff_bootstrap": True,
            },
        )
        save_policy_bundle(
            model,
            output_dir / "policy_update_000000.pt",
            {**metadata, "phase": "ppo", "update": 0},
        )
    for iteration in range(warmups + updates):
        start = time.perf_counter()
        update = max(0, iteration - warmups + 1)
        actor_enabled = iteration >= warmups
        rollout, next_cycle = collect_rollout(
            model,
            simulator,
            length,
            reward_scale,
            next_cycle=next_cycle,
            seed_start=seed_start,
            rank=rank,
            global_num_envs=global_num_envs,
        )
        advantage, returns = generalised_advantage(
            rollout["rewards"],
            rollout["values"],
            rollout["next_values"],
            rollout["resets"],
            settings.gamma,
            settings.gae_lambda,
        )
        advantage = advantage / pooled_advantage_rms(advantage)
        rows = {
            name: rollout[name].flatten(0, 1)
            for name in ("features", "gates", "latents", "log_prob")
        }
        rows["advantage"], rows["returns"] = (
            advantage.flatten(0, 1),
            returns.flatten(0, 1),
        )
        aggregate = torch.zeros(6, device=simulator.device, dtype=torch.float64)
        anchor_aggregate = (
            torch.zeros(4, device=simulator.device, dtype=torch.float64)
            if anchor is not None and actor_enabled
            else None
        )
        optimizer_steps, stopped_for_kl = 0, False
        model.train()
        for _ in range(epochs):
            order = torch.randperm(
                local_rows, generator=shuffle, device=simulator.device
            )
            for indices in order.split(rows_per_batch):
                actor_optimizer.zero_grad(set_to_none=True)
                critic_optimizer.zero_grad(set_to_none=True)
                gates, locations, values = training_model(rows["features"][indices])
                log_prob, entropy = model.distribution_from_outputs(
                    gates, locations, rows["gates"][indices], rows["latents"][indices]
                )
                loss, statistics = ppo_objective(
                    log_prob,
                    rows["log_prob"][indices],
                    rows["advantage"][indices],
                    values,
                    rows["returns"][indices],
                    entropy,
                    clip_ratio=settings.clip_ratio,
                    value_coef=settings.value_loss_coef,
                    gate_entropy_coef=settings.entropy_coef,
                    actor_enabled=actor_enabled,
                )
                if anchor is not None and actor_enabled:
                    gate_kl, quantity_kl, disagreement = anchor.loss(
                        rows["features"][indices], gates, locations
                    )
                    anchor_loss = anchor_config.coefficient * (gate_kl + quantity_kl)
                    loss = loss + anchor_loss
                torch._assert_async(torch.isfinite(loss), "Nonfinite PPO loss")
                global_kl = allreduce_sum(statistics["approx_kl"].double()) / world_size
                should_stop = actor_enabled and float(global_kl) > settings.target_kl
                if should_stop:
                    # Complete this DDP forward/backward cycle on every rank,
                    # but take no optimizer step for the excessive-KL batch.
                    (loss * 0.0).backward()
                    stopped_for_kl = True
                    break
                loss.backward()
                gradient_norm = nn.utils.clip_grad_norm_(
                    model.parameters(), settings.max_grad_norm, error_if_nonfinite=True
                )
                if actor_enabled:
                    actor_optimizer.step()
                critic_optimizer.step()
                aggregate += torch.stack(
                    (
                        statistics["actor_loss"],
                        statistics["value_loss"],
                        statistics["gate_entropy"],
                        statistics["approx_kl"],
                        statistics["clip_fraction"],
                        gradient_norm.detach(),
                    )
                ).double()
                optimizer_steps += 1
                if anchor_aggregate is not None:
                    anchor_aggregate += (
                        torch.stack((gate_kl, quantity_kl, anchor_loss, disagreement))
                        .detach()
                        .double()
                    )
            if stopped_for_kl:
                break
        totals = allreduce_sum(aggregate) / max(1, world_size * optimizer_steps)
        diagnostics = allreduce_sum(
            torch.cat(
                (
                    rollout["native_cost_components"].double(),
                    rollout["demand_units"].double().view(1),
                    rollout["lost_units"].double().view(1),
                )
            )
        )
        reconciliation = rollout["reward_reconciliation_max_abs"].clone()
        if dist.is_initialized():
            dist.all_reduce(reconciliation, op=dist.ReduceOp.MAX)
        row = {
            "iteration": iteration + 1,
            "update": update,
            "phase": "ppo" if actor_enabled else "critic_warmup",
            "optimizer_steps": optimizer_steps,
            "stopped_for_kl": stopped_for_kl,
            "actor_loss": float(totals[0]),
            "value_loss": float(totals[1]),
            "gate_entropy": float(totals[2]),
            "approx_kl": float(totals[3]),
            "clip_fraction": float(totals[4]),
            "gradient_norm": float(totals[5]),
            "cost_per_network_transition": float(
                diagnostics[:5].sum() / (global_num_envs * length)
            ),
            "cost_components_per_network_transition": (
                diagnostics[:5] / (global_num_envs * length)
            )
            .cpu()
            .tolist(),
            "fill_rate": float(1 - diagnostics[6] / diagnostics[5].clamp_min(1)),
            "reward_reconciliation_max_abs": float(reconciliation),
            "elapsed_seconds": time.perf_counter() - start,
            "administrative_resets_per_rank": int(rollout["resets"].sum()),
        }
        if anchor is not None:
            anchor_totals = (
                allreduce_sum(anchor_aggregate) / max(1, world_size * optimizer_steps)
                if anchor_aggregate is not None
                else (0.0, 0.0, 0.0, 0.0)
            )
            row.update(
                {
                    "anchor_gate_kl": float(anchor_totals[0]),
                    "anchor_quantity_kl": float(anchor_totals[1]),
                    "anchor_loss": float(anchor_totals[2]),
                    "anchor_gate_disagreement": float(anchor_totals[3]),
                    "anchor_protected_skus": anchor.protected_sku_count,
                    "anchor_protected_routes": anchor.protected_route_count,
                }
            )
        if rank == 0:
            with (output_dir / "training-curve.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps(row, allow_nan=False), flush=True)
        save_now = actor_enabled and (
            update % checkpoint_every == 0 or update == updates
        )
        if save_now:
            model.eval()
            if rank == 0:
                info = {
                    **metadata,
                    "phase": "ppo",
                    "update": update,
                    "administrative_cutoff_bootstrap": True,
                    "reward_scale": reward_scale,
                }
                save_policy_bundle(
                    model, output_dir / f"policy_update_{update:06d}.pt", info
                )
                save_policy_bundle(model, output_dir / "policy.pt", info)
            _checkpoint(
                output_dir / f"training-rank-{rank:03d}.pt",
                {
                    "model": model.state_dict(),
                    "actor_optimizer": actor_optimizer.state_dict(),
                    "critic_optimizer": critic_optimizer.state_dict(),
                    "simulator": simulator.state_dict(),
                    "shuffle_rng": shuffle.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state()
                    if simulator.device.type == "cuda"
                    else None,
                    "iteration": iteration,
                    "next_cycle": next_cycle,
                    "rank": rank,
                    "world_size": world_size,
                    "metadata": metadata,
                },
            )
            if dist.is_initialized():
                dist.barrier()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="Optional custom catalog; defaults to packaged scenarios",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--world-size", type=int)
    args = parser.parse_args()
    raw = PPOConfig.read(args.config).model_dump()
    if args.seed is not None:
        raw["seed"] = args.seed
    raw["runtime"].update(
        {
            name: getattr(args, name)
            for name in ("device", "world_size")
            if getattr(args, name) is not None
        }
    )
    config = PPOConfig.model_validate(raw)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    resolved = resolve_launcher_runtime(config.runtime)
    distributed = init_resolved_runtime(resolved)
    device, rank, world = resolved.device, resolved.rank, resolved.world_size
    torch.manual_seed(config.seed)
    components = load_scenario_components(
        config.scenario, catalog_root=args.catalog, device=device
    )
    local_envs = resolved.local_num_envs
    seed_start = 1_000_000 + config.seed * 100_000
    simulator = NativeSimulator(
        components,
        local_envs,
        config.horizon,
        list(
            range(seed_start + rank * local_envs, seed_start + (rank + 1) * local_envs)
        ),
    )
    validate_policy_bundle_for_scenario(args.checkpoint, scenario_components=components)
    model, parent_metadata = load_policy_bundle(args.checkpoint, device=device)
    if parent_metadata.get("phase") != "imitation":
        raise ValueError("PPO requires an explicit imitation parent bundle")
    if parent_metadata["config"]["seed"] != config.seed:
        raise ValueError("Training seed must match the corresponding imitation parent")
    if config.protocol.training.minibatch_size % (world * components.graph.num_skus):
        raise ValueError("Minibatch must divide world_size times num_skus")
    rows = config.protocol.training.minibatch_size // (
        world * components.graph.num_skus
    )
    if (local_envs * config.protocol.training.rollout_length) % rows:
        raise ValueError("Rollout must contain complete global minibatches")
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    if dist.is_initialized():
        dist.barrier()
    direct = importlib.metadata.distribution("inventory-lab").read_text(
        "direct_url.json"
    )
    metadata = {
        "config": config.model_dump(mode="json"),
        "config_sha256": sha256(args.config),
        "scenario_digest": scenario_components_digest(components),
        "parent_bundle_sha256": sha256(args.checkpoint),
        "parent_phase": "imitation",
        "parent_selected_epoch": parent_metadata["selected_epoch"],
        "parent_dataset_manifest_sha256": parent_metadata["dataset_manifest_sha256"],
        "world_size": world,
        "inventory_lab_version": importlib.metadata.version("inventory-lab"),
        "inventory_lab_direct_url": json.loads(direct) if direct else None,
        "torch_version": str(torch.__version__),
        "policy_clock": "excluded",
    }
    torch.manual_seed(config.seed + 10_000 * rank + 100_000)
    training_model = model
    if distributed.is_distributed:
        training_model = DistributedDataParallel(
            model,
            device_ids=[distributed.local_rank]
            if torch.device(device).type == "cuda"
            else None,
            broadcast_buffers=False,
        )
    if rank == 0:
        write_json(args.output / "run-metadata.json", metadata)
    started = time.monotonic()
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    train_ppo(
        model,
        training_model,
        simulator,
        config=config,
        output_dir=args.output,
        rank=rank,
        world_size=world,
        seed=config.seed,
        global_num_envs=config.runtime.num_envs,
        metadata=metadata,
    )
    trained_state = model.state_dict()
    for name, tensor in trained_state.items():
        if name.startswith(("encoder.", "actor_feature_")) and not torch.equal(
            tensor, before[name]
        ):
            raise RuntimeError(f"PPO changed frozen encoder tensor: {name}")
    actor_changed = any(
        not torch.equal(tensor, before[name])
        for name, tensor in trained_state.items()
        if name.startswith("actor.")
    )
    critic_changed = any(
        not torch.equal(tensor, before[name])
        for name, tensor in trained_state.items()
        if name.startswith("critic.")
    )
    if not actor_changed or not critic_changed:
        raise RuntimeError("Actor and critic must both change during PPO")
    if dist.is_initialized():
        for parameter in model.parameters():
            reference = parameter.detach().clone()
            dist.broadcast(reference, src=0)
            if not torch.equal(reference, parameter):
                raise RuntimeError(
                    "Trained parameters differ between distributed ranks"
                )
        dist.barrier()
    if rank == 0:
        write_json(
            args.output / "completed.json",
            {
                "exit_status": 0,
                "seconds": time.monotonic() - started,
                "rank_zero_peak_gpu_bytes": torch.cuda.max_memory_allocated()
                if torch.device(device).type == "cuda"
                else None,
                "actor_updates": config.updates,
                "critic_warmup_rollouts": config.critic_warmup_rollouts,
                "actor_changed": actor_changed,
                "critic_changed": critic_changed,
                "encoder_unchanged": True,
                "rank_parameters_identical": True,
                "policy_sha256": sha256(args.output / "policy.pt"),
            },
        )
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
