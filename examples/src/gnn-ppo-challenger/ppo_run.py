# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resumable synchronized PPO: common warmup, bounded pilots, and selected continuation."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from bundle import GNNPolicy, export, load
from inventory_lab.config import (
    RuntimeConfig,
    load_scenario_components,
    resolve_launcher_runtime,
)
from inventory_lab.distributed import broadcast_object, init_resolved_runtime
from numerics import global_statistics, initialize, optimizer, ppo_loss
from qualification import compare
from qualify_parent import _evaluate
from reference.artifacts import sha256, write_json
from reference.collector import NativeCollector
from rollout import collect, gather_rollout, minibatch
from torch.nn.parallel import DistributedDataParallel


def main() -> None:
    """Execute only an explicit authorized stage with a hard internal wall-time limit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--parent-selection", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stage", choices=["warmup", "pilot", "continuation"], required=True
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--recover-interrupted-continuation", action="store_true")
    parser.add_argument("--total-iterations", type=int, choices=[404, 804], default=404)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Disposable eight-day-horizon GPU lifecycle fixture",
    )
    parser.add_argument(
        "--global-minibatch", type=int, choices=[8192, 32768, 65536], default=8192
    )
    parser.add_argument("--actor-lr", type=float, choices=[3e-5, 1e-5], default=3e-5)
    parser.add_argument("--max-seconds", type=float, required=True)
    args = parser.parse_args()
    if args.stage != "warmup" and args.resume is None:
        raise ValueError("Pilot/continuation requires exact saved state")
    if args.stage == "warmup" and args.global_minibatch != 8192:
        raise ValueError("Common critic warmup must use global batch 8192")
    recovery = None
    if args.recover_interrupted_continuation:
        if (
            args.stage != "continuation"
            or args.resume is None
            or args.total_iterations != 404
        ):
            raise ValueError(
                "Control-flow recovery requires the interrupted base continuation"
            )
        recovery = json.loads((args.resume.parent / "completion.json").read_text())
        if (
            recovery["status"] != "rejected_three_consecutive_kl_stops"
            or recovery["stage"] != "continuation"
            or recovery["target_iteration"] != 404
            or not 22 < recovery["iteration"] < 404
            or args.resume.name != f"iteration-{recovery['iteration']:03d}"
        ):
            raise ValueError(
                "Recovery is limited to the documented pilot-only stop-rule mistake"
            )
    if args.total_iterations == 804:
        if args.stage != "continuation" or args.resume is None:
            raise ValueError(
                "The optional extension requires an explicit iteration-404 resume"
            )
        previous = json.loads((args.resume.parent / "completion.json").read_text())
        endpoint = json.loads((args.resume / "qualification.json").read_text())
        earlier = json.loads(
            (args.resume.parent / "iteration-340/qualification.json").read_text()
        )
        endpoint_cost = endpoint["teacher"]["candidate_metrics"]["mean_total_cost"]
        earlier_cost = earlier["teacher"]["candidate_metrics"]["mean_total_cost"]
        if (
            previous["status"] != "complete"
            or previous["iteration"] != 404
            or not endpoint["qualified"]
            or endpoint_cost > 0.995 * earlier_cost
        ):
            raise ValueError("The preregistered service/cost extension gate failed")
    selection = json.loads(args.parent_selection.read_text())
    if not selection["qualified"]:
        raise ValueError("PPO requires a development-qualified parent")

    def resolved_path(value: str) -> Path:
        """Resolve qualification records relative to their immutable execution root."""
        path = Path(value)
        return (
            path
            if path.is_absolute()
            else args.parent_selection.resolve().parent.parent / path
        )

    parent_bundle = resolved_path(selection["selected"]["bundle"])
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = resolve_launcher_runtime(
        RuntimeConfig(device="cuda", num_envs=32, world_size=8),
        global_minibatch_size=args.global_minibatch,
    )
    info = init_resolved_runtime(runtime)
    rank = info.rank
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device=runtime.device
    )
    p, _, model = initialize(args.teacher, c, "dense")
    parent = load(parent_bundle, c)
    model.distribution = copy.deepcopy(parent.distribution)
    model.distribution.actor.requires_grad_(True)
    model.distribution.rho.requires_grad_(True)
    model.distribution.reference.requires_grad_(False)
    opt = optimizer(model, args.actor_lr)
    groups = json.loads((args.registration / "groups.json").read_text())
    pilot_groups = [row["labels"] for row in groups["pilot"][rank::8]]
    continuation_groups = [row["labels"] for row in groups["continuation"][rank::8]]
    if args.smoke:
        pilot_groups = [
            [51400000 + group * 32 + rank * 4 + index for index in range(4)]
            for group in range(17)
        ]
    col = NativeCollector(c, p, pilot_groups.pop(0), horizon=8 if args.smoke else 545)
    rng = torch.Generator(device=runtime.device).manual_seed(42_100 + rank)
    shuffle = torch.Generator(device=runtime.device).manual_seed(42_200)
    iteration, updates, kl_streak = 0, 0, 0
    curves = []
    if args.resume is not None:
        saved = torch.load(
            args.resume / f"rank-{rank}.pt",
            map_location=runtime.device,
            weights_only=True,
        )
        if saved.get("fixture_only", False) != args.smoke:
            raise ValueError(
                "Smoke state cannot initialize an actual pilot or continuation"
            )
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        col.restore(saved["collector"])
        rng.set_state(saved["sampling_rng"].cpu())
        shuffle.set_state(saved["shuffle_rng"].cpu())
        torch.set_rng_state(saved["torch_cpu_rng"].cpu())
        torch.cuda.set_rng_state(saved["torch_cuda_rng"].cpu(), runtime.device)
        pilot_groups = saved["pilot_groups_remaining"]
        continuation_groups = saved["continuation_groups_remaining"]
        iteration, updates, kl_streak = (
            saved["iteration"],
            saved["updates"],
            saved["kl_streak"],
        )
        curves = saved["curves"]
        if args.stage == "pilot" and iteration != 2:
            raise ValueError(
                "Every pilot must start from the identical iteration-2 state"
            )
        expected_resume = 404 if args.total_iterations == 804 else 22
        if recovery is not None:
            expected_resume = recovery["iteration"]
        if args.stage == "continuation" and iteration != expected_resume:
            raise ValueError(f"Continuation must resume iteration {expected_resume}")
        if args.stage == "continuation" and (
            saved["global_minibatch"] != args.global_minibatch
            or saved["actor_lr"] != args.actor_lr
        ):
            raise ValueError(
                "Continuation must preserve the selected pilot hyperparameters"
            )
        if saved["parent_bundle_sha256"] != sha256(parent_bundle / "policy.pt"):
            raise ValueError("Resume state belongs to a different distilled parent")
        opt.param_groups[0]["lr"] = args.actor_lr
        opt.param_groups[1]["lr"] = args.actor_lr / 10
    wrapper = DistributedDataParallel(
        model, device_ids=[info.local_rank], broadcast_buffers=False
    )
    # Prime one identical autograd traversal before either fresh or restored work.
    # DDP rebuilds buckets from its first backward order; warmup and actor losses
    # otherwise establish different layouts on uninterrupted and resumed runs.
    # These two fixture backwards update no weights, optimizer, RNG, or simulator.
    prime_sku = torch.arange(1024, device=runtime.device) % 2000
    prime_features = p.features(torch.zeros(1024, 12, device=runtime.device), prime_sku)
    for _ in range(2):
        prime_outputs = wrapper(prime_features, prime_sku)
        sum(t.mean() for t in prime_outputs).backward()
        opt.zero_grad(set_to_none=True)
    target = {"warmup": 2, "pilot": 22, "continuation": args.total_iterations}[
        args.stage
    ]
    schedule = (
        [12, 22]
        if args.stage == "pilot"
        else yaml.safe_load(
            Path("configs/training/retail2000_ppo_techblog.yaml").read_text()
        )["validation_iterations"]
    )
    if args.smoke:
        target = 4
        schedule = [2]
    elif args.total_iterations == 804:
        schedule = [454, 504, 554, 604, 654, 704, 754, 804]
    cohorts = json.loads((args.parent_selection.parent / "cohorts.json").read_text())[
        "cohorts"
    ]
    references = resolved_path(selection["references"])
    parent_evaluation = resolved_path(selection["selected"]["evaluation"])
    status = "complete"
    while iteration < target:
        if time.perf_counter() - started >= args.max_seconds:
            status = "incomplete_budget"
            break
        wall_start_utc = time.time()
        start = time.perf_counter()
        remaining = (
            pilot_groups if args.stage != "continuation" else continuation_groups
        )
        batch = gather_rollout(
            collect(model, p, col, rng, 32 if args.smoke else 128, remaining)
        )
        torch.cuda.synchronize()
        collection_seconds = time.perf_counter() - start
        update_start = time.perf_counter()
        warmup = iteration < 2
        stopped = False
        stopping_kl = None
        statistics = []
        n = len(batch["returns"])
        steps_this_rollout = 0
        for _ in range(4):
            order = torch.randperm(n, device=runtime.device, generator=shuffle)
            for offset in range(0, n, args.global_minibatch):
                if time.perf_counter() - started >= args.max_seconds:
                    status = "incomplete_budget"
                    break
                local = args.global_minibatch // 8
                index = order[offset + rank * local : offset + (rank + 1) * local]
                if len(index) != local:
                    raise RuntimeError(
                        "Global minibatch partition lost or duplicated examples"
                    )
                sku = index % 2000
                b = minibatch(batch, index)
                result = wrapper(p.features(b["dynamic"], sku), sku)
                loss, local_stats = ppo_loss(result, b, p.q_scale[sku], warmup=warmup)
                if warmup:
                    # Complete DDP graph traversal but keep actor/spread Adam state empty.
                    loss = loss + sum(t.mean() * 0 for t in result[:4])
                stats = global_statistics(local_stats)
                if not torch.isfinite(stats).all():
                    raise RuntimeError("Nonfinite globally reduced PPO statistics")
                opt.zero_grad(set_to_none=True)
                if not warmup and stats[3] > 0.02:
                    stopping_kl = float(stats[3])
                    (loss * 0).backward()
                    opt.zero_grad(set_to_none=True)
                    stopped = True
                    break
                loss.backward()
                if warmup:
                    for parameter in model.distribution.actor.parameters():
                        parameter.grad = None
                    model.distribution.rho.grad = None
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 0.5, error_if_nonfinite=True
                )
                opt.step()
                updates += 1
                steps_this_rollout += 1
                statistics.append(torch.cat((stats, norm.detach()[None])))
            if stopped or status != "complete":
                break
        if status != "complete":
            break
        iteration += 1
        kl_streak = kl_streak + 1 if stopped else 0
        torch.cuda.synchronize()
        update_seconds = time.perf_counter() - update_start
        values = torch.stack(statistics).mean(0).tolist() if statistics else None
        moments = batch["diag_critic_moments"].sum(0)
        counts, target_sum, target_square_sum, error_sum, error_square_sum = (
            moments.unbind(-1)
        )
        target_variance = target_square_sum / counts - (target_sum / counts).square()
        error_variance = error_square_sum / counts - (error_sum / counts).square()
        explained_variance = 1 - error_variance / target_variance.clamp_min(1e-12)
        route_flows = batch["diag_flows"].sum(0)
        record = {
            "global_advantage_rms": float(batch["diag_advantage_rms"][0]),
            "critic_cohorts": [
                "slow",
                "quartile-1",
                "quartile-2",
                "quartile-3",
                "quartile-4",
            ],
            "critic_collection_return_mse": (error_square_sum / counts).tolist(),
            "critic_collection_explained_variance": explained_variance.tolist(),
            "route_requested_units": route_flows[0].tolist(),
            "route_accepted_units": route_flows[1].tolist(),
            "route_active_sku_days": route_flows[2].tolist(),
            "iteration": iteration,
            "wall_start_unix_seconds": wall_start_utc,
            "wall_end_unix_seconds": time.time(),
            "fixture_only": args.smoke,
            "critic_only": warmup,
            "global_minibatch": args.global_minibatch,
            "local_minibatch": args.global_minibatch // 8,
            "optimizer_steps": steps_this_rollout,
            "cumulative_optimizer_steps": updates,
            "sample_exposures": steps_this_rollout * args.global_minibatch,
            "collected_sku_transitions_lineage": iteration * 8192000,
            "collection_seconds": collection_seconds,
            "update_seconds": update_seconds,
            "rollout_update_seconds": collection_seconds + update_seconds,
            "kl_stopped": stopped,
            "stopping_joint_kl": stopping_kl,
            "kl_stop_streak": kl_streak,
            "mean_policy_mse_entropy_kl_clip_gradient": values,
            "learned_sigma": model.distribution.sigma().tolist(),
        }
        curves.append(record)
        if rank == 0:
            write_json(args.output / "curves.json", curves)
            print(json.dumps(record), flush=True)
        pilot_rejection = args.stage == "pilot" and kl_streak >= 3
        save = iteration == target or iteration in schedule or pilot_rejection
        if save:
            checkpoint = args.output / f"iteration-{iteration:03d}"
            if rank == 0:
                checkpoint.mkdir()
            dist.barrier()
            torch.save(
                {
                    "fixture_only": args.smoke,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "collector": col.snapshot(),
                    "sampling_rng": rng.get_state(),
                    "shuffle_rng": shuffle.get_state(),
                    "torch_cpu_rng": torch.get_rng_state(),
                    "torch_cuda_rng": torch.cuda.get_rng_state(runtime.device),
                    "pilot_groups_remaining": pilot_groups,
                    "continuation_groups_remaining": continuation_groups,
                    "iteration": iteration,
                    "updates": updates,
                    "kl_streak": kl_streak,
                    "curves": curves,
                    "global_minibatch": args.global_minibatch,
                    "actor_lr": args.actor_lr,
                    "parent_bundle_sha256": sha256(parent_bundle / "policy.pt"),
                },
                checkpoint / f"rank-{rank}.pt",
            )
            dist.barrier()
            if rank == 0:
                export(
                    checkpoint / "bundle",
                    GNNPolicy(p, copy.deepcopy(model.distribution)),
                    c,
                    {"stage": args.stage, "iteration": iteration, "seed": 42},
                )
            dist.barrier()
            if iteration in schedule and iteration > 2:
                policy = load(checkpoint / "bundle", c)
                evaluation = checkpoint / "development"
                _evaluate(
                    policy,
                    c,
                    policy.projection,
                    groups["development"],
                    evaluation,
                    rank,
                )
                qualification = None
                if rank == 0:
                    teacher = compare(evaluation, references / "teacher", cohorts)
                    incumbent = compare(evaluation, references / "incumbent", cohorts)
                    baseline = compare(
                        evaluation,
                        references / "baseline",
                        cohorts,
                        aggregate_margin=0.5,
                        subgroup_gates=False,
                    )
                    own_parent = compare(evaluation, parent_evaluation, cohorts)
                    if args.stage == "pilot":
                        passed = (
                            own_parent["service_pass"]
                            and teacher["service_pass"]
                            and baseline["service_pass"]
                            and own_parent["relative_cost_percent"] <= 1
                            and teacher["relative_cost_percent"] <= 1
                        )
                    else:
                        passed = (
                            teacher["service_pass"]
                            and incumbent["service_pass"]
                            and baseline["service_pass"]
                        )
                    qualification = {
                        "qualified": passed,
                        "teacher": teacher,
                        "incumbent": incumbent,
                        "baseline": baseline,
                        "parent": own_parent,
                        "stage": args.stage,
                        "iteration": iteration,
                        "policy_sha256": sha256(checkpoint / "bundle" / "policy.pt"),
                    }
                    write_json(checkpoint / "qualification.json", qualification)
                qualification = broadcast_object(qualification)
        if pilot_rejection:
            status = "rejected_three_consecutive_kl_stops"
            break
    if rank == 0:
        write_json(
            args.output / "completion.json",
            {
                "status": status,
                "stage": args.stage,
                "iteration": iteration,
                "target_iteration": target,
                "fixture_only": args.smoke,
                "elapsed_seconds": time.perf_counter() - started,
                "global_minibatch": args.global_minibatch,
                "actor_lr": args.actor_lr,
                "optimizer_steps": updates,
                "resume": str(args.resume) if args.resume else None,
                "recovery_of": str(args.resume.parent)
                if recovery is not None
                else None,
            },
        )
    dist.barrier()


if __name__ == "__main__":
    main()
