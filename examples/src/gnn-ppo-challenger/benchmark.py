# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded eight-rank numerical validation and production-shaped cost forecast."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from distillation import EffectiveActor
from inventory_lab.config import (
    RuntimeConfig,
    load_scenario_components,
    resolve_launcher_runtime,
)
from inventory_lab.distributed import allreduce_mean, init_resolved_runtime
from numerics import (
    ActorCritic,
    global_statistics,
    initialize,
    joint_kl,
    optimizer,
    ppo_loss,
)
from reference.artifacts import write_json
from reference.collector import NativeCollector
from reference.evaluation import evaluate
from rollout import collect, gather_rollout, minibatch
from torch.nn.parallel import DistributedDataParallel


def _synchronize() -> None:
    """Synchronize only at explicit timing boundaries."""
    torch.cuda.synchronize()
    dist.barrier()


def _hook(state: dict[str, float], bucket):
    """Observe host elapsed collective completion while preserving DDP averaging."""
    started = time.perf_counter()
    future = dist.all_reduce(bucket.buffer(), async_op=True).get_future()

    def finish(result):
        """Normalize one summed full-gradient bucket and record completion latency."""
        state["seconds"] += time.perf_counter() - started
        state["calls"] += 1
        return result.value()[0] / dist.get_world_size()

    return future.then(finish)


def _numerical_check(
    model: ActorCritic,
    wrapper: DistributedDataParallel,
    p,
    batch: dict[str, torch.Tensor],
    rank: int,
    world: int,
    output: Path,
) -> None:
    """Compare the same saved global FP32 update with a single-process reference."""
    initial = copy.deepcopy(model.state_dict())
    reference = copy.deepcopy(model)
    global_index = torch.randperm(
        len(batch["returns"]),
        device=p.q_scale.device,
        generator=torch.Generator(device=p.q_scale.device).manual_seed(42_201),
    )[:8192]
    if global_index.unique().numel() != 8192:
        raise RuntimeError("Logical minibatch contains duplicate transitions")
    index = global_index[rank * 1024 : (rank + 1) * 1024]
    local = minibatch(batch, index)
    sku = index % 2000
    opt = optimizer(model)
    loss, statistics = ppo_loss(
        wrapper(p.features(local["dynamic"], sku), sku), local, p.q_scale[sku]
    )
    global_stats = global_statistics(statistics)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gradients = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is not None
    }
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 0.5, error_if_nonfinite=True
    )
    opt.step()
    full = minibatch(batch, global_index)
    all_sku = global_index % 2000
    ref_opt = optimizer(reference)
    ref_loss, ref_stats = ppo_loss(
        reference(p.features(full["dynamic"], all_sku), all_sku),
        full,
        p.q_scale[all_sku],
    )
    ref_opt.zero_grad(set_to_none=True)
    ref_loss.backward()
    errors = {}
    for name, parameter in reference.named_parameters():
        if name in gradients:
            torch.testing.assert_close(
                gradients[name], parameter.grad, rtol=4e-4, atol=3e-5
            )
            errors[name] = float((gradients[name] - parameter.grad).abs().max())
    ref_norm = torch.nn.utils.clip_grad_norm_(
        reference.parameters(), 0.5, error_if_nonfinite=True
    )
    ref_opt.step()
    torch.testing.assert_close(global_stats, ref_stats, rtol=4e-4, atol=3e-5)
    torch.testing.assert_close(norm, ref_norm, rtol=4e-4, atol=3e-5)
    max_update = 0.0
    for name, tensor in model.state_dict().items():
        expected = reference.state_dict()[name]
        torch.testing.assert_close(tensor, expected, rtol=4e-4, atol=3e-5)
        if tensor.dtype.is_floating_point:
            max_update = max(max_update, float((tensor - expected).abs().max()))
    stop = (
        global_statistics(
            torch.tensor(0.2 if rank == world - 1 else 0.0, device=p.q_scale.device)
        )
        > 0.02
    )
    if not bool(stop):
        raise RuntimeError("Global KL stop did not propagate to every rank")
    replica = next(model.parameters()).detach().clone()
    torch.testing.assert_close(replica, allreduce_mean(replica), rtol=4e-6, atol=1e-6)
    write_json(
        output / f"distributed-check-rank{rank}.json",
        {
            "passed": True,
            "global_batch": 8192,
            "local_batch": 1024,
            "gradient_errors": errors,
            "maximum_update_error": max_update,
            "rtol": 4e-4,
            "atol": 3e-5,
            "kl_stop_synchronized": True,
            "gradient_norm": float(norm),
            "reference_gradient_norm": float(ref_norm),
        },
    )
    model.load_state_dict(initial)


def _time_steps(
    model: ActorCritic,
    wrapper: DistributedDataParallel,
    p,
    batch: dict[str, torch.Tensor],
    global_batch: int,
    steps: int,
    rank: int,
    world: int,
    deadline: float,
    hook_state: dict[str, float],
) -> dict[str, object]:
    """Time complete logical updates including features, wrapper, critic and DDP.

    Profile-only optimizer rates are zero: Adam moments and all forward/backward,
    clipping, collective and step kernels execute, while a shared saved rollout
    remains an on-policy numerical fixture across all shape/backend timings.
    No profile state is eligible for distillation or pilot initialization.
    """
    opt = optimizer(model)
    for group in opt.param_groups:
        group["lr"] = 0.0
    generator = torch.Generator(device=p.q_scale.device).manual_seed(42_200)
    n = len(batch["returns"])
    order = torch.randperm(n, device=p.q_scale.device, generator=generator)
    local_size = global_batch // world
    local_times = []
    stats = []
    hook_state["seconds"] = 0
    hook_state["calls"] = 0
    torch.cuda.reset_peak_memory_stats()
    _synchronize()
    start = time.perf_counter()
    for step in range(steps + 10):
        if time.perf_counter() >= deadline:
            raise TimeoutError("Correctness/profile allowance exhausted")
        if step == 10:
            _synchronize()
            start = time.perf_counter()
            hook_state["seconds"] = 0
            hook_state["calls"] = 0
        offset = (step % (n // global_batch)) * global_batch
        if step and offset == 0:
            order = torch.randperm(n, device=p.q_scale.device, generator=generator)
        index = order[offset + rank * local_size : offset + (rank + 1) * local_size]
        sku = index % 2000
        b = minibatch(batch, index)
        before = time.perf_counter()
        result = wrapper(p.features(b["dynamic"], sku), sku)
        loss, local_stats = ppo_loss(result, b, p.q_scale[sku])
        combined = global_statistics(local_stats)
        if not torch.isfinite(combined).all():
            raise RuntimeError("Nonfinite profile statistics")
        if combined[3] > 0.02:
            raise RuntimeError(
                "Zero-LR profile unexpectedly diverged from its saved distribution"
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 0.5, error_if_nonfinite=True
        )
        opt.step()
        if step >= 10:
            local_times.append(time.perf_counter() - before)
            stats.append(torch.cat((combined, norm[None])))
    _synchronize()
    elapsed = time.perf_counter() - start
    all_elapsed = [None] * world
    dist.all_gather_object(all_elapsed, elapsed)
    return {
        "backend": model.distribution.actor.backend,
        "global_minibatch": global_batch,
        "local_minibatch": local_size,
        "timed_optimizer_steps": steps,
        "warmup_steps": 10,
        "wall_seconds": elapsed,
        "all_rank_seconds": all_elapsed,
        "optimizer_steps_per_second": steps / elapsed,
        "global_sku_exposures_per_second": steps * global_batch / elapsed,
        "memory_peak_bytes": torch.cuda.max_memory_allocated(),
        "collective_bucket_host_seconds": hook_state["seconds"],
        "collective_bucket_calls": hook_state["calls"],
        "mean_step_host_seconds": sum(local_times) / len(local_times),
        "mean_statistics": torch.stack(stats).mean(0).tolist(),
        "learning_rates": "zero, timing fixture only",
    }


def main() -> None:
    """Profile one synchronized eight-GPU policy inside a finite allocation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/training/gnn_ppo_challenger.yaml")
    )
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    deadline = started + args.max_seconds
    configuration = yaml.safe_load(args.config.read_text())
    torch.set_num_threads(configuration["cpu_threads_per_rank"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    resolved = resolve_launcher_runtime(
        RuntimeConfig.model_validate(configuration["runtime"])
    )
    info = init_resolved_runtime(resolved)
    rank, world = info.rank, info.world_size
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    c = load_scenario_components(
        "retail_10n_2000sku_v1",
        catalog_root="configs/scenarios",
        device=resolved.device,
    )
    p, teacher, model = initialize(args.teacher, c, "dense")
    col = NativeCollector(
        c, p, list(range(51_100_000 + rank * 4, 51_100_004 + rank * 4))
    )
    with torch.no_grad():
        calibration = []
        for _ in range(8):
            calibration.append(p(col.state))
            col.advance(p.native(teacher.decode(calibration[-1])))
        calibration = torch.cat(calibration).reshape(-1, 635)
        model.distribution.actor.fit_normalization(calibration)
        # Rank-zero training-fixture statistics define identical graph buffers.
        for buffer in model.buffers():
            dist.broadcast(buffer, 0)
    del calibration
    # A disposable constant-quantity fixture prevents untrained positive feedback.
    # It is never the seed-42 distillation initialization or an eligible policy.
    with torch.no_grad():
        model.distribution.actor.quantities.weight.zero_()
        model.distribution.actor.quantities.bias.zero_()
    wrapper = DistributedDataParallel(
        model, device_ids=[info.local_rank], broadcast_buffers=False
    )
    hook_state = {"seconds": 0.0, "calls": 0.0}
    wrapper.register_comm_hook(hook_state, _hook)
    rng = torch.Generator(device=resolved.device).manual_seed(42_100 + rank)
    groups = [list(range(51_100_032 + rank * 4, 51_100_036 + rank * 4))]
    _synchronize()
    collection_start = time.perf_counter()
    batch = gather_rollout(collect(model, p, col, rng, 128, groups))
    _synchronize()
    collection_seconds = time.perf_counter() - collection_start
    torch.save(
        {
            "batch": {key: value[:8192].cpu() for key, value in batch.items()},
            "model": model.state_dict(),
            "collector": col.snapshot(),
            "sampling_rng": rng.get_state(),
        },
        args.output / f"saved-check-rank{rank}.pt",
    )
    if rank == 0:
        torch.save(batch, args.output / "production-rollout.pt")
    _numerical_check(model, wrapper, p, batch, rank, world, args.output)
    if rank == 0:
        print("Eight-rank saved-batch update equivalence passed", flush=True)
    # Verify arbitrary-SKU dense/PyG equivalence on the actual saved GPU data.
    idx = torch.arange(1024, device=resolved.device)
    x = p.features(batch["dynamic"][idx], idx % 2000)
    dense_actor = model.distribution.actor
    pyg_actor = copy.deepcopy(dense_actor)
    pyg_actor.backend = "pyg"
    for a, b in zip(dense_actor(x), pyg_actor(x)):
        torch.testing.assert_close(a, b, rtol=4e-4, atol=3e-5)
    sum(v.square().mean() for v in dense_actor(x)).backward()
    sum(v.square().mean() for v in pyg_actor(x)).backward()
    # Clear gradients from the update-equivalence test before backend comparison.
    dense_actor.zero_grad(set_to_none=True)
    pyg_actor.zero_grad(set_to_none=True)
    sum(v.square().mean() for v in dense_actor(x)).backward()
    sum(v.square().mean() for v in pyg_actor(x)).backward()
    for a, b in zip(dense_actor.parameters(), pyg_actor.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=4e-4, atol=3e-5)
    del pyg_actor, x
    results = []
    for backend in ("dense", "pyg"):
        model.distribution.actor.backend = backend
        for size in (8192, 32768, 65536):
            result = _time_steps(
                model, wrapper, p, batch, size, 100, rank, world, deadline, hook_state
            )
            results.append(result)
            write_json(args.output / f"profiles-rank{rank}.json", results)
            if rank == 0:
                print(json.dumps(result), flush=True)
    fastest = min(
        ("dense", "pyg"),
        key=lambda name: sum(
            max(r["all_rank_seconds"]) for r in results if r["backend"] == name
        ),
    )
    model.distribution.actor.backend = fastest
    complete = []
    for size in (8192, 32768, 65536):
        result = _time_steps(
            model,
            wrapper,
            p,
            batch,
            size,
            32_768_000 // size,
            rank,
            world,
            deadline,
            hook_state,
        )
        result["collection_and_gather_seconds"] = collection_seconds
        result["rollout_update_seconds"] = (
            max(result["all_rank_seconds"]) + collection_seconds
        )
        complete.append(result)
        write_json(args.output / f"full-updates-rank{rank}.json", complete)
        if rank == 0:
            print("full update " + json.dumps(result), flush=True)
    # Complete teacher rollout starts from an independent physical initial state.
    col.reset(list(range(51_110_000 + rank * 4, 51_110_004 + rank * 4)))
    # Explicit full-shape physical cutoff and exact rank-specific resume.
    with torch.no_grad():
        while col.day < 545:
            col.advance(p.native(teacher.decode(p(col.state))))
        snapshot = col.snapshot()
        col.reset(groups.pop(0))
        before = col.snapshot()
        action = p.native(teacher.decode(p(col.state)))
        expected = col.advance(action)[0].clone()
        col.restore(before)
        actual = col.advance(action)[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    write_json(
        args.output / f"reset-resume-rank{rank}.json",
        {
            "crossed_horizon": 545,
            "pre_reset_day": snapshot["day"],
            "post_reset_day": col.day,
            "reward_replay_exact": True,
        },
    )
    _synchronize()
    evaluation_start = time.perf_counter()

    def policy(state):
        """Decode the fixture while preserving full native evaluation groups."""
        return p.native(model.distribution.decode(p(state)))

    labels = list(range(51_200_000 + rank * 32, 51_200_032 + rank * 32))
    evaluate(c, p, policy, labels, args.output / f"evaluation-rank{rank}")
    _synchronize()
    eval_seconds = time.perf_counter() - evaluation_start
    write_json(
        args.output / f"completion-rank{rank}.json",
        {
            "elapsed_seconds": time.perf_counter() - started,
            "evaluation_one_wave_seconds": eval_seconds,
            "backend": fastest,
            "collection_seconds": collection_seconds,
            "full_updates": complete,
            "not_policy_quality": True,
        },
    )
    # Profile the fixed distillation shape separately from critic/PPO work.
    student = EffectiveActor(copy.deepcopy(model.distribution))
    distill_ddp = DistributedDataParallel(
        student, device_ids=[info.local_rank], broadcast_buffers=False
    )
    distill_opt = torch.optim.Adam(student.distribution.actor.parameters(), lr=0.0)
    shuffled = torch.Generator(device=resolved.device).manual_seed(42_300)
    _synchronize()
    train_start = time.perf_counter()
    for iteration in range(110):
        index = torch.randint(
            len(batch["returns"]), (1024,), generator=shuffled, device=resolved.device
        )
        sku = index % 2000
        features = p.features(batch["dynamic"][index], sku)
        with torch.no_grad():
            target = teacher.parameters_at(features, sku)
        output = distill_ddp(features, sku)
        loss = joint_kl(target, output).mean()
        distill_opt.zero_grad(set_to_none=True)
        loss.backward()
        distill_opt.step()
        if iteration == 9:
            _synchronize()
            train_start = time.perf_counter()
    _synchronize()
    distill_step_seconds = (time.perf_counter() - train_start) / 100
    _synchronize()
    validation_start = time.perf_counter()
    with torch.no_grad():
        for iteration in range(100):
            index = torch.randint(
                len(batch["returns"]),
                (8192,),
                generator=shuffled,
                device=resolved.device,
            )
            sku = index % 2000
            features = p.features(batch["dynamic"][index], sku)
            target = teacher.parameters_at(features, sku)
            prediction = student(features, sku)
            diagnostic = joint_kl(target, prediction).sum()
        torch.cuda.synchronize()
    _synchronize()
    validation_step_seconds = (time.perf_counter() - validation_start) / 100
    write_json(
        args.output / f"distillation-profile-rank{rank}.json",
        {
            "training_step_seconds": distill_step_seconds,
            "validation_batch_seconds": validation_step_seconds,
            "training_local_batch": 1024,
            "validation_local_batch": 8192,
            "training_steps": 100000,
            "validation_passes": 20,
            "validation_examples": 139520000,
            "diagnostic_checksum": float(diagnostic),
            "fixture_only": True,
        },
    )
    dist.barrier()


if __name__ == "__main__":
    main()
