# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure communication separately from a fixed-shape DDP backward pass."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.distributed as dist
from inventory_lab.config import RuntimeConfig, resolve_launcher_runtime
from inventory_lab.distributed import init_resolved_runtime
from torch.nn.parallel import DistributedDataParallel

from common.policy_bundle import load_policy_bundle


def main() -> None:
    """Profile a fixed DDP workload and gradient-sized communication payload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--world-size", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    runtime = resolve_launcher_runtime(
        RuntimeConfig(device="cuda", num_envs=32, world_size=args.world_size)
    )
    init_resolved_runtime(runtime)
    model, _ = load_policy_bundle(args.checkpoint, device=runtime.device)
    data = torch.load(
        args.dataset / f"train-rank-{runtime.rank:03d}.pt",
        weights_only=True,
        map_location="cpu",
        mmap=True,
    )
    raw = data["features"][:128].to(runtime.device)
    training_model = DistributedDataParallel(
        model, device_ids=[runtime.local_rank], broadcast_buffers=False
    )

    def operation() -> None:
        """Run one synthetic forward/backward without changing model parameters."""
        model.zero_grad(set_to_none=True)
        sum(value.square().mean() for value in training_model(raw)).backward()

    for _ in range(3):
        operation()
    torch.cuda.synchronize()
    dist.barrier()
    start = time.perf_counter()
    for _ in range(10):
        operation()
    torch.cuda.synchronize()
    backward_ms = (time.perf_counter() - start) * 1000 / 10
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profile:
        operation()
        torch.cuda.synchronize()
    communication = [
        {
            "name": event.key,
            "calls": event.count,
            "self_cpu_us": event.self_cpu_time_total,
            "self_cuda_us": event.self_device_time_total,
        }
        for event in profile.key_averages()
        if "nccl" in event.key.lower() or "allreduce" in event.key.lower()
    ]
    gradient_elements = sum(parameter.numel() for parameter in model.parameters())
    payload = torch.zeros(gradient_elements, device=runtime.device)
    for _ in range(10):
        dist.all_reduce(payload)
    torch.cuda.synchronize()
    dist.barrier()
    start = time.perf_counter()
    for _ in range(100):
        dist.all_reduce(payload)
    torch.cuda.synchronize()
    allreduce_ms = (time.perf_counter() - start) * 1000 / 100
    local_rows = len(raw)
    global_rows = torch.tensor(local_rows, device=runtime.device)
    dist.all_reduce(global_rows)
    report = {
        "rank": runtime.rank,
        "world_size": runtime.world_size,
        "local_training_rows": local_rows,
        "global_sku_minibatch": int(global_rows) * model.actor.num_skus,
        "synthetic_loss_forward_backward_ddp_ms": backward_ms,
        "gradient_sized_allreduce_bytes": payload.numel() * payload.element_size(),
        "gradient_sized_allreduce_ms": allreduce_ms,
        "communication_profile_events_not_additive": communication,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "optimizer_steps": 0,
        "purpose": "Separate communication timing; no trained parameters changed",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"rank-{runtime.rank:03d}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    if runtime.rank == 0:
        print(json.dumps(report), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
