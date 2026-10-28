# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collect the fixed 128/128-episode uploaded-PPO distillation dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.distributed as dist
from inventory_lab.config import (
    RuntimeConfig,
    load_scenario_components,
    resolve_launcher_runtime,
)
from inventory_lab.distributed import init_resolved_runtime
from reference.artifacts import load_bundle, sha256, write_json
from reference.collector import NativeCollector


def main() -> None:
    """Assign one complete 32-environment group to each GPU, without regrouping."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = resolve_launcher_runtime(
        RuntimeConfig(device="cuda", num_envs=256, world_size=8)
    )
    info = init_resolved_runtime(runtime)
    if info.rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    groups = json.loads((args.registration / "groups.json").read_text())
    partition = "train" if info.rank < 4 else "validation"
    index = info.rank % 4
    group = groups[f"distillation_{partition}"][index]
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device=runtime.device
    )
    projection, teacher, _ = load_bundle(args.teacher, components)
    teacher.requires_grad_(False)
    col = NativeCollector(components, projection, group["labels"])
    rng_seed = 42_500 + info.rank
    generator = torch.Generator(device=runtime.device).manual_seed(rng_seed)
    write_json(
        args.output / f"{partition}-{index}-registration.json",
        {
            "group": group,
            "rank": info.rank,
            "sampling_seed": rng_seed,
            "sampling_owner": "teacher stochastic gates then quantities; deterministic groups do not sample",
            "teacher_sha256": sha256(args.teacher / "policy.pt"),
            "training_horizon": 545,
        },
    )
    streams = {name: hashlib.sha256() for name in ("demand", "lead_time")}
    dynamic = torch.empty(545, 32, 2000, 12, dtype=torch.float32, device=runtime.device)
    with torch.no_grad():
        for day in range(545):
            if time.perf_counter() - started > args.max_seconds:
                raise TimeoutError("Teacher collection allocation forecast exhausted")
            dynamic[day].copy_(projection.dynamic(col.state))
            features = projection.features(dynamic[day])
            request = (
                teacher.sample(features, generator)[0]
                if group["teacher_mode"] == "stochastic"
                else teacher.decode(features)
            )
            if not torch.isfinite(request).all() or not (request >= 0).all():
                raise RuntimeError(
                    f"Teacher produced invalid requests in {partition} group {index}, day {day}"
                )
            col.advance(projection.native(request), stream=streams)
    destination = args.output / f"{partition}-{index}.pt"
    torch.save(dynamic.cpu(), destination)
    write_json(
        args.output / f"{partition}-{index}.json",
        {
            "dynamic_sha256": sha256(destination),
            "shape": list(dynamic.shape),
            "dtype": str(dynamic.dtype),
            "group": group,
            "sampling_seed": rng_seed,
            "streams": {name: digest.hexdigest() for name, digest in streams.items()},
            "native_accounting": col.audit(),
            "elapsed_seconds": time.perf_counter() - started,
        },
    )
    print(f"Saved {partition} group {index}: 32 x 545 native days", flush=True)
    dist.barrier()
    if info.rank == 0:
        write_json(
            args.output / "complete.json",
            {
                "train_episodes": 128,
                "validation_episodes": 128,
                "horizon": 545,
                "groups_per_partition": 4,
                "deterministic_groups_per_partition": 3,
                "stochastic_groups_per_partition": 1,
                "group_size": 32,
                "registration_sha256": sha256(args.registration / "groups.json"),
                "teacher_sha256": sha256(args.teacher / "policy.pt"),
                "files": {
                    path.name: sha256(path) for path in sorted(args.output.glob("*.pt"))
                },
            },
        )


if __name__ == "__main__":
    main()
