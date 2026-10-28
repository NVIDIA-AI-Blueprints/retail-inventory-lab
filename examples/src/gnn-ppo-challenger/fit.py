# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One fixed seed-42 distributed distillation fit, with full validation every 5,000 steps."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.distributed as dist
from distillation import EffectiveActor, diagnostics
from inventory_lab.config import (
    RuntimeConfig,
    load_scenario_components,
    resolve_launcher_runtime,
)
from inventory_lab.distributed import allreduce_sum, init_resolved_runtime
from numerics import initialize, joint_kl
from reference.artifacts import sha256, write_json
from torch.nn.parallel import DistributedDataParallel


def _load_partition(directory: Path, partition: str, device: str) -> torch.Tensor:
    """Verify immutable dynamic shards and reconstruct rank-replicated FP32 data."""
    manifest = json.loads((directory / "complete.json").read_text())
    parts = []
    for index in range(4):
        path = directory / f"{partition}-{index}.pt"
        if sha256(path) != manifest["files"][path.name]:
            raise ValueError(f"Dataset hash mismatch: {path.name}")
        part = torch.load(path, map_location="cpu", weights_only=True)
        if part.shape != (545, 32, 2000, 12) or part.dtype != torch.float32:
            raise ValueError("Unexpected teacher-data shape or precision")
        parts.append(part.reshape(-1, 12).to(device))
    return torch.cat(parts)


@torch.no_grad()
def _validate(
    student: EffectiveActor,
    teacher,
    projection,
    validation: torch.Tensor,
    rank: int,
    world: int,
) -> dict[str, object]:
    """Evaluate every validation SKU example; aggregate sample-weighted diagnostics."""
    total = torch.zeros(5, device=validation.device, dtype=torch.float64)
    route = torch.zeros(12, 4, device=validation.device, dtype=torch.float64)
    cohort = torch.zeros(4, 5, device=validation.device, dtype=torch.float64)
    demand = projection.q_scale
    boundaries = torch.quantile(
        demand, torch.tensor([0.25, 0.5, 0.75], device=demand.device)
    )
    classes = torch.bucketize(demand, boundaries)
    for offset in range(rank * 8192, len(validation), world * 8192):
        end = min(offset + 8192, len(validation))
        index = torch.arange(offset, end, device=validation.device)
        sku = index % 2000
        x = projection.features(validation[index], sku)
        expected = teacher.parameters_at(x, sku)
        actual = student(x, sku)
        values = diagnostics(expected, actual, projection.q_scale[sku])
        total[:4] += values.double().sum(0)
        total[4] += len(index)
        tlp, tlq, tmu, tsd = expected
        slp, slq, smu, ssd = actual
        normal = (
            (ssd / tsd).log()
            + (tsd.square() + (tmu - smu).square()) / (2 * ssd.square())
            - 0.5
        )
        gate = tlp.exp() * (tlp - slp) + tlq.exp() * (tlq - slq)
        route += (
            torch.stack(
                (
                    gate,
                    tlp.exp() * normal,
                    ((tlp >= tlq) != (slp >= slq)).float(),
                    (tmu - smu).abs(),
                ),
                -1,
            )
            .double()
            .sum(0)
        )
        cohort.index_add_(
            0,
            classes[sku],
            torch.cat(
                (
                    values.double(),
                    torch.ones(
                        len(values), 1, device=values.device, dtype=torch.float64
                    ),
                ),
                -1,
            ),
        )
    total, route, cohort = (
        allreduce_sum(total),
        allreduce_sum(route),
        allreduce_sum(cohort),
    )
    if not torch.isfinite(total).all():
        raise RuntimeError("Nonfinite full-validation diagnostics")
    return {
        "joint_teacher_student_kl": float(total[0] / total[4]),
        "gate_disagreement_fraction": float(total[1] / total[4]),
        "conditional_quantity_mae_units": float(total[2] / total[4]),
        "requested_quantity_mae_units": float(total[3] / total[4]),
        "sku_examples": int(total[4]),
        "route_gate_kl_quantity_kl_disagreement_effective_location_mae": (
            route / total[4]
        ).tolist(),
        "demand_quartile_sums_then_counts": cohort.tolist(),
        "demand_quartile_boundaries": boundaries.tolist(),
    }


def main() -> None:
    """Fit the preregistered parent once; checkpoints remain unqualified candidates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--total-steps", type=int, choices=[100000, 200000], default=100000
    )
    args = parser.parse_args()
    if args.total_steps == 200000 and args.resume is None:
        raise ValueError("Extension must resume the same optimizer and sampling state")
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = resolve_launcher_runtime(
        RuntimeConfig(device="cuda", num_envs=32, world_size=8),
        global_minibatch_size=8192,
    )
    info = init_resolved_runtime(runtime)
    rank, world = info.rank, info.world_size
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device=runtime.device
    )
    p, teacher, system = initialize(args.teacher, c, "dense")
    train = _load_partition(args.dataset, "train", runtime.device)
    validation = _load_partition(args.dataset, "validation", runtime.device)
    generator = torch.Generator(device=runtime.device).manual_seed(42_301)
    calibration_index = torch.randperm(
        len(train), generator=generator, device=runtime.device
    )[:8192]
    calibration = p.features(train[calibration_index], calibration_index % 2000)
    system.distribution.actor.fit_normalization(calibration)
    actor = EffectiveActor(system.distribution)
    wrapper = DistributedDataParallel(
        actor, device_ids=[info.local_rank], broadcast_buffers=False
    )
    opt = torch.optim.Adam(actor.distribution.actor.parameters(), lr=3e-4)
    step, epoch, offset = 0, 0, 0
    curves = []
    if args.resume is not None:
        saved = torch.load(args.resume, map_location=runtime.device, weights_only=True)
        actor.load_state_dict(saved["actor"])
        opt.load_state_dict(saved["optimizer"])
        step, epoch, offset = saved["step"], saved["epoch"], saved["offset"]
        if step != 100000:
            raise ValueError("Only the planned 100,000-step continuation is supported")
        curves = saved["curves"]
    with torch.no_grad():
        target = teacher.parameters_at(calibration, calibration_index % 2000)
        initial = actor(calibration, calibration_index % 2000)
        calibration_kl = float(joint_kl(target, initial).mean())
    if rank == 0:
        write_json(
            args.output / "calibration.json",
            {
                "seed": 42_301,
                "training_examples": 8192,
                "gate_weight": 1.0,
                "quantity_weight": 1.0,
                "rule": "Use the exact joint teacher-to-student KL decomposition in natural units; both coefficients are one. Verify finite KL on the single fixed training calibration batch, with no validation-weight tuning.",
                "initial_joint_kl": calibration_kl,
                "spread_frozen": True,
                "normalization_training_only": True,
                "teacher_sha256": sha256(args.teacher / "policy.pt"),
            },
        )
        write_json(
            args.output / "graph-manifest.json", actor.distribution.actor.manifest
        )
    shuffle = torch.Generator(device=runtime.device).manual_seed(42_300 + epoch)
    permutation = torch.randperm(len(train), generator=shuffle, device=runtime.device)
    period_start = time.perf_counter()
    losses = torch.zeros(2, device=runtime.device, dtype=torch.float64)
    while step < args.total_steps:
        if time.perf_counter() - started >= args.max_seconds:
            raise TimeoutError(
                "Finite distillation allowance exhausted; do not report a fitted parent"
            )
        if offset + 8192 > len(train):
            epoch += 1
            offset = 0
            shuffle.manual_seed(42_300 + epoch)
            permutation = torch.randperm(
                len(train), generator=shuffle, device=runtime.device
            )
        index = permutation[offset + rank * 1024 : offset + (rank + 1) * 1024]
        sku = index % 2000
        x = p.features(train[index], sku)
        with torch.no_grad():
            target = teacher.parameters_at(x, sku)
        predicted = wrapper(x, sku)
        loss = joint_kl(target, predicted).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite distillation loss; fixed parent fit failed")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        offset += 8192
        lr = 3e-5 + 0.5 * (3e-4 - 3e-5) * (
            1 + math.cos(math.pi * min(step, 100000) / 100000)
        )
        for group in opt.param_groups:
            group["lr"] = lr
        losses[0] += loss.detach().double()
        losses[1] += 1
        if step % 5000 == 0:
            torch.cuda.synchronize()
            train_seconds = time.perf_counter() - period_start
            validation_start = time.perf_counter()
            metrics = _validate(actor, teacher, p, validation, rank, world)
            reduced = allreduce_sum(losses)
            edge_grad = actor.distribution.actor.message_gate.weight.grad
            with torch.no_grad():
                _, edge_features, _, _ = actor.distribution.actor._view(calibration)
                probabilities = actor.distribution.actor.message_gate(
                    edge_features
                ).sigmoid()
            record = {
                "step": step,
                "optimizer_steps": step,
                "global_sku_exposures": step * 8192,
                "learning_rate": lr,
                "training_kl": float(reduced[0] / reduced[1]),
                "training_period_seconds": train_seconds,
                "validation_seconds": time.perf_counter() - validation_start,
                "edge_gate_gradient_norm": float(edge_grad.norm()),
                "edge_gate_saturated_fraction": float(
                    ((probabilities < 0.01) | (probabilities > 0.99)).float().mean()
                ),
                **metrics,
            }
            curves.append(record)
            if rank == 0:
                torch.save(
                    {
                        "actor": actor.state_dict(),
                        "optimizer": opt.state_dict(),
                        "step": step,
                        "epoch": epoch,
                        "offset": offset,
                        "curves": curves,
                        "critic": system.critic.state_dict(),
                        "projection": p.state_dict(),
                        "model_seed": 42,
                        "teacher_sha256": sha256(args.teacher / "policy.pt"),
                        "shuffle_seed_rule": "42300 + epoch; last incomplete 2048 examples dropped per completed permutation",
                        "dataset_manifest_sha256": sha256(
                            args.dataset / "complete.json"
                        ),
                    },
                    args.output / f"step-{step:06d}.pt",
                )
                write_json(args.output / "curves.json", curves)
                print(json.dumps(record), flush=True)
            losses.zero_()
            period_start = time.perf_counter()
    if rank == 0:
        write_json(
            args.output / "complete.json",
            {
                "steps": step,
                "model_seed": 42,
                "candidate_qualified": False,
                "best_validation_step": min(
                    curves, key=lambda row: row["joint_teacher_student_kl"]
                )["step"],
                "elapsed_seconds": time.perf_counter() - started,
            },
        )
    dist.barrier()


if __name__ == "__main__":
    main()
