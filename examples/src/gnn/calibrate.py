# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fit two global head intercepts on fixed training data after imitation.

The backbone, critic, observations, distribution and action bounds stay frozen.
Gate calibration minimizes training BCE over eligible routes. Quantity calibration
minimizes the original positive-request squared logit error. The same two scalar
adjustments can be applied to matched GNN and MLP parents.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.distributed as dist
from inventory_lab.config import RuntimeConfig, resolve_launcher_runtime
from inventory_lab.distributed import init_resolved_runtime
from torch.nn import functional as F

from common.evaluation import sha256, write_json
from common.gated_mlp_policy.model import GatedActorCritic
from common.policy_bundle import load_policy_bundle, save_policy_bundle
from imitation.training import ImitationDataset, imitation_metrics


def _global_sum(value: torch.Tensor) -> torch.Tensor:
    """Sum over the active Torch group, including offline CPU/Gloo workers."""
    if not dist.is_initialized():
        return value
    result = value.clone()
    dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return result


@torch.no_grad()
def _fit_intercepts(
    model: GatedActorCritic, data: ImitationDataset, rows_per_batch: int
) -> dict[str, float | int]:
    """Solve two scalar convex objectives using training observations on all ranks."""
    logits, labels = [], []
    quantity_moments = data.features.new_zeros(3, dtype=torch.float64)
    for start in range(0, len(data), rows_per_batch):
        requests = data.requests[start : start + rows_per_batch]
        gates, locations, _ = model(data.features[start : start + rows_per_batch])
        positive = requests > 0
        logits.append(gates[:, model.eligible_mask].flatten())
        labels.append(positive[:, model.eligible_mask].flatten())
        ratios = torch.where(positive, requests / model.bounds, 0.5)
        residual = (torch.logit(ratios) - locations)[positive].double()
        quantity_moments += torch.stack(
            (
                residual.sum(),
                residual.square().sum(),
                residual.new_tensor(residual.numel()),
            )
        )
    gate_logits = torch.cat(logits)
    gate_targets = torch.cat(labels).float()
    del logits, labels
    counts = _global_sum(
        torch.stack(
            (
                gate_targets.double().sum(),
                gate_targets.new_tensor(gate_targets.numel(), dtype=torch.float64),
            )
        )
    )
    quantity_moments = _global_sum(quantity_moments)
    positives, examples = counts.tolist()
    if not 0 < positives < examples or not bool(quantity_moments[2] > 0):
        raise ValueError(
            "Head calibration requires both gate classes and positive quantities"
        )

    def residual_at(bias: float) -> float:
        """Return the global gate-intercept derivative before division by count."""
        probability_sum = (gate_logits + bias).sigmoid().double().sum()
        return float(_global_sum(probability_sum)) - positives

    lower, upper = -20.0, 20.0
    if not residual_at(lower) < 0 < residual_at(upper):
        raise ValueError(
            "The fixed calibration bracket does not contain the BCE optimum"
        )
    for _ in range(30):
        midpoint = (lower + upper) / 2
        if residual_at(midpoint) > 0:
            upper = midpoint
        else:
            lower = midpoint
    gate_bias = (lower + upper) / 2
    quantity_bias = float(quantity_moments[0] / quantity_moments[2])
    gate_losses = []
    for bias in (0.0, gate_bias):
        total = (
            F.binary_cross_entropy_with_logits(
                gate_logits + bias, gate_targets, reduction="none"
            )
            .double()
            .sum()
        )
        gate_losses.append(float(_global_sum(total)) / examples)
    quantity_before = float(quantity_moments[1] / quantity_moments[2])
    quantity_after = quantity_before - quantity_bias**2
    if gate_losses[1] > gate_losses[0] + 1e-7 or quantity_after < -1e-7:
        raise RuntimeError("Scalar training calibration did not minimize its objective")
    model.actor.gate_head.bias.add_(gate_bias)
    model.actor.quantity_head.bias.add_(quantity_bias)
    return {
        "gate_logit_bias": gate_bias,
        "quantity_logit_bias": quantity_bias,
        "global_eligible_training_examples": int(examples),
        "global_positive_training_requests": int(positives),
        "training_gate_bce_before": gate_losses[0],
        "training_gate_bce_after": gate_losses[1],
        "training_quantity_logit_mse_before": quantity_before,
        "training_quantity_logit_mse_after": max(0.0, quantity_after),
        "gate_bisection_iterations": 30,
    }


def main() -> None:
    """Validate fixed-data provenance, fit training intercepts, and export a new bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--batch-rows", type=int, default=128)
    args = parser.parse_args()
    if args.batch_rows <= 0:
        raise ValueError("Calibration batch rows must be positive")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    _, metadata = load_policy_bundle(args.checkpoint)
    source_bundle = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    stored_backend = source_bundle["model_config"].get("backend")
    if metadata.get("phase") != "imitation" or "head_calibration" in metadata:
        raise ValueError(
            "Calibrate an explicit, previously uncalibrated imitation parent"
        )
    source_runtime = metadata["config"]["runtime"]
    if args.world_size != source_runtime["world_size"]:
        raise ValueError("Calibration must preserve the teacher rank partition")
    if args.device == "cpu" and args.world_size > 1:
        # Lab's multi-rank simulator runtime is CUDA-only. This offline tensor
        # calculation has no simulator, sampling or reset; PyTorch owns its CPU
        # process group. The original shard partition and global means stay fixed.
        dist.init_process_group(backend="gloo")
        rank, world_size = dist.get_rank(), dist.get_world_size()
        device = torch.device("cpu")
        if world_size != args.world_size:
            raise ValueError("Offline CPU ranks differ from the teacher partition")
    else:
        runtime = resolve_launcher_runtime(
            RuntimeConfig(
                **{
                    **source_runtime,
                    "device": args.device,
                    "world_size": args.world_size,
                }
            )
        )
        init_resolved_runtime(runtime)
        rank, world_size, device = runtime.rank, runtime.world_size, runtime.device
    model, _ = load_policy_bundle(args.checkpoint, device=device)
    manifest = json.loads((args.dataset / "dataset.json").read_text())
    if (
        sha256(args.dataset / "dataset.json") != metadata["dataset_manifest_sha256"]
        or manifest["scenario_digest"] != metadata["scenario_digest"]
        or manifest["config"]["horizon"] != metadata["config"]["horizon"]
        or manifest["config"]["runtime"] != source_runtime
    ):
        raise ValueError(
            "Calibration dataset differs from the parent's fixed training data"
        )
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    if dist.is_initialized():
        dist.barrier()
    splits = []
    for split in ("train", "validation"):
        path = args.dataset / f"{split}-rank-{rank:03d}.pt"
        if sha256(path) != manifest["shards"][path.name]:
            raise ValueError(f"Calibration shard hash mismatch: {path.name}")
        saved = torch.load(path, map_location=device, weights_only=True)
        splits.append(
            ImitationDataset(saved["features"], saved["requests"], saved["seed_groups"])
        )
    before = {key: value.clone() for key, value in model.state_dict().items()}
    started = time.monotonic()
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    validation_before = imitation_metrics(
        model, splits[1], args.batch_rows, reduce_sum=_global_sum
    )
    adjustment = _fit_intercepts(model, splits[0], args.batch_rows)
    validation_after = imitation_metrics(
        model, splits[1], args.batch_rows, reduce_sum=_global_sum
    )
    allowed = {"actor.gate_head.bias", "actor.quantity_head.bias"}
    for name, value in model.state_dict().items():
        if name not in allowed and not torch.equal(value, before[name]):
            raise RuntimeError(f"Calibration changed a frozen tensor: {name}")
    if dist.is_initialized():
        for name in sorted(allowed):
            value = model.state_dict()[name]
            reference = value.clone()
            dist.broadcast(reference, src=0)
            if not torch.equal(value, reference):
                raise RuntimeError(f"Calibrated ranks disagree: {name}")
    calibration = {
        **adjustment,
        "parent_bundle_sha256": sha256(args.checkpoint),
        "fit_data": "training only; validation used for reporting only",
        "backbone_critic_normalization_and_geometry_unchanged": True,
        "rank_parameters_identical": True,
        "fit_device": str(device),
        "fit_world_size": world_size,
        "local_batch_rows": args.batch_rows,
        "deployment_backend_preserved": stored_backend,
    }
    if rank == 0:
        # CPU loading selects the reference implementation for the fit. Retain
        # the parent's declared GPU backend when exporting its updated weights.
        if stored_backend is not None:
            model.actor.backend = stored_backend
        save_policy_bundle(
            model,
            args.output / "policy.pt",
            {**metadata, "head_calibration": calibration},
        )
        write_json(
            args.output / "imitation-summary.json",
            {
                "selected_epoch": metadata["selected_epoch"],
                "validation": validation_after,
                "precalibration_validation": validation_before,
                "head_calibration": calibration,
            },
        )
        write_json(
            args.output / "completed.json",
            {
                "exit_status": 0,
                "seconds": time.monotonic() - started,
                "rank_zero_peak_gpu_bytes": torch.cuda.max_memory_allocated()
                if args.device == "cuda"
                else None,
                "policy_sha256": sha256(args.output / "policy.pt"),
                "head_calibration": calibration,
            },
        )
        print(json.dumps(calibration), flush=True)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
