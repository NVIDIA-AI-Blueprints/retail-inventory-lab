# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Imitate native (s,S) requests with disjoint trajectory-level data splits."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from inventory_lab.config.scenario import ScenarioComponents
from inventory_lab.distributed import allreduce_sum
from inventory_lab.policies.baseline_ss import BaselineSSPolicy
from inventory_lab.sim import run_rollout
from torch import Tensor, nn
from torch.nn import functional as F

from common.gated_mlp_policy.model import GatedActorCritic
from common.policy_bundle import save_policy_bundle


@dataclass
class ImitationDataset:
    features: Tensor  # [decision rows, SKU, feature]
    requests: Tensor  # [decision rows, SKU, edge], before native feasibility
    seed_groups: list[list[int]]
    stream_evidence: list[dict[str, Any]] = field(default_factory=list)

    def __len__(self) -> int:
        return self.features.shape[0]


@torch.no_grad()
def collect_teacher_data(
    model: GatedActorCritic,
    components: ScenarioComponents,
    *,
    episode_labels: list[int],
    num_envs: int,
    horizon: int,
    record_streams: bool = False,
) -> ImitationDataset:
    """Capture policy-visible features and requested actions before each step."""
    if not episode_labels:
        raise ValueError("An imitation split needs at least one episode")
    batch_size = min(num_envs, len(episode_labels))
    if len(episode_labels) % batch_size:
        raise ValueError("Imitation episode count must fill its native batch groups")
    groups = [
        episode_labels[i : i + batch_size]
        for i in range(0, len(episode_labels), batch_size)
    ]
    teacher = BaselineSSPolicy(components.graph)
    features, requests, stream_evidence = [], [], []

    def record(state):
        actions = teacher(state)
        features.append(model.features_from_state(state).clone())
        requests.append(model.flat_to_routes(actions))
        return actions

    # Each batch has its own named random streams in the original dataset.
    for labels in groups:
        rollout = run_rollout(
            num_envs=batch_size,
            episode_horizon=horizon,
            device=str(components.device),
            graph=components.graph,
            policy=record,
            cost_module=components.cost_module,
            demand_sampler=components.demand_sampler,
            lead_time_module=components.lead_time_module,
            num_episodes=len(labels),
            seeds=labels,
            initial_inventory_template=components.initial_inventory_template,
            store_trajectories=record_streams,
            trajectory_fields=("demand", "lead_times") if record_streams else None,
        )
        if record_streams:
            stream_evidence.append(
                {
                    "episode_labels": labels,
                    "native_metadata": rollout.metadata,
                    "actual_stream_sha256": {
                        name: hashlib.sha256(
                            value.contiguous().numpy().tobytes()
                        ).hexdigest()
                        for name, value in rollout.trajectories.items()
                    },
                }
            )
    return ImitationDataset(
        torch.cat(features), torch.cat(requests), groups, stream_evidence
    )


@torch.no_grad()
def fit_feature_normalization(
    model: GatedActorCritic, dataset: ImitationDataset
) -> None:
    """Fit one shared population transform, using training data on every rank."""
    values = dataset.features.flatten(0, 1).double()
    moments = torch.cat(
        (values.sum(0), values.square().sum(0), values.new_tensor([values.shape[0]]))
    )
    moments = allreduce_sum(moments)
    width = values.shape[-1]
    mean = moments[:width] / moments[-1]
    variance = (moments[width : 2 * width] / moments[-1] - mean.square()).clamp_min(0)
    std = variance.sqrt()
    std = torch.where(std > 1e-8, std, torch.ones_like(std))
    if getattr(model, "actor_normalization", None) == "semantic_v2":
        model.set_normalization(
            mean.float(), std.float(), population_variance=variance.float()
        )
    else:
        model.set_normalization(mean.float(), std.float())


def _loss_totals(
    model: GatedActorCritic,
    outputs: tuple[Tensor, Tensor, Tensor],
    requests: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    gates, locations, _ = outputs
    positive = requests > 0
    eligible = model.eligible_mask.expand_as(requests)
    torch._assert_async(
        (~positive | (requests < model.bounds)).all(),
        "Teacher request reaches quantity bound",
    )
    torch._assert_async(
        (~positive | eligible).all(), "Teacher requests an ineligible route"
    )
    gate_loss = F.binary_cross_entropy_with_logits(
        gates, positive.float(), reduction="none"
    )
    # Zero targets never enter a logarithm or contribute a quantity gradient.
    ratio = torch.where(
        positive, requests / model.bounds, torch.full_like(requests, 0.5)
    )
    target_location = torch.logit(ratio)
    quantity_loss = (locations - target_location).square() / (
        2.0 * model.quantity_std**2
    )
    return (
        (gate_loss * eligible).sum(),
        eligible.sum(),
        (quantity_loss * positive).sum(),
        positive.sum(),
    )


def imitation_loss(
    model: GatedActorCritic,
    outputs: tuple[Tensor, Tensor, Tensor],
    requests: Tensor,
    world_size: int,
) -> Tensor:
    gate_sum, gate_count, quantity_sum, quantity_count = _loss_totals(
        model, outputs, requests
    )
    counts = allreduce_sum(torch.stack((gate_count, quantity_count)).double())
    # DDP averages gradients: scale local sums to equal global sample-weighted means.
    loss = world_size * (
        gate_sum / counts[0].clamp_min(1) + quantity_sum / counts[1].clamp_min(1)
    )
    return loss + outputs[2].sum() * 0.0


@torch.no_grad()
def imitation_metrics(
    model: GatedActorCritic,
    dataset: ImitationDataset,
    rows_per_batch: int,
    *,
    reduce_sum: Callable[[Tensor], Tensor] = allreduce_sum,
) -> dict[str, Any]:
    """Report global fidelity; an offline process group may supply its own reducer."""
    totals = torch.zeros(6, dtype=torch.float64, device=dataset.features.device)
    confusion = torch.zeros(
        (*model.eligible_mask.shape, 4),
        dtype=torch.float64,
        device=dataset.features.device,
    )
    quantity_by_route = totals.new_zeros(model.eligible_mask.shape[1], 4)
    startup_confusion = totals.new_zeros(model.eligible_mask.shape[1], 4)
    episodes = sum(len(group) for group in dataset.seed_groups)
    horizon = len(dataset) // episodes
    startup = torch.zeros(
        len(dataset), dtype=torch.bool, device=dataset.features.device
    )
    offset = 0
    for group in dataset.seed_groups:
        startup[offset : offset + min(60, horizon) * len(group)] = True
        offset += horizon * len(group)
    for start in range(0, len(dataset), rows_per_batch):
        requests = dataset.requests[start : start + rows_per_batch]
        outputs = model(dataset.features[start : start + rows_per_batch])
        loss_parts = _loss_totals(model, outputs, requests)
        totals[:4] += torch.stack(tuple(value.double() for value in loss_parts))
        positive = requests > 0
        prediction = (outputs[0] >= 0) & model.eligible_mask
        conditional_quantity = model.bounds * outputs[1].sigmoid()
        log_error = (
            conditional_quantity.clamp_min(1e-12).log()
            - requests.clamp_min(1e-12).log()
        )
        totals[4] += (log_error.square() * positive).sum()
        totals[5] += (prediction & ~model.supported_mask).sum()
        quantity_by_route[:, 0] += (log_error.square() * positive).sum((0, 1))
        quantity_by_route[:, 1] += (
            (conditional_quantity - requests).abs() * positive
        ).sum((0, 1))
        quantity_by_route[:, 2] += (
            (conditional_quantity * prediction - requests).abs() * positive
        ).sum((0, 1))
        quantity_by_route[:, 3] += positive.sum((0, 1))
        for index, mask in enumerate(
            (
                prediction & positive,
                prediction & ~positive,
                ~prediction & positive,
                ~prediction & ~positive,
            )
        ):
            confusion[..., index] += (mask & model.eligible_mask).sum(0)
            startup_confusion[:, index] += (
                mask
                & model.eligible_mask
                & startup[start : start + rows_per_batch, None, None]
            ).sum((0, 1))
    totals, confusion = reduce_sum(totals), reduce_sum(confusion)
    quantity_by_route = reduce_sum(quantity_by_route)
    startup_confusion = reduce_sum(startup_confusion)
    totals_cpu = totals.cpu().tolist()
    tp, fp, fn, tn = confusion.sum((0, 1)).cpu().tolist()
    return {
        "loss": totals_cpu[0] / max(1, totals_cpu[1])
        + totals_cpu[2] / max(1, totals_cpu[3]),
        "gate_bce": totals_cpu[0] / max(1, totals_cpu[1]),
        "quantity_loss": totals_cpu[2] / max(1, totals_cpu[3]),
        "positive_quantity_log_rmse": (totals_cpu[4] / max(1, totals_cpu[3])) ** 0.5,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "positive_teacher_requests": totals_cpu[3],
        "eligible_route_examples": totals_cpu[1],
        "unsupported_route_false_positives": totals_cpu[5],
        "route_confusion_tp_fp_fn_tn": confusion.cpu().tolist(),
        "quantity_by_route_log_squared_abs_conditional_abs_requested_count": quantity_by_route.cpu().tolist(),
        "startup_first_60_days_route_confusion_tp_fp_fn_tn": startup_confusion.cpu().tolist(),
    }


def save_dataset(dataset: ImitationDataset, path: Path) -> dict[str, Any]:
    tensors = {
        "features": dataset.features.detach().cpu(),
        "requests": dataset.requests.detach().cpu(),
    }
    digest = hashlib.sha256()
    for name, tensor in tensors.items():
        digest.update(name.encode())
        digest.update(str((list(tensor.shape), str(tensor.dtype))).encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    torch.save({**tensors, "seed_groups": dataset.seed_groups}, path)
    return {
        "rows": len(dataset),
        "sku_transitions": len(dataset) * dataset.features.shape[1],
        "feature_shape": list(dataset.features.shape),
        "request_shape": list(dataset.requests.shape),
        "positive_requests": int((dataset.requests > 0).sum()),
        "seed_groups": dataset.seed_groups,
        "data_sha256": digest.hexdigest(),
        "stream_evidence": dataset.stream_evidence,
    }


def fit_imitation(
    model: GatedActorCritic,
    training_model: nn.Module,
    train_data: ImitationDataset,
    validation_data: ImitationDataset,
    *,
    settings: dict[str, Any],
    output_dir: Path,
    rank: int,
    world_size: int,
    seed: int,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Train the actor, selecting only on disjoint imitation validation loss."""
    count = model.eligible_mask.shape[0] * world_size
    minibatch_size = int(settings["minibatch_size"])
    if minibatch_size <= 0 or minibatch_size % count:
        raise ValueError(
            "Imitation minibatch_size must divide world_size × num_skus exactly"
        )
    rows_per_batch = minibatch_size // count
    optimizer = torch.optim.AdamW(
        model.actor_parameters(),
        lr=settings["lr"],
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=settings["weight_decay"],
    )
    generator = torch.Generator(device=train_data.features.device).manual_seed(
        seed + 800_000 + rank
    )
    best_loss, selected_epoch = float("inf"), 0
    best_state: dict[str, Tensor] | None = None
    records = []
    epochs = int(settings["epochs"])
    if epochs <= 0 or int(settings["validate_every"]) <= 0:
        raise ValueError("Imitation epochs and validation interval must be positive")
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(
            len(train_data), device=train_data.features.device, generator=generator
        )
        for indices in order.split(rows_per_batch):
            optimizer.zero_grad(set_to_none=True)
            outputs = training_model(train_data.features[indices])
            loss = imitation_loss(
                model, outputs, train_data.requests[indices], world_size
            )
            torch._assert_async(torch.isfinite(loss), "Nonfinite imitation loss")
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.actor_parameters(),
                settings["max_grad_norm"],
                error_if_nonfinite=True,
            )
            optimizer.step()
        if epoch % int(settings["validate_every"]) == 0 or epoch == epochs:
            model.eval()
            train_metrics = imitation_metrics(model, train_data, rows_per_batch)
            validation_metrics = imitation_metrics(
                model, validation_data, rows_per_batch
            )
            record = {
                "epoch": epoch,
                "train": train_metrics,
                "validation": validation_metrics,
            }
            records.append(record)
            if validation_metrics["loss"] < best_loss:
                best_loss, selected_epoch = validation_metrics["loss"], epoch
                best_state = {
                    name: tensor.detach().clone()
                    for name, tensor in model.state_dict().items()
                }
                if rank == 0:
                    save_policy_bundle(
                        model,
                        output_dir / "policy.pt",
                        {**metadata, "phase": "imitation", "selected_epoch": epoch},
                    )
            if rank == 0:
                (output_dir / "imitation-curve.json").write_text(
                    json.dumps(records, indent=2) + "\n"
                )
                print(
                    json.dumps(
                        {
                            "phase": "imitation",
                            "epoch": epoch,
                            "train_loss": train_metrics["loss"],
                            "validation_loss": validation_metrics["loss"],
                            "validation_recall": validation_metrics["recall"],
                            "selected_epoch": selected_epoch,
                        }
                    ),
                    flush=True,
                )
            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "shuffle_rng": generator.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state()
                if train_data.features.is_cuda
                else None,
                "metadata": metadata,
                "selected_epoch": selected_epoch,
            }
            temporary = output_dir / f"imitation-training-rank-{rank:03d}.pt.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(output_dir / f"imitation-training-rank-{rank:03d}.pt")
    if best_state is None:
        raise RuntimeError("No validated imitation checkpoint was produced")
    model.load_state_dict(best_state)
    model.eval()
    result = {
        "selected_epoch": selected_epoch,
        "validation_loss": best_loss,
        "train": imitation_metrics(model, train_data, rows_per_batch),
        "validation": imitation_metrics(model, validation_data, rows_per_batch),
    }
    if rank == 0:
        (output_dir / "imitation-summary.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
    return result
