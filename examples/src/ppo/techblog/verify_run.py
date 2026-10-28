# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Audit the completed learner and selected inference bundle without rerunning training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from artifacts import INITIAL_ACTOR_SHA256, sha256, write_json


def _tensors_equal(
    left: dict[str, torch.Tensor], right: dict[str, torch.Tensor], label: str
) -> None:
    """Require identical tensor keys and values for an immutable state contract."""
    if left.keys() != right.keys():
        raise ValueError(f"Different tensor names: {label}")
    for key, value in left.items():
        if not torch.equal(value, right[key]):
            raise ValueError(f"Tensor mismatch: {label}.{key}")


def main() -> None:
    """Check initialization, reference preservation, finite weights, and exact step counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if sha256(args.initial / "actor.pt") != INITIAL_ACTOR_SHA256:
        raise ValueError("Original imitation file identity failed")
    parent = torch.load(
        args.initial / "actor.pt", map_location="cpu", weights_only=True
    )
    selection = json.loads((args.training / "selection.json").read_text())
    curves = json.loads((args.training / "learning_curves.json").read_text())
    records = json.loads((args.training / "validation_records.json").read_text())
    parent_metrics = json.loads(
        (args.training / "development-imitation/summary.json").read_text()
    )
    for record in records:
        eligible = (
            record["iteration"] > 2
            and record["stable"]
            and all(
                record[metric] >= parent_metrics[metric] - 0.1
                for metric in [
                    "mean_fill_rate_percentage",
                    "mean_service_level_percentage",
                ]
            )
        )
        if record["eligible"] != eligible:
            raise ValueError(f"Incorrect development eligibility: {record['tag']}")
    candidates = [record for record in records if record["eligible"]]
    fallback = not candidates
    if fallback:
        candidates = [
            record for record in records if record["trained"] and record["stable"]
        ]
    expected_selection = min(
        candidates, key=lambda record: (record["mean_total_cost"], record["iteration"])
    )
    if (
        selection["selected"] != expected_selection
        or selection["fallback_unsuitable"] != fallback
        or selection["test_streams_opened_for_this_learner"]
    ):
        raise ValueError("Frozen selection violates development-only rules")
    seeds = json.loads((args.training / "used_seeds.json").read_text())
    episode_groups = (len(curves) * 128 - 1) // 545 + 1
    if seeds != list(range(2000000, 2000000 + episode_groups * 32)):
        raise ValueError("Training labels violate the original disjoint seed domain")
    tag = selection["selected"]["tag"]
    snapshot = torch.load(
        args.training / "checkpoints" / f"{tag}.trainer.pt",
        map_location="cpu",
        weights_only=True,
    )
    bundle = torch.load(
        args.training / "frozen/policy.pt", map_location="cpu", weights_only=True
    )
    initial = torch.load(
        args.training / "checkpoints/initial.trainer.pt",
        map_location="cpu",
        weights_only=True,
    )
    initial_actor = {
        key.removeprefix("actor."): value
        for key, value in initial["distribution"].items()
        if key.startswith("actor.")
    }
    reference = {
        key.removeprefix("reference."): value
        for key, value in bundle["distribution"].items()
        if key.startswith("reference.")
    }
    _tensors_equal(initial_actor, parent["actor"], "initial actor")
    _tensors_equal(reference, parent["actor"], "frozen reference")
    changed_actor_tensors = [
        key
        for key, value in parent["actor"].items()
        if not torch.equal(value, bundle["distribution"][f"actor.{key}"])
    ]
    if not changed_actor_tensors:
        raise ValueError("The selected actor did not change from imitation")
    _tensors_equal(bundle["projection"], parent["projection"], "projection")
    _tensors_equal(
        bundle["distribution"], snapshot["distribution"], "distribution export"
    )
    _tensors_equal(bundle["critic"], snapshot["critic"], "critic export")
    if (
        initial["optimizer"]["state"]
        or initial["iteration"] != 0
        or initial["minibatches"] != 0
    ):
        raise ValueError("Initial optimizer state was not empty")
    for name in ["center", "scale"]:
        if not torch.equal(
            bundle["distribution"][f"actor.{name}"], parent["actor"][name]
        ) or not torch.equal(bundle["critic"][name], parent["actor"][name]):
            raise ValueError("Frozen normalization changed")
    for section in ["distribution", "critic"]:
        for name, value in bundle[section].items():
            if not torch.isfinite(value).all():
                raise ValueError(f"Nonfinite exported tensor: {section}.{name}")
    for parameter, state in snapshot["optimizer"]["state"].items():
        for name, value in state.items():
            if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                raise ValueError(f"Nonfinite optimizer state: {parameter}.{name}")
    previous = 0
    for iteration, curve in enumerate(curves, start=1):
        count = curve["optimizer_minibatches"] - previous
        expected = count < 4000 if curve["kl_epoch_stop"] else count == 4000
        if curve["iteration"] != iteration or not 0 <= count <= 4000 or not expected:
            raise ValueError(
                f"Incorrect independent-SKU optimizer accounting at {iteration}"
            )
        if curve["environment_transitions"] != iteration * 4096 or curve[
            "critic_only"
        ] != (iteration <= 2):
            raise ValueError(f"Incorrect rollout/warmup accounting at {iteration}")
        previous = curve["optimizer_minibatches"]
    if (
        len(curves) != selection["completed_iterations"]
        or previous != selection["optimizer_minibatches"]
    ):
        raise ValueError("Completion and curve counters disagree")
    selected_steps = snapshot["minibatches"]
    group_steps = []
    for index, group in enumerate(snapshot["optimizer"]["param_groups"]):
        expected = selected_steps if index == 2 else selected_steps - 8000
        steps = [
            int(snapshot["optimizer"]["state"][parameter]["step"])
            for parameter in group["params"]
        ]
        if any(value != expected for value in steps):
            raise ValueError(f"Adam step counters disagree in group {index}")
        group_steps.append(steps)
    if sha256(args.training / "frozen/policy.pt") != selection["policy_sha256"]:
        raise ValueError("Frozen policy differs from selected policy hash")
    write_json(
        args.output,
        {
            "passed": True,
            "original_initial_actor_file_sha256": INITIAL_ACTOR_SHA256,
            "initial_actor_tensors_exact": True,
            "initial_optimizer_empty": True,
            "immutable_reference_and_projection_exact": True,
            "trained_actor_tensors_changed_from_imitation": changed_actor_tensors,
            "normalization_unchanged": True,
            "selected_bundle_matches_trainer_tensors": True,
            "exported_tensors_finite": True,
            "selected_optimizer_tensors_finite": True,
            "development_only_selection_recomputed": True,
            "training_seed_domain_exact": True,
            "training_trajectory_count": len(seeds),
            "completed_iterations": len(curves),
            "actor_iterations": max(0, len(curves) - 2),
            "environment_transitions": len(curves) * 4096,
            "sku_transitions": len(curves) * 4096 * 2000,
            "optimizer_minibatches": previous,
            "selected_iteration": snapshot["iteration"],
            "selected_optimizer_minibatches": selected_steps,
            "selected_Adam_steps_by_group": group_steps,
            "KL_stopped_iterations": [
                curve["iteration"] for curve in curves if curve["kl_epoch_stop"]
            ],
            "selected_positive_support_by_route": snapshot["support"].sum(0).tolist(),
            "selected_unsupported_sku_heads_by_route": (snapshot["support"] == 0)
            .sum(0)
            .tolist(),
            "selected_quantity_location_gradient_by_class_route": snapshot[
                "location_grad"
            ].tolist(),
            "selected_quantity_head_weight_gradient_norm_sum_by_route": snapshot[
                "head_grad"
            ].tolist(),
            "gradient_class_order": ["fast", "medium", "slow"],
            "selected_sigma": json.loads(
                (args.training / "frozen/semantics.json").read_text()
            )["sigma"],
        },
    )


if __name__ == "__main__":
    main()
