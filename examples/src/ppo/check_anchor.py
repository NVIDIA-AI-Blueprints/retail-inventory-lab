# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check masked KL math, frozen teachers, and exact disabled PPO behavior."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import train
import yaml
from anchor import ImitationAnchor, masked_joint_kl
from collection import NativeSimulator
from config import PPOConfig
from inventory_lab.config import load_scenario_components
from torch import Tensor
from torch.distributions import Bernoulli, Normal, kl_divergence

from common.evaluation import write_json
from common.policy_bundle import load_policy_bundle


def _assert_tree_equal(left: object, right: object) -> None:
    """Compare nested training-state tensors and RNG bytes exactly."""
    if isinstance(left, Tensor):
        if not isinstance(right, Tensor):
            raise AssertionError("Tensor state type changed")
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            raise AssertionError("State dictionary keys changed")
        for name in left:
            _assert_tree_equal(left[name], right[name])
    elif isinstance(left, (tuple, list)):
        if not isinstance(right, type(left)) or len(left) != len(right):
            raise AssertionError("State sequence changed")
        for first, second in zip(left, right, strict=True):
            _assert_tree_equal(first, second)
    elif left != right:
        raise AssertionError(f"Training state changed: {left!r} versus {right!r}")


def _numerical_checks() -> None:
    """Compare the joint KL to distribution formulas and verify masked gradients."""
    torch.manual_seed(54001)
    shape = (4, 3, 5)
    parent_logits = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    parent_locations = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    student_logits = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    student_locations = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor(
        [
            [True, False, True, False, False],
            [False] * 5,
            [False, True, False, True, False],
        ]
    )
    indices = mask.flatten().nonzero().squeeze(-1)
    gate_kl, quantity_kl, _ = masked_joint_kl(
        student_logits, student_locations, parent_logits, parent_locations, indices, 0.1
    )
    expected_gate = kl_divergence(
        Bernoulli(logits=parent_logits), Bernoulli(logits=student_logits)
    )[..., mask].mean()
    expected_quantity = (
        parent_logits.sigmoid()
        * kl_divergence(Normal(parent_locations, 0.1), Normal(student_locations, 0.1))
    )[..., mask].mean()
    torch.testing.assert_close(gate_kl, expected_gate, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(quantity_kl, expected_quantity, rtol=1e-12, atol=1e-12)
    (gate_kl + quantity_kl).backward()
    if parent_logits.grad is not None or parent_locations.grad is not None:
        raise AssertionError("The teacher received gradients")
    for output in (student_logits, student_locations):
        if output.grad is None or bool(output.grad[..., ~mask].any()):
            raise AssertionError("Anchor gradients escaped the protected routes")
        if not bool((output.grad[..., mask] != 0).all()):
            raise AssertionError("A protected route received no anchor gradient")
    # Equal-row DDP averaging must match a single global masked mean, including
    # derivatives; this catches an accidental extra division by world size.
    split_logits = student_logits.detach().clone().requires_grad_()
    split_locations = student_locations.detach().clone().requires_grad_()
    rank_losses = []
    for batch in (slice(0, 2), slice(2, 4)):
        gate, quantity, _ = masked_joint_kl(
            split_logits[batch],
            split_locations[batch],
            parent_logits[batch],
            parent_locations[batch],
            indices,
            0.1,
        )
        rank_losses.append(gate + quantity)
    torch.stack(rank_losses).mean().backward()
    torch.testing.assert_close(split_logits.grad, student_logits.grad, rtol=0, atol=0)
    torch.testing.assert_close(
        split_locations.grad, student_locations.grad, rtol=0, atol=0
    )
    zero_gate, zero_quantity, _ = masked_joint_kl(
        parent_logits.detach(),
        parent_locations.detach(),
        parent_logits,
        parent_locations,
        indices,
        0.1,
    )
    if float(zero_gate) != 0 or float(zero_quantity) != 0:
        raise AssertionError("Identical distributions must have exactly zero KL")


def _distributed_layout_checks(anchor: ImitationAnchor) -> None:
    """Check collective inputs preserve a deliberately noncontiguous mask.

    CPU hooks enforce NCCL's contiguous-input contract at the collective boundary;
    the separate GPU launch smoke validates actual distributed communication.
    """
    original = anchor.protected_routes
    anchor.protected_routes = original.T.contiguous().T
    if anchor.protected_routes.is_contiguous():
        raise AssertionError("The layout regression check needs a strided route mask")
    calls: list[str] = []

    def checked_broadcast(tensor: Tensor, src: int) -> None:
        """Reject strided collective inputs and verify exact protected-route bits."""
        if not tensor.is_contiguous() or src != 0:
            raise AssertionError(
                "Anchor broadcast requires a contiguous rank-zero mask"
            )
        torch.testing.assert_close(tensor, original, rtol=0, atol=0)
        calls.append("broadcast")

    def checked_reduce(tensor: Tensor, op: object) -> None:
        """Check that remaining anchor collectives receive contiguous scalars."""
        if not tensor.is_contiguous() or tensor.ndim != 0:
            raise AssertionError(
                "Anchor validation reductions require contiguous scalars"
            )
        calls.append("all_reduce")

    with (
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "get_world_size", return_value=4),
        patch.object(dist, "broadcast", checked_broadcast),
        patch.object(dist, "all_reduce", checked_reduce),
    ):
        anchor.validate_distributed(8, 4)
    if calls != ["broadcast", "all_reduce", "all_reduce", "all_reduce"]:
        raise AssertionError(
            "The collective layout regression did not exercise validation"
        )
    torch.testing.assert_close(anchor.protected_routes, original, rtol=0, atol=0)
    anchor.protected_routes = original


def _run_smoke(
    config_path: Path, checkpoint: Path, output: Path
) -> tuple[list[int], list[dict[str, Tensor]]]:
    """Run the normal CLI while observing which rollouts invoke the teacher."""
    rollout_count = 0
    teacher_rollouts: list[int] = []
    starting_states: list[dict[str, Tensor]] = []
    original_collect = train.collect_rollout
    original_loss = ImitationAnchor.loss

    def capture_collect(model: object, *args: object, **kwargs: object) -> object:
        """Record state before collection to compare warmup optimizer effects."""
        nonlocal rollout_count
        rollout_count += 1
        starting_states.append(
            {
                name: tensor.detach().clone()
                for name, tensor in model.state_dict().items()
            }
        )
        return original_collect(model, *args, **kwargs)

    def capture_loss(
        anchor: ImitationAnchor, *args: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Record teacher use without changing the training computation."""
        teacher_rollouts.append(rollout_count)
        return original_loss(anchor, *args)

    argv = [
        "train.py",
        "--config",
        str(config_path),
        "--checkpoint",
        str(checkpoint),
        "--output",
        str(output),
    ]
    with (
        patch("sys.argv", argv),
        patch.object(train, "collect_rollout", capture_collect),
        patch.object(ImitationAnchor, "loss", capture_loss),
    ):
        train.main()
    return teacher_rollouts, starting_states


def main() -> None:
    """Produce focused mathematical and eight-day target-scenario CPU evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    _numerical_checks()
    config = PPOConfig.read(args.config)
    if config.horizon != 8 or config.runtime.world_size != 1:
        raise ValueError("These integration checks require the eight-day CPU smoke")
    components = load_scenario_components(config.scenario)
    simulator = NativeSimulator(components, 2, 8, [5200000, 5200001])
    model, _ = load_policy_bundle(args.checkpoint)
    anchor = ImitationAnchor(model, simulator.state, max_retailer_demand=1.25)
    anchor.validate_distributed(8, 1)
    _distributed_layout_checks(anchor)
    expected_skus = (
        simulator.state.policy_inputs.demand_forecast.mu.amax(dim=(0, 1)) <= 1.25
    )
    torch.testing.assert_close(anchor.protected_skus, expected_skus, rtol=0, atol=0)
    if anchor.teacher.training or any(
        p.requires_grad for p in anchor.teacher.parameters()
    ):
        raise AssertionError("Teacher must be frozen and in evaluation mode")
    before_teacher = {
        name: value.clone() for name, value in anchor.teacher.state_dict().items()
    }
    with torch.no_grad():
        next(model.actor_parameters()).add_(0.1)
    _assert_tree_equal(before_teacher, anchor.teacher.state_dict())
    model.policy_family = "per_sku_gated_gnn"
    try:
        ImitationAnchor(model, simulator.state, max_retailer_demand=1.25)
    except ValueError as error:
        if "MLP family" not in str(error):
            raise
    else:
        raise AssertionError("Enabled anchor accepted a GNN policy")
    configs = {}
    for name, coefficient in (("disabled", None), ("zero", 0.0), ("enabled", 1.0)):
        raw = config.model_dump(mode="json")
        raw["imitation_anchor"] = (
            None
            if coefficient is None
            else {"coefficient": coefficient, "max_retailer_demand": 1.25}
        )
        path = args.output / f"{name}.yaml"
        path.write_text(yaml.safe_dump(raw, sort_keys=False))
        configs[name] = path
    snapshots = {}
    teacher_calls = {}
    for name, path in configs.items():
        teacher_calls[name], snapshots[name] = _run_smoke(
            path, args.checkpoint, args.output / name
        )
    if teacher_calls["disabled"] or teacher_calls["zero"]:
        raise AssertionError("Disabled anchor performed teacher inference")
    if (
        not teacher_calls["enabled"]
        or min(teacher_calls["enabled"]) <= config.critic_warmup_rollouts
    ):
        raise AssertionError("Teacher inference occurred during critic warmup")
    for index in range(config.critic_warmup_rollouts + 1):
        _assert_tree_equal(snapshots["disabled"][index], snapshots["enabled"][index])
    original = torch.load(args.before / "training-rank-000.pt", weights_only=False)
    compared_keys = [name for name in original if name != "metadata"]
    for name in ("disabled", "zero"):
        current = torch.load(
            args.output / name / "training-rank-000.pt", weights_only=False
        )
        for key in compared_keys:
            _assert_tree_equal(original[key], current[key])
        before_rows = [
            json.loads(line)
            for line in (args.before / "training-curve.jsonl").read_text().splitlines()
        ]
        after_rows = [
            json.loads(line)
            for line in (args.output / name / "training-curve.jsonl")
            .read_text()
            .splitlines()
        ]
        for first, second in zip(before_rows, after_rows, strict=True):
            first.pop("elapsed_seconds")
            second.pop("elapsed_seconds")
            _assert_tree_equal(first, second)
    bundle = torch.load(args.output / "enabled" / "policy.pt", weights_only=False)
    if any("teacher" in name or "anchor" in name for name in bundle["state_dict"]):
        raise AssertionError("The exported bundle contains teacher state")
    write_json(
        args.output / "checks.json",
        {
            "horizon_days": 8,
            "actor_updates": config.updates,
            "critic_warmup_rollouts": config.critic_warmup_rollouts,
            "joint_kl_matches_distributions": True,
            "gradients_only_protected_outputs": True,
            "teacher_detached_frozen_independent": True,
            "same_distribution_exact_zero": True,
            "equal_rank_mean_gradient_matches_global_mean": True,
            "strided_mask_bits_preserved_with_contiguous_collective_inputs": True,
            "gnn_enabled_rejected": True,
            "disabled_and_zero_training_state_exact_before_patch": compared_keys,
            "disabled_and_zero_curve_exact_excluding_time": True,
            "warmup_model_state_exact": True,
            "teacher_calls_by_rollout": teacher_calls,
            "teacher_absent_from_bundle": True,
            **anchor.describe(8),
        },
    )


if __name__ == "__main__":
    main()
