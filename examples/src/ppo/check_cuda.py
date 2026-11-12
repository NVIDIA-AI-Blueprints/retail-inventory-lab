# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check warmed CUDA rollout/update operations for host synchronization regressions."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from anchor import ImitationAnchor
from collection import NativeSimulator, collect_rollout, make_collector
from inventory_lab.config import DEFAULT_SCENARIO_ID, load_scenario_components
from objective import PPOObjective, generalised_advantage, pooled_advantage_rms
from torch.utils._python_dispatch import TorchDispatchMode

from common.evaluation import write_json
from common.policy_bundle import family, load_policy_bundle


class DeviceOperations(TorchDispatchMode):
    """Observe CUDA scalar reads, dynamic-size indexing, and device-to-host copies.

    CPU scalar reads (for example Adam's CPU step counter) are not CUDA barriers.
    This development-only dispatch hook complements PyTorch's sync-debug mode;
    neither is a comprehensive GPU performance profiler.
    """

    def __init__(self) -> None:
        super().__init__()
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        source = args[0] if args else None
        if isinstance(source, torch.Tensor) and source.is_cuda:
            if func == torch.ops.aten._local_scalar_dense.default:
                self.counts["cuda_scalar_reads"] += 1
            elif func == torch.ops.aten.nonzero.default:
                self.counts["cuda_nonzero"] += 1
            elif func == torch.ops.aten._to_copy.default:
                if torch.device(kwargs.get("device", source.device)).type == "cpu":
                    self.counts["device_to_host_copies"] += 1
        return func(*args, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO_ID)
    parser.add_argument("--catalog", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(71)
    model, _ = load_policy_bundle(args.checkpoint, device="cuda:0")
    components = load_scenario_components(
        args.scenario, catalog_root=args.catalog, device="cuda:0"
    )
    simulator = NativeSimulator(components, 2, 16, [71, 72])
    collector = make_collector(
        model, simulator, 2, 100.0, seed_start=71, rank=0, global_num_envs=2
    )
    objective = PPOObjective(
        model, clip_ratio=0.1, value_coef=0.5, gate_entropy_coef=0.001
    )
    anchor = (
        ImitationAnchor(model, simulator.state, max_retailer_demand=1.25)
        if family(model) == "per_sku_gated_mlp"
        else None
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)

    def update(rollout):
        advantage, returns = generalised_advantage(
            rollout["rewards"],
            rollout["values"],
            rollout["next_values"],
            rollout["resets"],
            0.999,
            0.95,
        )
        advantage = advantage / pooled_advantage_rms(advantage)
        features = rollout["features"][0]
        optimizer.zero_grad(set_to_none=True)
        gates, locations, values = model(features)
        loss, _ = objective(
            gates,
            locations,
            rollout["route_sample"][0],
            rollout["log_prob"][0],
            advantage[0],
            values,
            returns[0],
            actor_enabled=True,
        )
        if anchor is not None:
            gate_kl, quantity_kl, _ = anchor.loss(features, gates, locations)
            loss = loss + gate_kl + quantity_kl
        torch._assert_async(torch.isfinite(loss), "Nonfinite PPO loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 0.5, error_if_nonfinite=False
        )
        torch._assert_async(torch.isfinite(norm), "Nonfinite PPO gradient norm")
        optimizer.step()

    previous_debug = torch.cuda.get_sync_debug_mode()
    try:
        update(collect_rollout(model, collector)[0])
        torch.cuda.synchronize()
        rollout_ops, update_ops = DeviceOperations(), DeviceOperations()
        torch.cuda.set_sync_debug_mode("error")
        with rollout_ops:
            rollout, _ = collect_rollout(model, collector)
        with update_ops:
            update(rollout)
        torch.cuda.set_sync_debug_mode(previous_debug)
        torch.cuda.synchronize()
        assert not rollout_ops.counts, dict(rollout_ops.counts)
        assert not update_ops.counts, dict(update_ops.counts)
        write_json(
            args.output,
            {
                "seed": 71,
                "device": torch.cuda.get_device_name(),
                "checkpoint": str(args.checkpoint),
                "policy_family": family(model),
                "anchor_checked": anchor is not None,
                "warmed_rollout_steps": 2,
                "rollout_host_operations": dict(rollout_ops.counts),
                "update_host_operations": dict(update_ops.counts),
                "sync_debug_mode": "error",
                "scope": "Steady-state single-GPU rollout and update; excludes setup, episode resets, scheduled KL checks, logging, checkpoints and distributed collectives. Not a throughput benchmark.",
            },
        )
    finally:
        torch.cuda.set_sync_debug_mode(previous_debug)
        collector.shutdown()


if __name__ == "__main__":
    main()
