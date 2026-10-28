# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure target rollout, feature, graph, transfer and training costs separately."""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import torch
from inventory_lab.config import load_scenario_components
from inventory_lab.sim import run_rollout

from common.policy_bundle import load_policy_bundle


def main() -> None:
    """Measure allocated GPU operations and two complete native rollout batches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario", default="retail_10n_2000sku_v1")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    components = load_scenario_components(
        args.scenario, catalog_root="configs/scenarios", device="cuda"
    )
    model, _ = load_policy_bundle(args.checkpoint, device="cuda")
    model.actor.backend = "pyg"
    events, initial = [], []

    @torch.no_grad()
    def policy(state):
        """Time causal feature preparation and deterministic action inference."""
        if len(events) % 425 == 0:
            initial.append(model.features_from_state(state).clone())
        start, prepared, done = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        start.record()
        raw = model.features_from_state(state)
        prepared.record()
        action = model.sample(raw, deterministic=True)["action"]
        done.record()
        events.append((start, prepared, done))
        return action

    torch.cuda.synchronize()
    started = time.perf_counter()
    rollout = run_rollout(
        num_envs=4,
        episode_horizon=425,
        device="cuda",
        graph=components.graph,
        policy=policy,
        cost_module=components.cost_module,
        demand_sampler=components.demand_sampler,
        lead_time_module=components.lead_time_module,
        num_episodes=8,
        seeds=list(range(920001, 920009)),
        initial_inventory_template=components.initial_inventory_template,
        store_trajectories=False,
    )
    torch.cuda.synchronize()
    wall = time.perf_counter() - started
    if len(events) != 850 or len(initial) != 2:
        raise RuntimeError("Expected two complete 425-day rollout batches")
    torch.testing.assert_close(initial[0], initial[1], rtol=0, atol=0)
    feature_ms = sum(start.elapsed_time(prepared) for start, prepared, done in events)
    inference_ms = sum(prepared.elapsed_time(done) for start, prepared, done in events)
    cpu_raw = torch.randn(
        128, model.actor.num_skus, model.encoder.feature_dim
    ).pin_memory()
    torch.cuda.synchronize()
    start = time.perf_counter()
    raw = cpu_raw.to("cuda", non_blocking=True)
    torch.cuda.synchronize()
    transfer_ms = 1000 * (time.perf_counter() - start)
    nodes = torch.randn(
        4,
        model.actor.num_skus,
        model.actor.num_nodes,
        model.graph_hidden_sizes[0],
        device="cuda",
    )
    _, route_features = model.actor.view(model.actor_features(raw[:4]))
    weights = (
        2 * model.actor.message_gate(route_features).sigmoid()
        if model.actor.message_aggregation == "edge_gated_mean"
        else None
    )
    for _ in range(10):
        model.actor.aggregate(nodes, weights)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(50):
        model.actor.aggregate(nodes, weights)
    torch.cuda.synchronize()
    aggregation_ms = 1000 * (time.perf_counter() - start) / 50
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        model.zero_grad(set_to_none=True)
        sum(value.square().mean() for value in model(raw)).backward()
        torch.cuda.synchronize()
    operators = sorted(
        prof.key_averages(),
        key=lambda event: event.self_device_time_total,
        reverse=True,
    )
    report = {
        "scenario": args.scenario,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "backend": "PyG MessagePassing mean; no cuGraph convolution or WholeGraph storage",
        "installed_optional_modules": {
            name: importlib.util.find_spec(name) is not None
            for name in ("cugraph_pyg", "pylibwholegraph")
        },
        "rollout": {
            "horizon": 425,
            "episodes": 8,
            "environments": 4,
            "fresh_reset_features_identical": True,
            "native_metadata": rollout.metadata,
            "wall_seconds": wall,
            "feature_cuda_seconds": feature_ms / 1000,
            "policy_cuda_seconds": inference_ms / 1000,
            "remaining_wall_seconds_includes_simulation_host_and_export": wall
            - (feature_ms + inference_ms) / 1000,
        },
        "one_128_row_host_to_device_ms": transfer_ms,
        "one_128_row_bytes": cpu_raw.numel() * cpu_raw.element_size(),
        "training_data_resident": True,
        "two_direction_aggregation_batch4_ms": aggregation_ms,
        "largest_self_cuda_operators_one_128_row_forward_backward": [
            {
                "name": event.key,
                "calls": event.count,
                "self_cuda_us": event.self_device_time_total,
                "self_cpu_us": event.self_cpu_time_total,
            }
            for event in operators[:20]
        ],
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
