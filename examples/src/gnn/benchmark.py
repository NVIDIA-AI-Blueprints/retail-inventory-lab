# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synchronized model-only throughput, separate from native simulator timing."""

from __future__ import annotations

import argparse
import copy
import json
import platform
import time
from pathlib import Path

import torch
from inventory_lab.config import load_scenario_components
from inventory_lab.sim import SimState
from inventory_lab.sim.policy_inputs import resolve_policy_inputs

from common.gated_mlp_policy.model import GatedActorCritic
from gnn.model import GatedGraphActorCritic


def main() -> None:
    """Measure synchronized model-only inference and forward/backward throughput."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--scenario", default="baseline")
    parser.add_argument("--training-rows", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument(
        "--message-aggregation", choices=("mean", "edge_gated_mean"), default="mean"
    )
    parser.add_argument(
        "--actor-normalization",
        choices=("position", "feature_type", "semantic_v2"),
        default="position",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    components = load_scenario_components(
        args.scenario, catalog_root="configs/scenarios", device="cpu"
    )
    graph = components.graph
    state = SimState.zeros(
        4,
        graph,
        components.lead_time_module.L_max,
        "cpu",
        initial_inventory_template=components.initial_inventory_template,
    )
    resolve_policy_inputs(
        state,
        graph,
        components.demand_sampler,
        components.lead_time_module,
        components.cost_module,
    )
    torch.manual_seed(42)
    mlp = GatedActorCritic(graph, state)
    graph_model = GatedGraphActorCritic(
        graph,
        state,
        hidden_sizes=(args.width, args.width),
        actor_normalization=args.actor_normalization,
        message_aggregation=args.message_aggregation,
    )
    reference = copy.deepcopy(graph_model)
    reference.actor.backend = "reference"
    results = []

    def synchronize() -> None:
        """Wait for queued CUDA work before reading the host clock."""
        if args.device == "cuda":
            torch.cuda.synchronize()

    for name, model in (("mlp", mlp), ("pyg", graph_model), ("reference", reference)):
        model.to(args.device)
        for batch, mode in (
            (2, "inference"),
            (4, "inference"),
            (args.training_rows, "forward_backward"),
        ):
            raw = torch.randn(
                batch, graph.num_skus, model.encoder.feature_dim, device=args.device
            )

            def operation(raw: torch.Tensor) -> None:
                """Execute the selected inference or gradient workload on a fixed batch."""
                if mode == "inference":
                    with torch.no_grad():
                        model.sample(raw, deterministic=True)
                else:
                    model.zero_grad(set_to_none=True)
                    outputs = model(raw)
                    sum(value.square().mean() for value in outputs).backward()

            for _ in range(20):
                operation(raw)
            synchronize()
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            for _ in range(args.iterations):
                operation(raw)
            synchronize()
            seconds = time.perf_counter() - started
            results.append(
                {
                    "backend": name,
                    "mode": mode,
                    "batch": batch,
                    "milliseconds_per_call": 1000 * seconds / args.iterations,
                    "sku_items_per_second": args.iterations
                    * batch
                    * graph.num_skus
                    / seconds,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated()
                    if args.device == "cuda"
                    else None,
                    "actor_parameters": sum(
                        p.numel() for p in model.actor.parameters()
                    ),
                    "critic_parameters": sum(
                        p.numel() for p in model.critic.parameters()
                    ),
                }
            )
        model.zero_grad(set_to_none=True)
        model.cpu()
        del raw
    report = {
        "device": args.device,
        "scenario": args.scenario,
        "graph_width": args.width,
        "actor_normalization": args.actor_normalization,
        "message_aggregation": args.message_aggregation,
        "hardware": torch.cuda.get_device_name()
        if args.device == "cuda"
        else platform.processor(),
        "torch": str(torch.__version__),
        "iterations": args.iterations,
        "warmup_calls": 20,
        "training_measurement": "synthetic forward/backward only; no simulator or optimizer",
        "results": results,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
