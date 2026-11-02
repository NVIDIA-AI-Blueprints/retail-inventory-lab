# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trace saved PPO service failures and faithfully replay one native episode pair."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from inventory_lab.config import load_scenario_components
from inventory_lab.sim import step
from inventory_lab.sim.policy_inputs import resolve_policy_inputs

from common.evaluation import sha256, write_json
from common.gated_mlp_policy.distribution import effective_gate_logits
from common.gated_mlp_policy.policy import GatedPolicy
from common.policy_bundle import validate_policy_bundle_for_scenario
from ppo.collection import NativeSimulator


def _native_tensors(evaluation: Path) -> dict[str, torch.Tensor]:
    """Memory-map saved native trajectories without copying entire episodes."""
    handoff = json.loads((evaluation / "handoff.json").read_text())
    root = evaluation / handoff["native_output"] / "trajectories"
    return {
        path.stem: torch.load(path, mmap=True, weights_only=True)
        for path in root.glob("*.pt")
    }


def _summarize_pairs(root: Path, output: Path) -> None:
    """Save exact zero-mean-fill pairs and counts from all scheduled checkpoints."""
    counts = []
    failures = []
    for seed in (42, 43):
        for update in range(20, 401, 20):
            directory = root / f"seed{seed}-selection" / f"update-{update:06d}"
            pairs = pd.read_csv(directory / "paired-pair-windows.csv")
            for window, frame in pairs.groupby("window"):
                failed = frame[frame.candidate_fill_rate == 0].copy()
                failed["seed"] = seed
                failed["update"] = update
                failures.append(failed)
                counts.append(
                    {
                        "seed": seed,
                        "update": update,
                        "window": window,
                        "zero_fill_pairs": len(failed),
                        "minimum_fill": float(frame.candidate_fill_rate.min()),
                    }
                )
    pd.DataFrame(counts).to_csv(output / "zero-fill-counts.csv", index=False)
    pd.concat(failures).to_csv(output / "zero-fill-pairs.csv", index=False)


@torch.no_grad()
def _replay(root: Path, output: Path, seed: int, update: int) -> None:
    """Replay saved exogenous draws, requiring identical original native outputs."""
    started = time.monotonic()
    evaluation = root / f"seed{seed}-development" / f"update-{update:06d}"
    checkpoint = root / f"seed{seed}" / f"policy_update_{update:06d}.pt"
    handoff = json.loads((evaluation / "handoff.json").read_text())
    if sha256(checkpoint) != handoff["policy"]["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash differs from the saved evaluation")
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root=Path("configs/scenarios"), device="cpu"
    )
    validate_policy_bundle_for_scenario(checkpoint, scenario_components=components)
    policy = GatedPolicy.from_checkpoint(checkpoint)
    model = policy.model
    graph = components.graph
    labels = handoff["protocol"]["episode_seeds"][:2]
    horizon = handoff["horizon"]
    simulator = NativeSimulator(components, 2, horizon, labels)
    saved = _native_tensors(evaluation)
    sku_ids = [701, 702, 720, 750, 1701, 1702, 1720, 1750]
    sku_indices = torch.tensor([graph.sku_id_to_idx[sku] for sku in sku_ids])
    records: dict[str, list[torch.Tensor]] = {
        key: []
        for key in (
            "gate_probability",
            "conditional_quantity",
            "requested",
            "accepted",
            "inventory_before",
            "inventory_after_arrivals",
            "inventory_after",
            "pipeline_before",
            "demand",
            "lost_sales",
            "raw_features",
        )
    }
    parity = {name: True for name in saved}
    route_action_index = torch.full((graph.num_skus, graph.num_edges), -1)
    route_action_index[graph.action_sku, graph.action_edge] = torch.arange(
        graph.num_actions
    )
    for day in range(horizon):
        state = simulator.state
        features = model.features_from_state(state)
        logits, quantity, _ = model(features)
        effective = effective_gate_logits(
            logits, model.supported_mask, model.exploration_floor
        )
        action = model.decode((effective >= 0).to(quantity.dtype), quantity)
        parity["actions"] &= torch.equal(action, saved["actions"][:2, day])
        records["raw_features"].append(features[:, sku_indices].clone())
        records["gate_probability"].append(effective.sigmoid()[:, sku_indices].clone())
        records["conditional_quantity"].append(
            (model.bounds * quantity.sigmoid())[:, sku_indices].clone()
        )
        records["requested"].append(
            model.flat_to_routes(action)[:, sku_indices].clone()
        )
        records["inventory_before"].append(state.inventory[:, :, sku_indices].clone())
        records["pipeline_before"].append(
            state.pipeline[:, :, sku_indices].sum(-1).clone()
        )
        demand = saved["demand"][:2, day]
        lead_times = saved["lead_times"][:2, day].long()
        result = step(
            state=state,
            actions=action,
            graph=graph,
            demand_sampler=components.demand_sampler,
            lead_time_module=components.lead_time_module,
            episode_length=horizon,
            cost_module=components.cost_module,
            demand_override=demand,
            lead_time_override=lead_times,
            compute_detailed_costs=True,
            buffers=simulator.buffers,
        )
        if not isinstance(result, tuple):
            raise TypeError("Native detailed-cost output is missing")
        inbound = torch.zeros_like(state.inventory)
        inbound.scatter_add_(
            1,
            graph.edge_dst.view(1, -1, 1).expand_as(state.realized_shipments),
            state.realized_shipments,
        )
        actual = {
            "inventory": state.inventory,
            "inventory_after_arrivals": state.inventory_after_arrivals,
            "demand": state.demand,
            "lost_sales": state.lost_sales,
            "costs": state.costs,
            "costs_by_node_sku": result[1],
            "realized_inbound_shipments_by_node_sku": inbound,
            "lead_times": lead_times.to(saved["lead_times"].dtype),
        }
        for name, tensor in actual.items():
            parity[name] &= torch.equal(tensor, saved[name][:2, day])
        if not all(parity.values()):
            raise ValueError(f"Replay differs at day {day}: {parity}")
        records["accepted"].append(
            state.realized_shipments[:, :, sku_indices].transpose(1, 2).clone()
        )
        records["inventory_after_arrivals"].append(
            state.inventory_after_arrivals[:, :, sku_indices].clone()
        )
        records["inventory_after"].append(state.inventory[:, :, sku_indices].clone())
        records["demand"].append(state.demand[:, :, sku_indices].clone())
        records["lost_sales"].append(state.lost_sales[:, :, sku_indices].clone())
        resolve_policy_inputs(
            state,
            graph,
            components.demand_sampler,
            components.lead_time_module,
            components.cost_module,
        )
    tensors = {key: torch.stack(value) for key, value in records.items()}
    prefix = f"seed{seed}-update{update}"
    torch.save(tensors, output / f"{prefix}-trace.pt")
    rows = []
    for position, sku_id in enumerate(sku_ids):
        sku_index = int(sku_indices[position])
        for edge in range(graph.num_edges):
            if not bool(model.eligible_mask[sku_index, edge]):
                continue
            source, destination = int(graph.edge_src[edge]), int(graph.edge_dst[edge])
            for window, start in (("measurement", 60), ("late", 300)):
                probability = tensors["gate_probability"][start:, :, position, edge]
                requested = tensors["requested"][start:, :, position, edge]
                accepted = tensors["accepted"][start:, :, position, edge]
                conditional = tensors["conditional_quantity"][start:, :, position, edge]
                rows.append(
                    {
                        "seed": seed,
                        "update": update,
                        "sku_id": sku_id,
                        "edge": edge,
                        "source": source,
                        "destination": destination,
                        "source_name": graph.node_idx_to_name[source],
                        "destination_name": graph.node_idx_to_name[destination],
                        "window": window,
                        "supported": bool(model.supported_mask[sku_index, edge]),
                        "gate_probability_min": float(probability.min()),
                        "gate_probability_max": float(probability.max()),
                        "gate_probability_mean": float(probability.mean()),
                        "positive_request_days": int((requested > 0).sum()),
                        "requested_units": float(requested.sum()),
                        "accepted_units": float(accepted.sum()),
                        "conditional_quantity_mean": float(conditional.mean()),
                        "source_on_hand_mean": float(
                            tensors["inventory_after_arrivals"][
                                start:, :, source, position
                            ].mean()
                        ),
                        "destination_on_hand_mean": float(
                            tensors["inventory_after_arrivals"][
                                start:, :, destination, position
                            ].mean()
                        ),
                        "route_pipeline_mean": float(
                            tensors["pipeline_before"][start:, :, edge, position].mean()
                        ),
                    }
                )
    pd.DataFrame(rows).to_csv(output / f"{prefix}-route-summary.csv", index=False)
    manifest = {
        "seed": seed,
        "update": update,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "evaluation": str(evaluation),
        "episode_labels": labels,
        "horizon": horizon,
        "warmup": 60,
        "late_start_zero_based": 300,
        "sku_ids": sku_ids,
        "parity": parity,
        "seconds": time.monotonic() - started,
        "replay": "Saved exogenous tensors supplied to native public transition; original actions and all nine trajectory tensors match exactly.",
        "trace_shapes": {key: list(tensor.shape) for key, tensor in tensors.items()},
    }
    write_json(output / f"{prefix}-replay.json", manifest)
    print(
        json.dumps(
            {key: manifest[key] for key in ("seed", "update", "parity", "seconds")}
        ),
        flush=True,
    )


def main() -> None:
    """Run saved-output summaries and an explicitly selected CPU replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43))
    parser.add_argument("--update", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.seed is None:
        _summarize_pairs(args.results, args.output)
    elif args.update is None:
        parser.error("--update is required for a replay")
    else:
        _replay(args.results, args.output, args.seed, args.update)


if __name__ == "__main__":
    main()
