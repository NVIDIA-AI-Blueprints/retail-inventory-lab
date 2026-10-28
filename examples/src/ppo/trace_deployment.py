# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trace a calibrated supplier gate on the first saved native episode pair.

This focused diagnostic preserves native dynamics and saved exogenous streams.
It records six previously affected SKUs; its two episodes do not select policies
or replace the full development evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import torch
from inventory_lab.config import (
    EvaluationProtocol,
    RuntimeConfig,
    load_scenario_components,
    scenario_components_digest,
)
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim import step
from inventory_lab.sim.policy_inputs import resolve_policy_inputs

from common.evaluation import evaluation_provenance, sha256, write_json
from common.gated_mlp_policy.distribution import effective_gate_logits
from common.gated_mlp_policy.model import GatedActorCritic
from common.gated_mlp_policy.policy import GatedPolicy
from common.policy_bundle import validate_policy_bundle_for_scenario
from ppo.collection import NativeSimulator
from ppo.deployment import DeploymentPolicy

SKU_IDS = (701, 702, 1701, 1702, 1703, 1704)


def _summarize(
    output: Path,
    tensors: dict[str, torch.Tensor],
    saved: dict[str, torch.Tensor],
    graph: CompiledGraph,
    model: GatedActorCritic,
    indices: torch.Tensor,
    windows: tuple[tuple[str, int], ...],
    horizon: int,
) -> None:
    """Export native route flows and means of the two episode fill ratios."""
    routes: list[dict[str, object]] = []
    pairs: list[dict[str, object]] = []
    upstream: list[dict[str, object]] = []
    supplier_edges = model.graph_contract["supplier_mask"][graph.edge_src]
    for position, sku_id in enumerate(SKU_IDS):
        sku_index = int(indices[position])
        for window, start in windows:
            for edge in range(graph.num_edges):
                if not bool(model.eligible_mask[sku_index, edge]):
                    continue
                probability = tensors["gate_probability"][start:, :, position, edge]
                requested = tensors["requested"][start:, :, position, edge]
                accepted = tensors["accepted"][start:, :, position, edge]
                source = int(graph.edge_src[edge])
                destination = int(graph.edge_dst[edge])
                routes.append(
                    {
                        "sku_id": sku_id,
                        "window": window,
                        "edge": edge,
                        "source_node_index": source,
                        "destination_node_index": destination,
                        "source_name": graph.node_idx_to_name[source],
                        "destination_name": graph.node_idx_to_name[destination],
                        "supported": bool(model.supported_mask[sku_index, edge]),
                        "supplier_route": bool(supplier_edges[edge]),
                        "gate_probability_min": float(probability.min()),
                        "gate_probability_mean": float(probability.mean()),
                        "gate_probability_max": float(probability.max()),
                        "positive_request_episode_days": int((requested > 0).sum()),
                        "requested_units_both_episodes": float(requested.sum()),
                        "accepted_units_both_episodes": float(accepted.sum()),
                        "conditional_quantity_mean": float(
                            tensors["conditional_quantity"][
                                start:, :, position, edge
                            ].mean()
                        ),
                    }
                )
            for destination in torch.unique(graph.edge_dst[supplier_edges]).tolist():
                selected = supplier_edges & (graph.edge_dst == destination)
                requested = tensors["requested"][start:, :, position, selected]
                accepted = tensors["accepted"][start:, :, position, selected]
                upstream.append(
                    {
                        "sku_id": sku_id,
                        "dc_node_index": destination,
                        "dc_name": graph.node_idx_to_name[destination],
                        "window": window,
                        "requested_units_both_episodes": float(requested.sum()),
                        "accepted_units_both_episodes": float(accepted.sum()),
                        "positive_request_episode_days": int(
                            (requested.sum(-1) > 0).sum()
                        ),
                        "dc_on_hand_after_arrivals_mean": float(
                            tensors["inventory_after_arrivals"][
                                start:, :, destination, position
                            ].mean()
                        ),
                    }
                )
            for retailer, node in enumerate(graph.retailer_indices.tolist()):
                demand = (
                    tensors["demand"][start:, :, retailer, position].double().sum(0)
                )
                lost = (
                    tensors["lost_sales"][start:, :, retailer, position].double().sum(0)
                )
                original_demand = (
                    saved["demand"][:2, start:horizon, retailer, sku_index]
                    .double()
                    .sum(1)
                )
                original_lost = (
                    saved["lost_sales"][:2, start:horizon, retailer, sku_index]
                    .double()
                    .sum(1)
                )
                torch.testing.assert_close(demand, original_demand, rtol=0, atol=0)
                demanded = demand > 0
                candidate_fill = 1 - lost[demanded] / demand[demanded]
                original_fill = 1 - original_lost[demanded] / demand[demanded]
                pairs.append(
                    {
                        "sku_id": sku_id,
                        "retailer_node_index": node,
                        "retailer_name": graph.node_idx_to_name[node],
                        "window": window,
                        "demanded_episodes": int(demanded.sum()),
                        "demand_units_both_episodes": float(demand.sum()),
                        "lost_units_both_episodes": float(lost.sum()),
                        "candidate_pair_mean_fill": (
                            float(candidate_fill.mean()) if demanded.any() else None
                        ),
                        "original_pair_mean_fill": (
                            float(original_fill.mean()) if demanded.any() else None
                        ),
                        "candidate_episode_fill": candidate_fill.tolist(),
                        "original_episode_fill": original_fill.tolist(),
                    }
                )
    pd.DataFrame(routes).to_csv(output / "route-summary.csv", index=False)
    pd.DataFrame(upstream).to_csv(output / "supplier-flow-summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(output / "pair-summary.csv", index=False)


@torch.no_grad()
def _replay(
    checkpoint: Path,
    reference: Path,
    output: Path,
    threshold: float,
    smoke: bool,
) -> None:
    """Replay one native group with frozen calibrated gates and selected traces."""
    started = time.monotonic()
    handoff = json.loads((reference / "handoff.json").read_text())
    protocol = EvaluationProtocol.model_validate(handoff["protocol"])
    if protocol.measurement_steps is None or protocol.num_episodes < 2:
        raise ValueError("Reference must include two episodes and explicit windows")
    runtime = RuntimeConfig(device="cpu", num_envs=2, world_size=1)
    if handoff["runtime"] != runtime.model_dump(mode="json"):
        raise ValueError("Replay requires the original CPU episode-pair topology")
    checkpoint_hash = sha256(checkpoint)
    if handoff["policy"].get("checkpoint_sha256") != checkpoint_hash:
        raise ValueError("Reference evaluation must use this original checkpoint")
    horizon = 8 if smoke else protocol.warmup_steps + protocol.measurement_steps
    if horizon > handoff["horizon"]:
        raise ValueError("Replay horizon exceeds saved native trajectories")
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root=Path("configs/scenarios"), device="cpu"
    )
    if (
        scenario_components_digest(components)
        != handoff["execution_identity"]["execution_digest"]
    ):
        raise ValueError("Reference scenario differs from the current scenario")
    validate_policy_bundle_for_scenario(checkpoint, scenario_components=components)
    model = GatedPolicy.from_checkpoint(checkpoint).model
    policy = DeploymentPolicy(
        model,
        mode="upstream_threshold",
        action_seed=314159,
        upstream_threshold=threshold,
    )
    labels = protocol.episode_seeds[:2]
    policy.reset_group(labels)
    simulator = NativeSimulator(components, 2, horizon, labels)
    graph = components.graph
    indices = torch.tensor([graph.sku_id_to_idx[sku] for sku in SKU_IDS])
    native = reference / handoff["native_output"] / "trajectories"
    saved = {
        name: torch.load(native / f"{name}.pt", mmap=True, weights_only=True)
        for name in ("demand", "lead_times", "lost_sales")
    }
    windows = (
        (("smoke", 0),)
        if smoke
        else (
            ("measurement", protocol.warmup_steps),
            ("late", max(protocol.warmup_steps, horizon - 125)),
        )
    )
    output.mkdir(parents=True, exist_ok=False)
    identity = {
        "checkpoint_sha256": checkpoint_hash,
        "mode": "upstream_threshold",
        "upstream_threshold": threshold,
        "diagnostic_only": True,
    }
    provenance = evaluation_provenance(
        runtime, identity, (checkpoint, reference / "handoff.json")
    )
    revision = (
        (provenance["inventory_lab_direct_url"] or {})
        .get("vcs_info", {})
        .get("commit_id")
    )
    if revision != handoff["inventory_lab_revision"]:
        raise ValueError("Inventory Lab revision differs from the reference")
    write_json(output / "provenance.json", provenance)
    records: dict[str, list[torch.Tensor]] = {
        name: []
        for name in (
            "gate_probability",
            "conditional_quantity",
            "requested",
            "accepted",
            "inventory_before",
            "inventory_after_arrivals",
            "pipeline_before",
            "demand",
            "lost_sales",
        )
    }
    action_digest = hashlib.sha256()
    for day in range(horizon):
        state = simulator.state
        logits, quantity, _ = model(model.features_from_state(state))
        effective = effective_gate_logits(
            logits, model.supported_mask, model.exploration_floor
        )
        action = policy(state)
        if not bool(torch.isfinite(action).all() & (action >= 0).all()):
            raise ValueError(f"Invalid requested action on day {day}")
        action_digest.update(action.detach().cpu().contiguous().numpy().tobytes())
        records["gate_probability"].append(effective.sigmoid()[:, indices].clone())
        records["conditional_quantity"].append(
            (model.bounds * quantity.sigmoid())[:, indices].clone()
        )
        records["requested"].append(model.flat_to_routes(action)[:, indices].clone())
        records["inventory_before"].append(state.inventory[:, :, indices].clone())
        records["pipeline_before"].append(state.pipeline[:, :, indices].sum(-1).clone())
        # Regenerated native draws prove the saved group/seed alignment; replay
        # still passes the exact original tensors as explicit public overrides.
        native_demand = components.demand_sampler.sample(
            2, generator=simulator.demand_generator, out=simulator.buffers.demand_noise
        )
        native_lead_times = components.lead_time_module.sample(
            2, generator=simulator.lead_time_generator
        )
        demand = saved["demand"][:2, day]
        lead_times = saved["lead_times"][:2, day].long()
        if not torch.equal(native_demand, demand) or not torch.equal(
            native_lead_times, lead_times
        ):
            raise ValueError(
                f"Native exogenous draws differ from reference on day {day}"
            )
        step(
            state=state,
            actions=action,
            graph=graph,
            demand_sampler=components.demand_sampler,
            lead_time_module=components.lead_time_module,
            episode_length=horizon,
            cost_module=components.cost_module,
            demand_override=demand,
            lead_time_override=lead_times,
            buffers=simulator.buffers,
        )
        if not torch.equal(state.demand, demand):
            raise ValueError(f"Native transition demand differs on day {day}")
        records["accepted"].append(
            state.realized_shipments[:, :, indices].transpose(1, 2).clone()
        )
        records["inventory_after_arrivals"].append(
            state.inventory_after_arrivals[:, :, indices].clone()
        )
        records["demand"].append(state.demand[:, :, indices].clone())
        records["lost_sales"].append(state.lost_sales[:, :, indices].clone())
        resolve_policy_inputs(
            state,
            graph,
            components.demand_sampler,
            components.lead_time_module,
            components.cost_module,
        )
    tensors = {name: torch.stack(values) for name, values in records.items()}
    torch.save(tensors, output / "trace.pt")
    _summarize(output, tensors, saved, graph, model, indices, windows, horizon)
    report = {
        **identity,
        "checkpoint": str(checkpoint),
        "reference": str(reference),
        "evidence_level": "eight-day wiring smoke"
        if smoke
        else "two-episode diagnostic",
        "episode_labels": labels,
        "horizon": horizon,
        "warmup_steps": 0 if smoke else protocol.warmup_steps,
        "measurement_steps": 8 if smoke else protocol.measurement_steps,
        "windows": dict(windows),
        "sku_ids": list(SKU_IDS),
        "retailer_node_indices": graph.retailer_indices.tolist(),
        "node_index_to_name": graph.node_idx_to_name,
        "edge_sources": graph.edge_src.tolist(),
        "edge_destinations": graph.edge_dst.tolist(),
        "action_group_hash": action_digest.hexdigest(),
        "action_hash_contract": (
            "SHA256 concatenated float32 [2,24000] native-order action bytes for "
            "one episode group, matching evaluate_deployment stream-proof.json."
        ),
        "native_regenerated_demand_and_lead_times_equal_saved": True,
        "native_transition_demand_equal_saved": True,
        "trace_shapes": {name: list(value.shape) for name, value in tensors.items()},
        "seconds": time.monotonic() - started,
        "limitation": "Selected SKU trace over first two development episodes; no qualification or final-performance claim.",
    }
    write_json(output / "replay.json", report)
    print(json.dumps(report), flush=True)


def main() -> None:
    """Parse a frozen checkpoint, calibration threshold and saved evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--upstream-threshold", type=float, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    _replay(
        args.checkpoint,
        args.reference,
        args.output,
        args.upstream_threshold,
        args.smoke,
    )


if __name__ == "__main__":
    main()
