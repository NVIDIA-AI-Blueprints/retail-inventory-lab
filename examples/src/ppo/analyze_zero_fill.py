# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Audit saved zero-fill flows and compare frozen actors on identical states."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from common.evaluation import sha256
from common.gated_mlp_policy.distribution import effective_gate_logits
from common.gated_mlp_policy.policy import GatedPolicy


@torch.no_grad()
def audit_flows(root: Path, output: Path) -> None:
    """Verify every late zero-fill pair using all 32 original saved episodes."""
    failures = pd.read_csv(output / "zero-fill-pairs.csv")
    graph = GatedPolicy.from_checkpoint(
        root / "seed42/policy_update_000320.pt"
    ).model.graph_contract
    rows = []
    for seed in (42, 43):
        for update in (320, 400):
            failed = failures[
                (failures.seed == seed)
                & (failures["update"] == update)
                & (failures.window == "late")
            ]
            evaluation = root / f"seed{seed}-development" / f"update-{update:06d}"
            handoff = json.loads((evaluation / "handoff.json").read_text())
            native = evaluation / handoff["native_output"] / "trajectories"
            saved = {
                name: torch.load(native / f"{name}.pt", mmap=True, weights_only=True)
                for name in (
                    "actions",
                    "realized_inbound_shipments_by_node_sku",
                    "inventory_after_arrivals",
                    "demand",
                    "lost_sales",
                )
            }
            requested = saved["actions"][:, 300:].sum((0, 1))
            inbound = saved["realized_inbound_shipments_by_node_sku"][:, 300:].sum(
                (0, 1)
            )
            inventory = saved["inventory_after_arrivals"][:, 300:].sum((0, 1))
            for pair in failed.itertuples():
                node, sku_id = int(pair.node_idx), int(pair.sku_id)
                sku = graph["sku_id_to_idx"][sku_id]
                primary_dc = 4 if node in (6, 7) else 5
                routes = graph["action_sku"] == sku
                edges = graph["action_edge"]
                retailer_routes = routes & (graph["edge_dst"][edges] == node)
                primary_routes = retailer_routes & (
                    graph["edge_src"][edges] == primary_dc
                )
                supplier_routes = routes & (graph["edge_dst"][edges] == primary_dc)
                demand = saved["demand"][:, 300:, node - 6, sku]
                lost = saved["lost_sales"][:, 300:, node - 6, sku]
                if not torch.equal(demand, lost) or not bool((demand.sum(1) > 0).all()):
                    raise ValueError(
                        "Reported zero fill is not exact across all 32 demanded episodes"
                    )
                rows.append(
                    {
                        "seed": seed,
                        "update": update,
                        "node": node,
                        "sku_id": sku_id,
                        "primary_dc": primary_dc,
                        "demand_units_all_episodes": float(demand.sum()),
                        "reference_fill": pair.reference_fill_rate,
                        "store_requested_units": float(
                            requested[retailer_routes].sum()
                        ),
                        "primary_store_requested_units": float(
                            requested[primary_routes].sum()
                        ),
                        "alternate_store_requested_units": float(
                            requested[retailer_routes & ~primary_routes].sum()
                        ),
                        "store_accepted_units": float(inbound[node, sku]),
                        "primary_dc_supplier_requested_units": float(
                            requested[supplier_routes].sum()
                        ),
                        "primary_dc_accepted_units": float(inbound[primary_dc, sku]),
                        "primary_dc_available_stock_sum": float(
                            inventory[primary_dc, sku]
                        ),
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "all-failing-pair-flow-audit.csv", index=False)
    print(
        frame.groupby(["seed", "update"])[
            [
                "store_requested_units",
                "store_accepted_units",
                "primary_dc_supplier_requested_units",
                "primary_dc_available_stock_sum",
            ]
        ]
        .agg(["min", "max"])
        .to_string(),
        flush=True,
    )


@torch.no_grad()
def compare_same_states(root: Path, output: Path, parent_root: Path) -> None:
    """Compare frozen policies on identical depleted states from update 320."""
    rows = []
    indices = torch.tensor([700, 701, 719, 749, 1700, 1701, 1719, 1749])
    for seed, sku, edge, position in ((42, 701, 0, 0), (43, 1701, 5, 4)):
        trace = torch.load(output / f"seed{seed}-update320-trace.pt", weights_only=True)
        raw = trace["raw_features"][300:]
        for label in ("parent", "280", "300", "320", "400"):
            checkpoint = (
                parent_root / f"seed{seed}/policy.pt"
                if label == "parent"
                else root / f"seed{seed}/policy_update_{int(label):06d}.pt"
            )
            model = GatedPolicy.from_checkpoint(checkpoint).model
            logits, quantity, residual = model.actor(model.encoder(raw))
            effective = effective_gate_logits(
                logits, model.supported_mask[indices], model.exploration_floor
            )
            loc = torch.where(
                model.supported_mask[indices],
                quantity,
                model.prior_logits[indices] + residual,
            )
            probability = effective.sigmoid()[..., position, edge]
            quantity = (model.bounds[indices] * loc.sigmoid())[..., position, edge]
            rows.append(
                {
                    "seed": seed,
                    "sku_id": sku,
                    "edge": edge,
                    "evaluated_checkpoint": label,
                    "checkpoint_sha256": sha256(checkpoint),
                    "states_from_update": 320,
                    "window": "late",
                    "p_min": float(probability.min()),
                    "p_mean": float(probability.mean()),
                    "p_max": float(probability.max()),
                    "open_fraction": float((probability >= 0.5).float().mean()),
                    "conditional_quantity_mean": float(quantity.mean()),
                }
            )
        training = pd.read_json(root / f"seed{seed}/training-curve.jsonl", lines=True)
        training[training["update"] >= 260].to_csv(
            output / f"seed{seed}-late-training-curve.csv", index=False
        )
    pd.DataFrame(rows).to_csv(output / "same-state-gate-comparison.csv", index=False)


def main() -> None:
    """Persist an independent flow audit and policy comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parents", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    audit_flows(args.results, args.output)
    compare_same_states(args.results, args.output, args.parents)


if __name__ == "__main__":
    main()
