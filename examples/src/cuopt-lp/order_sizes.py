# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Describe recorded requested order sizes without reconstructing acceptance."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from inventory_lab.config import load_scenario_components, scenario_components_digest

from common.evaluation import write_json
from common.verify import compare, native_path, validate

LABELS = (
    "zero",
    "(0,1e-6]",
    "(1e-6,1e-3]",
    "(1e-3,0.1]",
    "(0.1,1]",
    "(1,10]",
    "(10,100]",
    "(100,infinity)",
)


def _histogram(
    actions: torch.Tensor, edges: torch.Tensor, edge_count: int, start: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accumulate per-episode/edge bins from native actions in bounded memory."""
    boundaries = actions.new_tensor([0, 1e-6, 1e-3, 0.1, 1, 10, 100])
    shape = (len(actions), edge_count * len(LABELS))
    counts = torch.zeros(shape, dtype=torch.int64)
    quantities = torch.zeros(shape, dtype=torch.float64)
    edge_offsets = edges.reshape(1, 1, -1) * len(LABELS)
    for day in range(start, actions.shape[1], 32):
        chunk = actions[:, day : day + 32]
        if not torch.isfinite(chunk).all() or (chunk < 0).any():
            raise ValueError("Recorded requested actions are invalid")
        indices = (torch.bucketize(chunk, boundaries) + edge_offsets).reshape(
            len(actions), -1
        )
        counts.scatter_add_(1, indices, torch.ones_like(indices))
        quantities.scatter_add_(1, indices, chunk.double().reshape(len(actions), -1))
    expected_lines = (actions.shape[1] - start) * actions.shape[2]
    if not bool((counts.sum(dim=1) == expected_lines).all()):
        raise ValueError("Order-size bins do not cover every native request")
    return (
        counts.reshape(len(actions), edge_count, len(LABELS)),
        quantities.reshape(len(actions), edge_count, len(LABELS)),
    )


def main() -> None:
    """Check paired native context, reconcile counts, and retain route histograms."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    compare(args.reference, args.candidate, identical=False)
    components = load_scenario_components(
        args.scenario, catalog_root="configs/scenarios", device="cpu"
    )
    graph = components.graph
    rows = []
    summary = []
    episode_count = None
    for label, root in (("reference", args.reference), ("candidate", args.candidate)):
        validate(root)
        handoff = json.loads((root / "handoff.json").read_text())
        if handoff["execution_identity"]["execution_digest"] != (
            scenario_components_digest(components)
        ):
            raise ValueError("Order-size diagnostic scenario differs")
        native = native_path(root)
        actions = torch.load(
            native / "trajectories/actions.pt", weights_only=True, mmap=True
        )
        if episode_count is not None and len(actions) != episode_count:
            raise ValueError("Order-size comparison needs equal episode counts")
        episode_count = len(actions)
        groups = torch.load(root / "native_kpis.pt", weights_only=True)
        expected_positive = torch.cat(
            [group["kpis"]["positive_requested_action_lines"] for group in groups]
        )
        records = pd.read_parquet(native / "episodes.parquet")
        for window, start in (
            ("measurement", handoff["protocol"]["warmup_steps"]),
            (
                "late",
                max(handoff["protocol"]["warmup_steps"], handoff["horizon"] - 125),
            ),
        ):
            counts, quantities = _histogram(
                actions, graph.action_edge, graph.num_edges, start
            )
            if window == "measurement":
                torch.testing.assert_close(
                    counts[:, :, 1:].sum(dim=(1, 2)).double(),
                    expected_positive.double(),
                    rtol=0,
                    atol=0,
                )
                np.testing.assert_allclose(
                    quantities.sum(dim=(1, 2)).numpy(),
                    records.total_requested_quantity.to_numpy(),
                    rtol=2e-5,
                    atol=1,
                )
            for edge in range(graph.num_edges):
                for bucket, size in enumerate(LABELS):
                    summary.append(
                        {
                            "policy": label,
                            "window": window,
                            "edge_idx": edge,
                            "size_units": size,
                            "mean_lines": float(
                                counts[:, edge, bucket].double().mean()
                            ),
                            "mean_quantity": float(quantities[:, edge, bucket].mean()),
                        }
                    )
                    for episode in range(len(actions)):
                        rows.append(
                            {
                                "policy": label,
                                "window": window,
                                "episode_id": episode,
                                "edge_idx": edge,
                                "size_units": size,
                                "lines": int(counts[episode, edge, bucket]),
                                "quantity": float(quantities[episode, edge, bucket]),
                            }
                        )
    pd.DataFrame(rows).to_parquet(args.output / "episodes.parquet", index=False)
    write_json(
        args.output / "summary.json",
        {
            "scenario": args.scenario,
            "episodes": episode_count,
            "native_positive_request_counts_exact": True,
            "native_requested_quantity_reconciled": True,
            "summary": summary,
            "interpretation": "Recorded requests only. Native acceptance, activation costs and cancelled lines remain separately reported native counters; a requested line is not assumed accepted. Quantity reconciliation allows native float32 accumulation error.",
        },
    )


if __name__ == "__main__":
    main()
