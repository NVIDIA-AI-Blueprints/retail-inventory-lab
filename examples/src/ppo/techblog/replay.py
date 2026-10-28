# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay the uploaded policy through original and clean native evaluators."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from artifacts import load_bundle, write_json
from check import _equal, _original
from evaluation import evaluate
from inventory_lab.config import load_scenario_components
from inventory_lab.sim.state import SimState


def main() -> None:
    """Require exact 545-day development trajectory and native tensor parity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-source", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--uploaded-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cuda"
    )
    original = _original(args.original_source, args.initial, "cuda", 32)
    projection, distribution, _ = load_bundle(args.uploaded_bundle, components)
    old_projection = original.Projection(components)
    old_projection.load_state_dict(projection.state_dict())
    old_actor = original.Actor(635)
    old_distribution = original.Distribution(
        original.Policy(old_projection, old_actor), components
    )
    old_distribution.load_state_dict(distribution.state_dict())

    def clean_policy(state: SimState) -> torch.Tensor:
        """Use the clean deterministic uploaded-policy decoder."""
        return projection.native(distribution.decode(projection(state)))

    def original_policy(state: SimState) -> torch.Tensor:
        """Use the original deterministic uploaded-policy decoder."""
        return old_projection.native(old_distribution.decode(old_projection(state)))

    seeds = list(range(71000, 71032))
    start = time.perf_counter()
    evaluate(components, projection, clean_policy, seeds, args.output / "clean")
    clean_seconds = time.perf_counter() - start
    original.evaluate(
        components, old_projection, original_policy, seeds, args.output / "original"
    )
    for filename in ["episodes.json", "streams.json"]:
        _equal(
            json.loads((args.output / "clean" / filename).read_text()),
            json.loads((args.output / "original" / filename).read_text()),
            filename,
        )
    clean = torch.load(
        args.output / "clean/details.pt", map_location="cpu", weights_only=True
    )
    old = torch.load(
        args.output / "original/details.pt", map_location="cpu", weights_only=True
    )
    count = 0
    for key in ["kpis", "costs_by_node_sku", "route_stats", "seeds"]:
        count += _equal(clean[key], old[key], key)
    write_json(
        args.output / "replay.json",
        {
            "passed": True,
            "native_trajectory_rows_exact": 32,
            "exact_native_and_diagnostic_tensors": count,
            "actual_streams_exact": True,
            "warmup_days": 180,
            "measurement_days": 365,
            "physical_state_preserved_at_warmup": True,
            "development_labels": seeds,
            "clean_32_trajectory_seconds": clean_seconds,
            "full_1000_test_replay_deferred_until_new_candidate_is_frozen": True,
        },
    )


if __name__ == "__main__":
    main()
