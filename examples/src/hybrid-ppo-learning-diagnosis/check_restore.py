# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact CPU collector, model, optimizer and independent RNG restoration check."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from continuation import ContinuationTrainer, tensor_hash
from inventory_lab.config import load_scenario_components
from policy import load_bundle
from simulation import Collector, write_json


def main() -> None:
    """Compare a continued collection with a fresh reconstruction from saved state."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root=args.frozen / "scenario", device="cpu"
    )
    manifest = {
        "actor_lr": 1e-5,
        "clip": 0.2,
        "rng_seed": 946600001,
        "seed": 946600001,
        "training_labels": list(range(946600010, 946600074)),
        "remaining_updates": 1,
        "critic_only_updates": 0,
        "U_spent": 283,
    }

    def build() -> ContinuationTrainer:
        """Construct a disposable two-environment, two-day collector."""
        hybrid = load_bundle(args.frozen / "checkpoints/source", c)
        trainer = ContinuationTrainer(c, hybrid.projection, hybrid.actor, manifest)
        trainer.num_envs = 2
        trainer.next_group = 2
        trainer.rollout = 2
        trainer.col = Collector(c, manifest["training_labels"][:2], hash_streams=True)
        return trainer

    first = build()
    first.collect()
    first.save(args.output / "state.pt")
    expected = first.collect()
    restored = build()
    restored.restore(args.output / "state.pt")
    actual = restored.collect()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    if first.col.hashes() != restored.col.hashes():
        raise ValueError("Restored native streams diverged")
    write_json(
        args.output / "result.json",
        {
            "passed": True,
            "exact_batch_fields": sorted(actual),
            "stream_hashes": first.col.hashes(),
            "batch_hash": tensor_hash(actual),
            "native_days_first": 4,
            "native_days_restored": 2,
            "hash_replay_draws": 2,
            "horizon": 425,
            "note": "CPU restoration; not a claim of CPU/CUDA RNG equivalence",
        },
    )


if __name__ == "__main__":
    main()
