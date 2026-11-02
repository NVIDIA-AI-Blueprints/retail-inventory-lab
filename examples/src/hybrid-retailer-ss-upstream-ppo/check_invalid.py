# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prove invalid actions are rejected before native transition or exogenous draws."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from inventory_lab.config import load_scenario_components
from policy import Actor, FrozenSS, Projection, load_thresholds
from simulation import write_json
from training import Trainer


def main() -> None:
    """Inject a primary-location overflow into a disposable CPU actor, then inspect failure evidence."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    p = Projection(
        c,
        FrozenSS(
            c.graph,
            load_thresholds(Path("configs/policies/hybrid_frozen_retailers.yaml")),
        ),
    )
    actor = Actor(p.features_count)
    actor.bind_reference(p)
    trainer = Trainer(
        c,
        p,
        actor,
        [925000000, 925000001],
        42,
        0.00003,
        0.1,
        num_envs=2,
        rollout=8,
        epochs=1,
    )
    original_inventory = trainer.col.state.inventory.clone()
    demand_rng = trainer.col.demand_rng.get_state().clone()
    lead_rng = trainer.col.lead_rng.get_state().clone()
    with torch.no_grad():
        actor.quantities.bias[[0, 2]] = 1000
        actor.gates.bias.fill_(20)
    try:
        trainer.collect()
    except FloatingPointError as error:
        trainer.save_failure(args.output / "expected-invalid-snapshot.pt", error)
    else:
        raise RuntimeError("Injected primary exponential overflow was accepted")
    if trainer.col.day != 0:
        raise RuntimeError("Native transition executed despite invalid policy request")
    torch.testing.assert_close(
        trainer.col.state.inventory, original_inventory, rtol=0, atol=0
    )
    torch.testing.assert_close(
        trainer.col.demand_rng.get_state(), demand_rng, rtol=0, atol=0
    )
    torch.testing.assert_close(
        trainer.col.lead_rng.get_state(), lead_rng, rtol=0, atol=0
    )
    snapshot = torch.load(
        args.output / "expected-invalid-snapshot.pt",
        map_location="cpu",
        weights_only=True,
    )
    if snapshot["alternative"] or snapshot["day"] != 0 or not snapshot["source_hashes"]:
        raise ValueError("Failure snapshot did not identify the injected primary path")
    invalid_action = p.rule(trainer.col.state)
    invalid_action[0, 0] = float("nan")
    try:
        trainer.col.advance(invalid_action)
    except FloatingPointError:
        pass
    else:
        raise RuntimeError("Native adapter accepted an injected NaN action")
    if trainer.col.day != 0:
        raise RuntimeError("Native adapter changed day on invalid action")
    write_json(
        args.output / "checks.json",
        {
            "expected_rejection_passed": True,
            "synthetic_fault_in_disposable_actor": True,
            "native_transitions_executed": 0,
            "native_rngs_unchanged": True,
            "snapshot_primary_route_identified": True,
            "snapshot_route": snapshot["route"],
            "snapshot_fields": sorted(snapshot),
            "training_artifacts_modified": False,
        },
    )


if __name__ == "__main__":
    main()
