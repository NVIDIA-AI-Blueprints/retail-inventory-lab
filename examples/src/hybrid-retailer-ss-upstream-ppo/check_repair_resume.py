# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify complete numerical state for a budget-only repair continuation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from continuation import tensor_hash
from inventory_lab.config import load_scenario_components
from policy import FixedGateActor, load_bundle
from repair import RepairTrainer
from simulation import write_json


def main() -> None:
    """Restore without training or native transitions and compare every saved state."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--setting", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--expected-update", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    declaration = json.loads(args.manifest.read_text())
    trial = next(
        t
        for t in declaration["trials"]
        if (t["setting"], t["seed"]) == (args.setting, args.seed)
    )
    manifest = {
        **{k: v for k, v in declaration.items() if k != "trials"},
        **trial,
        "training_config_sha256": trial["config_sha256"],
        "reset": declaration["optimizer_initialization"],
    }
    saved = torch.load(args.state, map_location="cuda", weights_only=False)
    assert saved["manifest"] == manifest
    assert saved["updates"] == args.expected_update
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cuda"
    )
    source = load_bundle(Path(manifest["source"]["bundle"]), c)
    actor = FixedGateActor.from_source(source.actor, source.projection)
    trainer = RepairTrainer(c, source.projection, actor, manifest)
    # The existing strict manifest, native RNG, hash-prefix and frozen-component
    # checks remain authoritative; no keys are removed or relaxed for the resume.
    trainer.restore(args.state)
    checks = {}
    for name in ["actor", "critic", "actor_optimizer", "critic_optimizer"]:
        actual = getattr(trainer, name).state_dict()
        assert tensor_hash(actual) == tensor_hash(saved[name]), name
        checks[name] = tensor_hash(actual)
    for name, key in [
        ("rng", "sampling_rng"),
        ("shuffle", "shuffle_rng"),
        ("critic_shuffle", "critic_shuffle_rng"),
    ]:
        torch.testing.assert_close(
            getattr(trainer, name).get_state().cpu(), saved[key].cpu(), rtol=0, atol=0
        )
        checks[key] = tensor_hash({"state": saved[key]})
    torch.testing.assert_close(
        torch.get_rng_state(), saved["cpu_rng"].cpu(), rtol=0, atol=0
    )
    for actual, expected in zip(
        torch.cuda.get_rng_state_all(), saved["cuda_rng"], strict=True
    ):
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
    for key in ["updates", "steps", "next_group", "stream_evidence"]:
        assert getattr(trainer, key) == saved[key], key
    torch.testing.assert_close(trainer.support, saved["support"], rtol=0, atol=0)
    assert trainer.col.day == saved["collector"]["day"] == 425
    assert trainer.col.labels == saved["collector"]["labels"]
    assert trainer.col.hashes() == saved["collector"]["hashes"]
    for name, value in saved["collector"]["tensors"].items():
        torch.testing.assert_close(
            getattr(trainer.col.state, name), value, rtol=0, atol=0
        )
    assert trainer.next_group == args.expected_update * 32
    assert (
        trainer.col.labels
        == manifest["training_labels"][
            (args.expected_update - 1) * 32 : args.expected_update * 32
        ]
    )
    write_json(
        args.output,
        {
            "passed": True,
            "restored_update": trainer.updates,
            "next_update": trainer.updates + 1,
            "training_manifest_exact": True,
            "actor_critic_optimizers_exact": True,
            "all_owned_and_global_rngs_exact": True,
            "collector_and_streams_exact": True,
            "frozen_components_exact": True,
            "new_optimizer_updates": 0,
            "new_native_transitions": 0,
            "method": "Unchanged strict restore; replay of exogenous bytes only for hash verification",
            "hashes": checks,
        },
    )


if __name__ == "__main__":
    main()
