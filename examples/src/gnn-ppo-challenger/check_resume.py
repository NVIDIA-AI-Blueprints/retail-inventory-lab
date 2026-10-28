# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Saved-batch optimizer/RNG/native-state continuation equivalence on CPU."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from inventory_lab.config import load_scenario_components
from numerics import initialize, optimizer, ppo_loss
from reference.artifacts import write_json
from reference.collector import NativeCollector
from rollout import collect, minibatch


def main() -> None:
    """Compare uninterrupted and restored model/Adam/sampling/collector continuations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    p, _, model = initialize(args.teacher, c, "dense")
    col = NativeCollector(c, p, [51_320_000, 51_320_001], horizon=8)
    rng = torch.Generator().manual_seed(42_100)
    shuffle = torch.Generator().manual_seed(42_200)
    opt = optimizer(model)
    batch = collect(model, p, col, rng, 2, [])

    def update(current, current_opt, current_shuffle) -> None:
        """Apply one identical, independently shuffled SKU update to a saved batch."""
        ids = torch.randperm(len(batch["returns"]), generator=current_shuffle)[:256]
        sku = ids % 2000
        local = minibatch(batch, ids)
        loss, _ = ppo_loss(
            current(p.features(local["dynamic"], sku), sku), local, p.q_scale[sku]
        )
        current_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            current.parameters(), 0.5, error_if_nonfinite=True
        )
        current_opt.step()

    update(model, opt, shuffle)
    saved = copy.deepcopy(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "collector": col.snapshot(),
            "sampling": rng.get_state(),
            "shuffle": shuffle.get_state(),
        }
    )
    torch.save(saved, args.output / "state.pt")
    update(model, opt, shuffle)
    continued = collect(model, p, col, rng, 2, [])
    _, _, restored = initialize(args.teacher, c, "dense")
    state = torch.load(args.output / "state.pt", weights_only=True)
    restored.load_state_dict(state["model"])
    restored_opt = optimizer(restored)
    restored_opt.load_state_dict(state["optimizer"])
    restored_col = NativeCollector(c, p, [51_320_000, 51_320_001], horizon=8)
    restored_col.restore(state["collector"])
    restored_rng = torch.Generator().set_state(state["sampling"])
    restored_shuffle = torch.Generator().set_state(state["shuffle"])
    update(restored, restored_opt, restored_shuffle)
    replay = collect(restored, p, restored_col, restored_rng, 2, [])
    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, restored.state_dict()[key], rtol=0, atol=0)
    for key, tensor in continued.items():
        torch.testing.assert_close(tensor, replay[key], rtol=0, atol=0)
    for identifier, values in opt.state_dict()["state"].items():
        for key, tensor in values.items():
            torch.testing.assert_close(
                tensor,
                restored_opt.state_dict()["state"][identifier][key],
                rtol=0,
                atol=0,
            )
    for key in ("demand_rng", "lead_rng"):
        torch.testing.assert_close(
            col.snapshot()[key], restored_col.snapshot()[key], rtol=0, atol=0
        )
    write_json(
        args.output / "check.json",
        {
            "passed": True,
            "uninterrupted_restored_model_exact": True,
            "adam_state_exact": True,
            "shuffled_update_exact": True,
            "sampling_and_native_trajectory_exact": True,
            "device": "cpu",
            "training_horizon": 8,
            "not_policy_quality": True,
        },
    )


if __name__ == "__main__":
    main()
