# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Eight-day CPU lifecycle check; fixture weights are never candidates."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from inventory_lab.config import load_scenario_components
from numerics import initialize, optimizer, ppo_loss
from reference.artifacts import write_json
from reference.collector import NativeCollector
from reference.evaluation import evaluate
from rollout import collect, minibatch


def main() -> None:
    """Run two warmups, two actor rollouts, checkpoint/reload, and 2+8 evaluation."""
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
    p, teacher, model = initialize(args.teacher, c, "dense")
    col = NativeCollector(c, p, [51_010_000, 51_010_001], horizon=8)
    model.distribution.actor.fit_normalization(p(col.state))
    opt = optimizer(model)
    rng = torch.Generator().manual_seed(42_100)
    groups = [list(range(base, base + 2)) for base in range(51_010_002, 51_010_010, 2)]
    curves = []
    for iteration in range(4):
        batch = collect(model, p, col, rng, 8, groups)
        for _ in range(2):
            idx = torch.randperm(len(batch["returns"]))[:128]
            b = minibatch(batch, idx)
            sku = idx % 2000
            out = model(p.features(b["dynamic"], sku), sku)
            loss, stats = ppo_loss(out, b, p.q_scale[sku], warmup=iteration < 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 0.5, error_if_nonfinite=True
            )
            opt.step()
        curves.append(
            {
                "iteration": iteration + 1,
                "critic_only": iteration < 2,
                "stats": stats.tolist(),
            }
        )
    snapshot = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "collector": col.snapshot(),
        "rng": rng.get_state(),
    }
    torch.save(snapshot, args.output / "fixture.pt")
    _, _, restored = initialize(args.teacher, c, "dense")
    restored.load_state_dict(
        torch.load(args.output / "fixture.pt", weights_only=True)["model"]
    )
    x = p(col.state)
    torch.testing.assert_close(
        model.distribution.decode(x), restored.distribution.decode(x), rtol=0, atol=0
    )

    def policy(state):
        """Decode the reloaded fixture through the original native action mapping."""
        return p.native(restored.distribution.decode(p(state)))

    evaluate(
        c,
        p,
        policy,
        [51_020_000, 51_020_001],
        args.output / "evaluation",
        warmup=2,
        measurement=8,
    )
    write_json(
        args.output / "smoke.json",
        {
            "passed": True,
            "training_horizon": 8,
            "warmups": 2,
            "actor_rollouts": 2,
            "optimizer_steps_per_rollout": 2,
            "evaluation_warmup": 2,
            "evaluation_measurement": 8,
            "curves": curves,
            "not_policy_quality": True,
        },
    )


if __name__ == "__main__":
    main()
