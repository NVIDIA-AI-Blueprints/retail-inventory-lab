# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check KL synchronization cadence and rejection of nonfinite gradients."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
import train
from collection import NativeSimulator
from config import PPOConfig
from inventory_lab.config import load_scenario_components
from objective import PPOObjective

from common.evaluation import write_json
from common.policy_bundle import load_policy_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    raw = PPOConfig.read(args.config).model_dump()
    raw["runtime"].update(device="cpu", world_size=1, num_envs=2)
    raw.update(horizon=8, critic_warmup_rollouts=1, imitation_anchor=None)
    raw["protocol"]["training"].update(
        total_steps=16, rollout_length=8, update_epochs=1
    )
    components = load_scenario_components(raw["scenario"])
    raw["protocol"]["training"]["minibatch_size"] = 2 * components.graph.num_skus
    raw["protocol"]["checkpoint_every_updates"] = 1
    original_forward = PPOObjective.forward
    original_reduce = train.allreduce_sum

    def run(config, model, output):
        torch.manual_seed(71)
        output.mkdir()
        train.train_ppo(
            model,
            model,
            NativeSimulator(components, 2, 8, [71, 72]),
            config=config,
            output_dir=output,
            rank=0,
            world_size=1,
            seed=71,
            global_num_envs=2,
            metadata={},
        )

    checks = {}
    for interval, expected_checks, expected_steps in (
        (1, [1, 2, 3], 2),
        (4, [1, 5], 4),
        (99, [1, 8], 7),
    ):
        raw["kl_check_interval"] = interval
        config = PPOConfig.model_validate(raw)
        actor_batches = 0
        checked_batches = []

        def scripted_kl(self, *inputs, **kwargs):
            nonlocal actor_batches
            loss, stats = original_forward(self, *inputs, **kwargs)
            if kwargs["actor_enabled"]:
                actor_batches += 1
            stats["approx_kl"] = loss.new_full(
                (), 2 * config.protocol.training.target_kl if actor_batches >= 3 else 0
            )
            return loss, stats

        def observe_reduce(value):
            if value.ndim == 0:
                checked_batches.append(actor_batches)
            return original_reduce(value)

        model, _ = load_policy_bundle(args.checkpoint)
        output = args.output / f"interval-{interval}"
        with (
            patch.object(PPOObjective, "forward", scripted_kl),
            patch.object(train, "allreduce_sum", observe_reduce),
        ):
            run(config, model, output)
        assert checked_batches == expected_checks, checked_batches
        rows = [
            json.loads(line)
            for line in (output / "training-curve.jsonl").read_text().splitlines()
        ]
        assert rows[0]["optimizer_steps"] == 8 and not rows[0]["stopped_for_kl"]
        assert (
            rows[1]["optimizer_steps"] == expected_steps and rows[1]["stopped_for_kl"]
        )
        checks[str(interval)] = {
            "checked_actor_batches": checked_batches,
            "optimizer_steps": expected_steps,
        }

    raw.pop("kl_check_interval")
    assert PPOConfig.model_validate(raw).kl_check_interval == 1
    raw["critic_warmup_rollouts"] = 0
    model, _ = load_policy_bundle(args.checkpoint)
    handles = [
        p.register_hook(lambda grad: torch.full_like(grad, float("inf")))
        for p in model.parameters()
    ]
    try:
        with patch.object(
            torch.optim.Adam,
            "step",
            side_effect=AssertionError("Unsafe optimizer step"),
        ):
            run(PPOConfig.model_validate(raw), model, args.output / "nonfinite")
    except RuntimeError as error:
        assert "Nonfinite PPO gradient norm" in str(error), str(error)
    else:
        raise AssertionError("Nonfinite gradients were accepted")
    finally:
        for handle in handles:
            handle.remove()
    write_json(
        args.output / "checks.json",
        {
            "kl_cadence": checks,
            "warmup_skips_kl_collectives": True,
            "default_cadence_preserves_every_minibatch_check": True,
            "nonfinite_gradients_rejected_before_optimizer": True,
        },
    )


if __name__ == "__main__":
    main()
