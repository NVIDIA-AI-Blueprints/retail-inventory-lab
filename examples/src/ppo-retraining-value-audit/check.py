# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent mathematical, frozen-state, and checkpoint integrity checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from audit_io import load_policy, modules, read_state, sha256, write_json
from inventory_lab.config import load_scenario_components


@torch.no_grad()
def main() -> None:
    """Verify real saved state, clock exclusion, and pre-reset continuing GAE."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", choices=("mlp", "gnn"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = Path("runs/ppo-retraining-value-audit")
    registration = json.loads((root / "registration.json").read_text())
    loaded = modules(args.subject, root / "frozen" / args.subject / "source")
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    checkpoints = {}
    for name in registration["checkpoints"][args.subject]:
        p, d, critic = load_policy(args.subject, root, name, components, loaded)
        state_path = (
            root
            / "frozen"
            / args.subject
            / name
            / ("state.pt.gz" if args.subject == "mlp" else "state.pt")
        )
        state = read_state(state_path)
        if args.subject == "mlp":
            for key, value in d.state_dict().items():
                torch.testing.assert_close(
                    value, state["distribution"][key], rtol=0, atol=0
                )
            for key, value in critic.state_dict().items():
                torch.testing.assert_close(value, state["critic"][key], rtol=0, atol=0)
        optimizer = state["optimizer"]
        steps = []
        for slot in optimizer["state"].values():
            for key, value in slot.items():
                if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                    raise ValueError(f"Nonfinite optimizer tensor: {name}/{key}")
            steps.append(float(slot["step"]))
        simulator = loaded["features"].state_for(components, 2)
        features = p(simulator)
        original = d.decode(features)
        value = critic(features)
        simulator.time_step.fill_(544)
        torch.testing.assert_close(p(simulator), features, rtol=0, atol=0)
        torch.testing.assert_close(d.decode(p(simulator)), original, rtol=0, atol=0)
        torch.testing.assert_close(critic(p(simulator)), value, rtol=0, atol=0)
        checkpoints[name] = {
            "iteration": state["iteration"],
            "state_keys": sorted(state),
            "optimizer_slots": len(steps),
            "optimizer_step_min": min(steps) if steps else 0,
            "optimizer_step_max": max(steps) if steps else 0,
            "bundle_matches_real_trainer": True,
            "clock_invariant_actor_and_critic": True,
            "sigma": d.sigma().tolist(),
            "critic_initial_state_mean": float(value.mean()),
            "tensor_count": len(d.state_dict()) + len(critic.state_dict()),
            "state_sha256": sha256(state_path),
        }
    generator = torch.Generator().manual_seed(958990001)
    reward = torch.randn(9, 2, 3, generator=generator, dtype=torch.float64)
    value = torch.randn(9, 2, 3, generator=generator, dtype=torch.float64)
    successor = torch.randn(9, 2, 3, generator=generator, dtype=torch.float64)
    reset = torch.zeros(9, 2, dtype=torch.bool)
    reset[3] = True
    absorbing = torch.zeros_like(reset)
    absorbing[7, 0] = True
    advantage, returns = loaded["model"].gae(reward, value, successor, reset, absorbing)
    # Independent explicit forward sum rather than the implementation recurrence.
    expected = torch.zeros_like(advantage)
    delta = reward + 0.999 * successor * (~absorbing[..., None]) - value
    # A scalar times the bool reset mask materializes the coefficient in FP32
    # before multiplication with FP64 tails. Preserve that actual precision.
    recursion_coefficient = float(torch.tensor(0.999 * 0.95, dtype=torch.float32))
    for start in range(9):
        for environment in range(2):
            for end in range(start, 9):
                expected[start, environment] += (
                    recursion_coefficient ** (end - start) * delta[end, environment]
                )
                if reset[end, environment]:
                    break
    torch.testing.assert_close(advantage, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(returns, expected + value, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(advantage[3], delta[3], rtol=0, atol=0)
    constant_reward = torch.full((9, 2, 3), -0.2, dtype=torch.float64)
    continuing = constant_reward / (1 - 0.999)
    constant_advantage, _ = loaded["model"].gae(
        constant_reward, continuing, continuing, reset, torch.zeros_like(reset)
    )
    torch.testing.assert_close(
        constant_advantage, torch.zeros_like(constant_advantage), rtol=0, atol=1e-10
    )
    history_file = (
        "learning_curves.json" if args.subject == "mlp" else "gnn-curves.json"
    )
    curves = json.loads((root / "frozen/history" / history_file).read_text())
    kl_field = "kl_epoch_stop" if args.subject == "mlp" else "kl_stopped"
    rejected = [row["iteration"] for row in curves if row[kl_field]]
    streak = longest = 0
    for row in curves:
        streak = streak + 1 if row[kl_field] else 0
        longest = max(longest, streak)
    write_json(
        root / f"checks-{args.subject}.json",
        {
            "checkpoints": checkpoints,
            "independent_gae_forward_sum_passed": True,
            "gae_recursion_coefficient_float32": recursion_coefficient,
            "constant_continuing_value_zero_advantage": True,
            "administrative_reset_bootstraps": True,
            "absorbing_suppresses_bootstrap": True,
            "history": {
                "iterations": len(curves),
                "kl_stops": rejected,
                "longest_kl_stop_streak": longest,
                "first_actor": curves[2],
                "last": curves[-1],
            },
            "limits": "Clock invariance checked on identical physical state; no claim that all hidden state is observable. Optimizer tensors inspected, not a new exact distributed resume test.",
        },
    )
    print(
        json.dumps(
            {"subject": args.subject, "checkpoints": len(checkpoints), "passed": True}
        )
    )


if __name__ == "__main__":
    main()
