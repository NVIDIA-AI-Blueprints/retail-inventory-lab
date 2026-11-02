# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Matched native full-episode diagnostics with independent action random streams."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from inventory_lab.config import load_scenario_components
from inventory_lab.sim.kpi import compute_episode_kpis
from policy import Critic, load_bundle
from simulation import Collector, write_json
from training import gae


def describe(value: torch.Tensor) -> dict[str, float]:
    """Summarize a finite tensor in its original units."""
    x = value.double().flatten()
    return {
        "mean": float(x.mean()),
        "rms": float(x.square().mean().sqrt()),
        "negative_fraction": float((x < 0).double().mean()),
        "p01": float(torch.quantile(x, 0.01)),
        "p50": float(x.median()),
        "p99": float(torch.quantile(x, 0.99)),
    }


@torch.no_grad()
def run(args: argparse.Namespace) -> None:
    """Run deterministic and sampled policies with exactly matched exogenous draws."""
    torch.set_num_threads(args.threads)
    c = load_scenario_components(
        "retail_10n_2000sku_v1",
        catalog_root=args.frozen / "scenario",
        device=args.device,
    )
    declaration = json.loads((args.frozen / "manifest.json").read_text())
    labels = declaration["diagnostic_labels"][: 2 * args.groups]
    if args.label_start is not None:
        labels = list(range(args.label_start, args.label_start + 2 * args.groups))
    seeds = declaration["action_seeds"][: args.repeats]
    if args.action_seed_start is not None:
        seeds = list(
            range(args.action_seed_start, args.action_seed_start + args.repeats)
        )
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    for label in args.policies:
        bundle = (args.bundle_root or args.frozen / "checkpoints") / label
        hybrid = load_bundle(bundle, c)
        p, actor = hybrid.projection, hybrid.actor
        gate_actor = (
            load_bundle(args.frozen / "checkpoints" / args.gate_policy, c).actor
            if args.gate_policy
            else None
        )
        result_label = (
            label if gate_actor is None else f"{label}_gates_{args.gate_policy}"
        )
        critic = Critic(p.features_count).to(c.graph.device)
        state_path = bundle / "training-state.pt"
        if state_path.exists():
            saved = torch.load(
                state_path, map_location=c.graph.device, weights_only=False
            )
            critic.load_state_dict(saved["critic"])
            for key, value in actor.state_dict().items():
                torch.testing.assert_close(value, saved["actor"][key], rtol=0, atol=0)
        for mode, seed in ([] if args.sampled_only else [("deterministic", 0)]) + (
            [] if args.deterministic_only else [("sampled", seed) for seed in seeds]
        ):
            for group in range(args.groups):
                key = f"{result_label}-{mode}-{seed}-g{group}"
                if (output / f"{key}.json").exists():
                    continue
                start = time.monotonic()
                col = Collector(c, labels[2 * group : 2 * group + 2], hash_streams=True)
                rng = torch.Generator(device=c.graph.device).manual_seed(seed)
                rewards, values, successors = [], [], []
                rows = []
                behavior = []
                capture = (
                    args.capture
                    and label == "source"
                    and mode == "sampled"
                    and group == 0
                    and seed == seeds[0]
                )
                for day in range(425):
                    if day == 60:
                        col.state.reset_metrics()
                    req = p.rule(col.state)
                    dynamic = p.dynamic(col.state, req)
                    x = p.features(dynamic)
                    value = critic(x)
                    if mode == "sampled":
                        q, gate, u, lp, z, mu, sd = actor.sample(
                            x, p.q_scale[None, :, None], rng
                        )
                    else:
                        z, mu, sd = actor(x)
                        if gate_actor is not None:
                            z = gate_actor(x)[0]
                        q = torch.where(
                            z >= 0, p.q_scale[None, :, None] * mu.exp(), 0.0
                        )
                        gate = z >= 0
                    reward = col.advance(p.compose(req, q))
                    successor = critic(
                        p.features(p.dynamic(col.state, p.rule(col.state)))
                    )
                    rewards.append(reward.cpu())
                    values.append(value.cpu())
                    successors.append(successor.cpu())
                    if capture:
                        rows.append(
                            {
                                k: v.cpu().clone()
                                for k, v in {
                                    "dynamic": dynamic,
                                    "value": value,
                                    "successor": successor,
                                    "reward": reward,
                                    "terminal": torch.full_like(
                                        value, day == 424, dtype=torch.bool
                                    ),
                                    "gate": gate,
                                    "u": u,
                                    "logp": lp,
                                    "z": z,
                                    "mu": mu,
                                    "sd": sd,
                                }.items()
                            }
                        )
                    behavior.append(
                        torch.stack(
                            [
                                z.sigmoid().mean((0, 1)),
                                gate.float().mean((0, 1)),
                                q.mean((0, 1)),
                                q.square().mean((0, 1)),
                                (z.abs() < 0.2).float().mean((0, 1)),
                                sd.expand_as(mu).mean((0, 1)),
                                (p.q_scale[None, :, None] * mu.exp()).mean((0, 1)),
                            ]
                        ).cpu()
                    )
                reward = torch.stack(rewards)
                value = torch.stack(values)
                successor = torch.stack(successors)
                terminal = torch.zeros_like(value, dtype=torch.bool)
                terminal[-1] = True
                advantage, target = gae(reward, value, successor, terminal)
                mc = reward.double().flip(0).cumsum(0).flip(0)
                kpis = compute_episode_kpis(col.state, c.graph)
                # This reconciles independent full-return accumulation to native counters.
                torch.testing.assert_close(
                    -100 * reward.double().sum((0, 2)),
                    kpis["total_cost"].double(),
                    rtol=2e-6,
                    atol=0.1,
                )
                phases = {}
                for lo, hi in [(0, 60), (60, 128), (128, 256), (256, 384), (384, 425)]:
                    sl = slice(lo, hi)
                    error = value[sl] - mc[sl]
                    phases[f"{lo}:{hi}"] = {
                        "value": describe(value[sl]),
                        "mc_return": describe(mc[sl]),
                        "value_minus_mc": describe(error),
                        "gae": describe(advantage[sl]),
                        "gae_target_minus_mc": describe(target[sl] - mc[sl]),
                    }
                result = {
                    "policy": result_label,
                    "mode": mode,
                    "action_seed": seed,
                    "labels": col.labels,
                    "hashes": col.hashes(),
                    "horizon": 425,
                    "warmup": 60,
                    "measurement": 365,
                    "seconds": time.monotonic() - start,
                    "cost": kpis["total_cost"].tolist(),
                    "components": kpis["cost_by_component"].tolist(),
                    "phases": phases,
                    "behavior_columns": [
                        "probability",
                        "active_fraction",
                        "request_mean",
                        "request_square_mean",
                        "near_gate_boundary",
                        "sigma",
                        "median",
                    ],
                    "behavior": torch.stack(behavior)[60:].mean(0).tolist(),
                    "daily_mean_reward": reward.mean((1, 2)).tolist(),
                    "daily_mean_value": value.mean((1, 2)).tolist(),
                }
                write_json(output / f"{key}.json", result)
                if capture:
                    batch = {k: torch.stack([row[k] for row in rows]) for k in rows[0]}
                    batch["mc"] = mc.float()
                    torch.save(batch, output / "source-full-trajectory.pt")
                print(
                    json.dumps(
                        {
                            "completed": key,
                            "cost": result["cost"],
                            "seconds": result["seconds"],
                        }
                    ),
                    flush=True,
                )


def main() -> None:
    """Parse portable paths and bounded evaluation sizes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--policies", nargs="+", default=["source", "early", "low_late", "high_late"]
    )
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--sampled-only", action="store_true")
    parser.add_argument("--deterministic-only", action="store_true")
    parser.add_argument("--gate-policy")
    parser.add_argument("--bundle-root", type=Path)
    parser.add_argument("--action-seed-start", type=int)
    parser.add_argument("--label-start", type=int)
    args = parser.parse_args()
    if not 1 <= args.groups <= 4 or not 0 <= args.repeats <= 4:
        parser.error("Require 1–4 exogenous groups and 0–4 action repeats")
    if args.gate_policy and not args.deterministic_only:
        parser.error("Gate ablations require --deterministic-only")
    if args.sampled_only and args.deterministic_only:
        parser.error("Evaluation mode flags are mutually exclusive")
    run(args)


if __name__ == "__main__":
    main()
