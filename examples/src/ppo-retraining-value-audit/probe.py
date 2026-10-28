# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Matched native replay retaining aggregate evidence instead of details tensors."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch
from audit_io import _module, load_policy, modules, sha256, write_json
from inventory_lab.config import load_scenario_components
from inventory_lab.sim.kpi import compute_episode_kpis
from inventory_lab.sim.randomness import RANDOMNESS_CONTRACT_VERSION


def _parameters(distribution: Any, features: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Chunk independent SKU inference only; preserve full native RNG/group calls."""
    if features.device.type == "cuda":
        return distribution.parameters_at(features)
    flat = features.flatten(0, 1)
    parts = []
    for begin in range(0, len(flat), 2048):
        sku = (
            torch.arange(begin, min(begin + 2048, len(flat)), device=flat.device) % 2000
        )
        parts.append(distribution.parameters_at(flat[begin : begin + 2048], sku))
    return (
        *[
            torch.cat([part[index] for part in parts]).reshape(*features.shape[:-1], 12)
            for index in range(3)
        ],
        parts[0][3],
    )


def _critic_subset(
    critic: Any, projection: Any, dynamic: torch.Tensor, subset: torch.Tensor
) -> torch.Tensor:
    """Evaluate only predeclared diagnostic SKUs; never participate in actions."""
    selected = dynamic[:, subset]
    sku = subset.repeat(len(dynamic))
    features = projection.features(selected.reshape(-1, 12), sku)
    return critic(features).reshape(len(dynamic), len(subset))


def _moments(value: torch.Tensor) -> dict[str, float]:
    """Summarize correlated values descriptively, without pretending they are trials."""
    x = value.double().flatten()
    return {
        "mean": float(x.mean()),
        "rms": float(x.square().mean().sqrt()),
        "p01": float(torch.quantile(x, 0.01)),
        "p99": float(torch.quantile(x, 0.99)),
        "negative_fraction": float((x < 0).double().mean()),
    }


def _value_diagnostics(
    rewards: torch.Tensor, values: torch.Tensor, successor: torch.Tensor, long: bool
) -> dict[str, object]:
    """Independent Bellman/GAE and explicit approximate continuing return checks.

    Inputs contain a fixed 128-SKU evenly spaced subset from every environment.
    Critic never sees phase. The long tail is a sensitivity assumption, not an
    observed infinite return or a rigorous bound for unbounded demand.
    """
    gamma, lam = 0.999, 0.95
    delta = rewards + gamma * successor - values
    advantage = torch.empty_like(delta)
    # Match fresh 128-day rollout boundaries and administrative reset masks.
    for start in range(0, len(delta), 128):
        tail = torch.zeros_like(delta[0])
        for day in range(min(start + 128, len(delta)) - 1, start - 1, -1):
            recurse = long or (day + 1) % 545 != 0
            tail = delta[day] + gamma * lam * recurse * tail
            advantage[day] = tail
    result: dict[str, object] = {
        "units": "negative native SKU cost / 100",
        "gamma": gamma,
        "lambda": lam,
        "sku_indices": torch.linspace(0, 1999, 128).long().tolist(),
        "all": {"bellman": _moments(delta), "advantage": _moments(advantage)},
        "phases": {},
    }
    windows = [(0, 60), (60, 180), (180, 420), (420, 512), (512, 545)]
    if long:
        windows += [(545, 1024), (1024, 1536), (1536, 2048)]
    target = None
    sensitivity = None
    if long:
        tail_mean = rewards[-512:].mean(0) / (1 - gamma)
        target = torch.empty_like(rewards)
        running = tail_mean
        sensitivity = torch.empty_like(rewards)
        for day in range(len(rewards) - 1, -1, -1):
            running = rewards[day] + gamma * running
            target[day] = running
            sensitivity[day] = gamma ** (len(rewards) - day) * tail_mean.abs() * 0.1
        result["tail"] = {
            "method": "last-512-day mean per environment/SKU divided by 1-gamma",
            "terminal_value_mean": float(tail_mean.mean()),
            "day0_discount": gamma ** len(rewards),
            "sensitivity": "plus/minus 10% stationary tail value, not a confidence interval or a rigorous bound",
            "day0_mean_absolute_sensitivity": float(sensitivity[0].mean()),
        }
    for begin, end in windows:
        end = min(end, len(values))
        if begin >= end:
            continue
        row = {
            "bellman": _moments(delta[begin:end]),
            "advantage": _moments(advantage[begin:end]),
            "value_mean": float(values[begin:end].mean()),
            "reward_mean": float(rewards[begin:end].mean()),
        }
        if target is not None:
            error = target[begin:end] - values[begin:end]
            row["approximate_return_error"] = _moments(error)
            row["approximate_return_mean"] = float(target[begin:end].mean())
            row["tail_10pct_mean_sensitivity"] = float(sensitivity[begin:end].mean())
        result["phases"][f"{begin}:{end}"] = row
    return result


@torch.no_grad()
def _run(args: argparse.Namespace) -> None:
    """Execute one preregistered complete native group with independent action RNG."""
    started, cpu_started = time.perf_counter(), time.process_time()
    implementation_sha256 = sha256(Path(__file__))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = args.root
    registration = json.loads((root / "registration.json").read_text())
    groups = registration["partitions"][args.partition][args.subject]
    if not 0 <= args.group < len(groups):
        raise ValueError("Group is not registered")
    if args.mode == "sampled" and args.repeat not in (0, 1, 2):
        raise ValueError("Sampled repeat must be registered 0, 1, or 2")
    if (
        args.days != 545
        and args.partition != "smoke"
        and not (args.partition == "value" and args.days == 2048)
    ):
        raise ValueError("Unregistered simulation horizon")
    group = groups[args.group]
    seed = group["action_seeds"][args.repeat] if args.mode == "sampled" else 0
    tag = f"{args.subject}-{args.policy}-gates-{args.gates or args.policy}-{args.mode}-r{args.repeat}-g{args.group}"
    output = root / args.partition / (tag + ".json")
    if output.exists():
        raise FileExistsError(output)
    loaded = modules(args.subject, root / "frozen" / args.subject / "source")
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device=args.device
    )
    p, d, critic = load_policy(args.subject, root, args.policy, components, loaded)
    d.requires_grad_(False)
    critic.requires_grad_(False)
    _, reload_d, reload_critic = load_policy(
        args.subject, root, args.policy, components, loaded
    )
    for left, right in ((d, reload_d), (critic, reload_critic)):
        for name, tensor in left.state_dict().items():
            if not torch.equal(tensor, right.state_dict()[name]):
                raise ValueError(f"Reload tensor mismatch: {name}")
    del reload_d, reload_critic
    gate_d = None
    if args.gates:
        _, gate_d, _ = load_policy(args.subject, root, args.gates, components, loaded)
        for name in ("q_scale", "prior", "alternate"):
            torch.testing.assert_close(
                getattr(d, name), getattr(gate_d, name), rtol=0, atol=0
            )
        for name, tensor in d.reference.state_dict().items():
            torch.testing.assert_close(
                tensor, gate_d.reference.state_dict()[name], rtol=0, atol=0
            )
    # GNN reference collector differs solely by an explicit administrative horizon.
    # Its native step remains authoritative for the longer no-reset diagnostic.
    collector_type = loaded["collector"].NativeCollector
    if args.days > 545:
        if args.subject == "mlp":
            reference_root = root / "frozen/gnn/source/reference"
            _module("audit_reference", reference_root / "__init__.py")
            extended = _module(
                "audit_reference.collector", reference_root / "collector.py"
            )
            collector_type = extended.NativeCollector
        col = collector_type(components, p, group["labels"], horizon=args.days)
    else:
        col = collector_type(components, p, group["labels"])
    rng = torch.Generator(device=args.device).manual_seed(seed)
    streams = {name: hashlib.sha256() for name in ("demand", "lead_time")}
    subset = torch.linspace(0, 1999, 128, device=args.device).long()
    values, successors, rewards = [], [], []
    daily = []
    state_sample = []
    routes = torch.zeros(12, 5, dtype=torch.float64, device=args.device)
    thresholds = torch.zeros(12, 3, dtype=torch.float64, device=args.device)
    costs = torch.zeros(5, dtype=torch.float64, device=args.device)
    route_cost = torch.zeros(12, 3, dtype=torch.float64, device=args.device)
    # Descriptive route attribution uses the simulator's resolved cost tensors;
    # summed attribution is checked against native component counters below.
    g = components.graph
    native_cost = components.cost_module.actual_parameters
    fixed = p.canonical(native_cost.fixed_order[g.action_edge][None])[0]
    variable = p.canonical(
        native_cost.variable_order[g.action_edge, g.action_sku][None]
    )[0]
    shipping = p.canonical(native_cost.shipping[g.action_edge, g.action_sku][None])[0]
    stock = torch.zeros(2, dtype=torch.float64, device=args.device)
    measured_days = 0
    warmup = 180 if args.partition != "smoke" else min(2, args.days - 1)
    v = None
    simulation_started = time.perf_counter()
    for day in range(args.days):
        if day == warmup:
            before = [
                getattr(col.state, name).clone()
                for name in ("inventory", "pipeline", "time_step")
            ]
            col.state.reset_metrics()
            for name, value in zip(("inventory", "pipeline", "time_step"), before):
                torch.testing.assert_close(
                    getattr(col.state, name), value, rtol=0, atol=0
                )
        x = p(col.state)
        if v is None:
            v = (
                _critic_subset(critic, p, p.dynamic(col.state), subset)
                if args.diagnostic_sku_only
                else critic(x)
            )
        if (
            args.partition == "screen"
            and args.policy == "early"
            and args.mode == "deterministic"
            and args.gates is None
            and day % 32 == 0
        ):
            state_sample.append(p.dynamic(col.state)[:2, subset].cpu())
        pars = _parameters(d, x)
        lp, lq, mu, sd = pars
        if gate_d is not None:
            gate_lp, gate_lq, _, _ = _parameters(gate_d, x)
        else:
            gate_lp, gate_lq = lp, lq
        if args.mode == "sampled":
            gates = torch.rand(lp.shape, device=x.device, generator=rng) < gate_lp.exp()
            u = mu + sd * torch.randn(mu.shape, device=x.device, generator=rng)
        else:
            gates = gate_lp >= gate_lq
            u = mu
        q = torch.where(gates, d.q_scale[None, :, None] * u.exp(), 0.0)
        if day == 0:
            for left, right in zip(pars, d.parameters_at(x)):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
            if args.gates is None or args.gates == args.policy:
                expected_rng = torch.Generator(device=args.device).manual_seed(seed)
                expected = (
                    d.sample(x, expected_rng)[0]
                    if args.mode == "sampled"
                    else d.decode(x)
                )
                torch.testing.assert_close(q, expected, rtol=0, atol=0)
            # A self-substitution is algebraically and numerically the original.
            self_mix = torch.where(lp >= lq, d.q_scale[None, :, None] * mu.exp(), 0.0)
            torch.testing.assert_close(self_mix, d.decode(x), rtol=0, atol=0)
        request = p.native(q)
        if not torch.isfinite(request).all() or (request < 0).any():
            raise ValueError("Invalid request")
        reward, detail, successor, _ = col.advance(request, stream=streams)
        next_v = (
            _critic_subset(critic, p, successor, subset)
            if args.diagnostic_sku_only
            else critic(p.features(successor))
        )
        values.append((v if args.diagnostic_sku_only else v[:, subset]).cpu())
        successors.append(
            (next_v if args.diagnostic_sku_only else next_v[:, subset]).cpu()
        )
        rewards.append(reward[:, subset].cpu())
        value_reward = reward[:, subset] if args.diagnostic_sku_only else reward
        daily.append(
            [
                float(reward.mean()),
                float(v.mean()),
                float((value_reward + 0.999 * next_v - v).mean()),
            ]
        )
        if day >= warmup:
            measured_days += 1
            realized = p.canonical(
                col.state.realized_shipments[
                    :, components.graph.action_edge, components.graph.action_sku
                ]
            )
            routes += torch.stack(
                (
                    q.double().sum((0, 1)),
                    realized.double().sum((0, 1)),
                    (q > 0).double().sum((0, 1)),
                    (q - realized > 1e-6).double().sum((0, 1)),
                    gate_lp.exp().double().sum((0, 1)),
                ),
                -1,
            )
            thresholds += torch.stack(
                (
                    (lp >= lq).double().sum((0, 1)),
                    ((lp < lq) & (gate_lp >= gate_lq)).double().sum((0, 1)),
                    ((lp >= lq) & (gate_lp < gate_lq)).double().sum((0, 1)),
                ),
                -1,
            )
            costs += detail.double().sum((0, 1, 2))
            route_cost += torch.stack(
                (
                    ((realized > 0) * fixed).double().sum((0, 1)),
                    (realized * variable).double().sum((0, 1)),
                    (realized * shipping).double().sum((0, 1)),
                ),
                -1,
            )
            stock[0] += (
                col.state.inventory[:, ~components.graph.supplier_mask].double().sum()
            )
            stock[1] += col.state.pipeline.double().sum()
        v = next_v
        if (day + 1) % 128 == 0:
            print(
                f"{tag}: {day + 1}/{args.days} days, {time.perf_counter() - started:.1f}s",
                flush=True,
            )
    audit = col.audit()
    audit["native_cumulative_vs_float64_sum_max"] = None
    kpis = compute_episode_kpis(col.state, components.graph)
    torch.testing.assert_close(
        costs / len(group["labels"]),
        kpis["cost_by_component"].double().mean(0),
        rtol=2e-6,
        atol=0.001,
    )
    if not (kpis["measured_step_count"] == measured_days).all():
        raise ValueError("Incomplete native measured days")
    torch.testing.assert_close(route_cost.sum(0), costs[2:], rtol=2e-6, atol=0.001)
    episode_rows = [
        {
            key: float(value[index])
            for key, value in kpis.items()
            if value.ndim == 1 and len(value) == len(group["labels"])
        }
        for index in range(len(group["labels"]))
    ]
    total = kpis["total_cost"].double()
    value_result = _value_diagnostics(
        torch.stack(rewards),
        torch.stack(values),
        torch.stack(successors),
        args.days > 545,
    )
    if state_sample:
        sample_path = root / "screen" / f"{args.subject}-fixed-states.pt"
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "dynamic": torch.stack(state_sample),
                "sku": subset.cpu(),
                "days": list(range(0, args.days, 32)),
                "labels": group["labels"][:2],
            },
            sample_path,
        )
    write_json(
        output,
        {
            "subject": args.subject,
            "policy": args.policy,
            "gate_policy": args.gates or args.policy,
            "mode": args.mode,
            "action_seed": seed,
            "repeat": args.repeat,
            "group": args.group,
            "labels": group["labels"],
            "group_seed": col.group_seed,
            "streams": {key: value.hexdigest() for key, value in streams.items()},
            "randomness_contract_version": RANDOMNESS_CONTRACT_VERSION,
            "warmup": warmup,
            "measurement": measured_days,
            "days": args.days,
            "episodes": episode_rows,
            "cost_mean": float(total.mean()),
            "cost_std": float(total.std()),
            "cvar95": float(total.topk(math.ceil(0.05 * len(total))).values.mean()),
            "fill_percent": float(kpis["fill_rate"].double().mean() * 100),
            "service_percent": float(kpis["service_level"].double().mean() * 100),
            "component_costs": kpis["cost_by_component"].double().mean(0).tolist(),
            "route_columns": [
                "requested",
                "realized",
                "active_sku_days",
                "constrained_sku_days",
                "sum_gate_probability",
            ],
            "routes_per_episode": (routes / len(total)).tolist(),
            "route_cost_columns": ["fixed", "variable", "shipping"],
            "route_costs_per_episode": (route_cost / len(total)).tolist(),
            "threshold_columns": [
                "quantity_policy_on",
                "off_to_on_with_gate_policy",
                "on_to_off_with_gate_policy",
            ],
            "threshold_fractions": (
                thresholds / (len(total) * 2000 * measured_days)
            ).tolist(),
            "mean_onhand_pipeline": (stock / (len(total) * measured_days)).tolist(),
            "sigma": d.sigma().tolist(),
            "value": value_result,
            "daily_reward_value_bellman_means": daily,
            "daily_reward_scope": "all 2000 SKUs",
            "daily_value_and_bellman_scope": "fixed 128 diagnostic SKUs"
            if args.diagnostic_sku_only
            else "all 2000 SKUs",
            "probe_source_sha256_at_start": implementation_sha256,
            "diagnostic_sku_only": args.diagnostic_sku_only,
            "reload": {
                "tensor_exact": True,
                "original_decoder_or_sampler_exact_day0": args.gates
                in (None, args.policy),
                "self_swap_exact_day0": True,
            },
            "accounting": audit,
            "registration_sha256": sha256(root / "registration.json"),
            "elapsed_seconds": time.perf_counter() - started,
            "simulation_seconds": time.perf_counter() - simulation_started,
            "cpu_seconds": time.process_time() - cpu_started,
            "command": sys.argv,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "inventory_lab": importlib.metadata.version("inventory-lab"),
            "device": args.device,
        },
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "cost": float(total.mean()),
                "elapsed": time.perf_counter() - started,
            }
        ),
        flush=True,
    )


def main() -> None:
    """Validate a frozen, registered replay request before running."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("runs/ppo-retraining-value-audit")
    )
    parser.add_argument("--subject", choices=("mlp", "gnn"), required=True)
    parser.add_argument(
        "--policy", choices=("initial", "early", "selected", "late"), required=True
    )
    parser.add_argument("--gates", choices=("initial", "early", "selected", "late"))
    parser.add_argument(
        "--partition", choices=("smoke", "screen", "confirm", "value"), required=True
    )
    parser.add_argument("--mode", choices=("deterministic", "sampled"), required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--group", type=int, default=0)
    parser.add_argument("--days", type=int, default=545)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--diagnostic-sku-only", action="store_true")
    _run(parser.parse_args())


if __name__ == "__main__":
    main()
