# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused ownership, likelihood, native factorization, replay and bundle checks."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
import yaml
from inventory_lab.config import load_scenario_components
from inventory_lab.policies import BaselineSSPolicy
from inventory_lab.sim.costs import CostModule
from policy import (
    Actor,
    FrozenSS,
    Hybrid,
    Projection,
    Thresholds,
    export_bundle,
    load_bundle,
)
from simulation import Collector, write_json


def main() -> None:
    """Fail closed on ownership, replay, SKU coupling or serialization disagreement."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--days", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device=args.device
    )
    config = Thresholds(retailer_a=[1.0] * 4, retailer_b=[1.0] * 4)
    rule = FrozenSS(c.graph, config)
    native = BaselineSSPolicy(c.graph)
    p = Projection(c, rule)
    a = Actor(p.features_count).to(args.device)
    a.bind_reference(p)
    hybrid = Hybrid(p, a)
    config_path = args.output / "retailers.yaml"
    config_path.write_text(yaml.safe_dump(config.model_dump()))
    col = Collector(c, [925000000, 925000001], hash_streams=True)
    other = Collector(c, [925000000, 925000001], hash_streams=True)
    for _ in range(args.days):
        request = rule(col.state)
        torch.testing.assert_close(request, native(other.state), rtol=0, atol=0)
        col.advance(request)
        other.advance(native(other.state))
        torch.testing.assert_close(
            col.state.inventory, other.state.inventory, rtol=0, atol=0
        )
        torch.testing.assert_close(col.state.costs, other.state.costs, rtol=0, atol=0)
    if col.hashes() != other.hashes():
        raise ValueError("Native replay streams differ")
    # Challenge coupling with one-SKU inventory, pipeline and request changes.
    if c.graph.has_finite_supplier_cap or c.graph.capacity_pools.pool_daily_cap.numel():
        raise ValueError("Shared capacities invalidate per-SKU formulation")
    col = Collector(c, [925000000, 925000001])
    other = Collector(c, [925000000, 925000001])
    other.state.inventory[:, :, 0] *= 3
    for _ in range(8):
        req1 = rule(col.state)
        req2 = rule(other.state)
        req2[:, c.graph.action_sku == 0] += 10000
        col.advance(req1)
        other.advance(req2)
        for key in ("inventory", "pipeline", "lost_sales", "realized_shipments"):
            torch.testing.assert_close(
                getattr(col.state, key)[:, :, 1:],
                getattr(other.state, key)[:, :, 1:],
                rtol=0,
                atol=0,
            )
        details = [
            CostModule.compute_detailed(
                x.state.inventory,
                x.state.lost_sales,
                x.state.realized_shipments,
                c.graph,
                c.cost_module.actual_parameters,
            )
            for x in (col, other)
        ]
        torch.testing.assert_close(
            details[0][:, :, 1:], details[1][:, :, 1:], rtol=0, atol=0
        )
    req = rule(col.state)
    x = p.features(p.dynamic(col.state, req))
    _, initial_mu, _ = a(x)
    torch.testing.assert_close(
        (p.q_scale[None, :, None] * initial_mu.exp())[..., [1, 3]],
        a.prior[None, :, [1, 3]].expand(x.shape[0], -1, -1),
    )
    stress = x.clone()
    stress[..., :24] = 100
    _, stress_mu, _ = a(stress)
    medians = p.q_scale[None, :, None] * stress_mu.exp()
    if not torch.isfinite(a.decode(stress, p.q_scale[None, :, None])).all():
        raise ValueError(
            "Finite stress observation produced invalid deterministic actions"
        )
    if not (
        (medians[..., [1, 3]] >= a.prior[None, :, [1, 3]] / 4)
        & (medians[..., [1, 3]] <= 4 * a.prior[None, :, [1, 3]])
    ).all():
        raise ValueError("Alternative median bounds violated")
    rng = torch.Generator(device=args.device).manual_seed(42)
    quantity, gate, u, lp, z, mu, sd = a.sample(x, p.q_scale[None, :, None], rng)
    expected = (
        torch.distributions.Bernoulli(logits=z).log_prob(gate.float())
        + torch.where(
            gate,
            torch.distributions.LogNormal(
                mu + p.q_scale[None, :, None].log(), sd
            ).log_prob(p.q_scale[None, :, None] * u.exp()),
            0.0,
        )
    ).sum(-1)
    torch.testing.assert_close(lp, expected, rtol=1e-4, atol=1e-4)
    action = p.compose(req, quantity)
    torch.testing.assert_close(
        action[:, p.retailer_mask], req[:, p.retailer_mask], rtol=0, atol=0
    )
    before_a, before_b = rule.a.clone(), rule.b.clone()
    opt = torch.optim.Adam(a.parameters(), lr=0.0001)
    loss = -lp.mean()
    opt.zero_grad()
    loss.backward()
    if not (a.quantities.weight.grad.abs().sum(1) > 0).all():
        raise ValueError("No gradients for an upstream route")
    opt.step()
    torch.testing.assert_close(
        rule(col.state)[:, p.retailer_mask], req[:, p.retailer_mask], rtol=0, atol=0
    )
    torch.testing.assert_close(rule.a, before_a, rtol=0, atol=0)
    torch.testing.assert_close(rule.b, before_b, rtol=0, atol=0)
    # Neither raw terminal/time flags nor sampled demand/loss may affect projection.
    before = p.dynamic(col.state, rule(col.state))
    col.state.time_step += 100
    col.state.done.logical_not_()
    col.state.demand += 123
    col.state.lost_sales += 123
    torch.testing.assert_close(
        before, p.dynamic(col.state, rule(col.state)), rtol=0, atol=0
    )
    bundle = args.output / "bundle"
    export_bundle(bundle, hybrid, config_path)
    loaded = load_bundle(bundle, c)
    torch.testing.assert_close(hybrid(col.state), loaded(col.state), rtol=0, atol=0)
    corrupt = args.output / "corrupt"
    shutil.copytree(bundle, corrupt)
    (corrupt / "retailers.yaml").write_text("invalid: true\n")
    try:
        load_bundle(corrupt, c)
    except ValueError:
        pass
    else:
        raise RuntimeError("Corrupt retailer evidence accepted")
    write_json(
        args.output / "checks.json",
        {
            "passed": True,
            "device": args.device,
            "native_parity_days": args.days,
            "factorization_perturbation_days": 8,
            "upstream_actions": int(p.upstream_mask.sum()),
            "retailer_actions": int(p.retailer_mask.sum()),
            "features": p.features_count,
            "likelihood": True,
            "gradients_all_routes": True,
            "retailer_immutability": True,
            "hidden_state_exclusion": True,
            "reload": True,
            "corruption_rejected": True,
        },
    )


if __name__ == "__main__":
    main()
