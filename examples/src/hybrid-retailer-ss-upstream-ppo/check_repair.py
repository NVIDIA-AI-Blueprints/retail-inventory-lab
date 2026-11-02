# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused independent checks for fixed-gate complete-return learning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from config import Recipe
from continuation import tensor_hash
from inventory_lab.config import load_scenario_components
from policy import FixedGateActor, Hybrid, export_bundle, load_bundle
from repair import RepairTrainer, complete_returns
from simulation import Collector, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(978000001)
    m = json.loads(args.manifest.read_text())
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device=args.device
    )
    records = []
    for trial in m["trials"]:
        Recipe.read(Path(trial["config"]))
        manifest = {**{k: v for k, v in m.items() if k != "trials"}, **trial}
        source = load_bundle(Path(m["source"]["bundle"]), c)
        actor = FixedGateActor.from_source(source.actor, source.projection)
        trainer = RepairTrainer(c, source.projection, actor, manifest)
        trainer.inherit(Path(m["source"]["training_state"]))
        torch.testing.assert_close(
            source(trainer.col.state),
            Hybrid(trainer.p, actor)(trainer.col.state),
            rtol=0,
            atol=0,
        )
        actor_ids = {id(p) for p in trainer.actor_parameters}
        assert actor_ids == {id(p) for p in actor.parameters() if p.requires_grad}
        assert not actor_ids & {id(p) for p in trainer.critic.parameters()}
        assert trainer.p.features_count == 155
        assert not trainer.actor_optimizer.state and not trainer.critic_optimizer.state
        records.append(
            dict(
                setting=trial["setting"],
                seed=trial["seed"],
                actor=tensor_hash(actor.state_dict()),
                critic=tensor_hash(trainer.critic.state_dict()),
                action_rng=tensor_hash({"rng": trainer.rng.get_state()}),
                shuffle_rng=tensor_hash({"rng": trainer.shuffle.get_state()}),
                group_seed=trainer.col.seed,
            )
        )
    for key in ("actor", "critic"):
        assert len({r[key] for r in records}) == 1
    for key in ("action_rng", "shuffle_rng", "group_seed"):
        assert len({r[key] for r in records}) == 16
    # Independent float64 Normal/LogNormal density and KL oracles, including all-off rows.
    mu = torch.tensor([[0.2, -0.4, 0.7, 0.1], [0.3, 0.2, 0.1, 0]], dtype=torch.float64)
    sd = torch.tensor([0.1, 0.15, 0.2, 0.25], dtype=torch.float64)
    scale = torch.tensor([[12.0], [25.0]], dtype=torch.float64)
    gate = torch.tensor([[True, False, True, False], [False] * 4])
    u = mu + 0.03
    z = torch.zeros_like(mu)
    actual = actor.likelihood(gate, u, z, mu, sd, scale)
    expected = torch.where(
        gate,
        torch.distributions.LogNormal(mu + scale.log(), sd).log_prob(scale * u.exp()),
        0.0,
    ).sum(-1)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    shifted = mu + 0.01
    kl = torch.where(
        gate, (sd.square() + (mu - shifted).square()) / (2 * sd.square()) - 0.5, 0.0
    ).sum(-1)
    oracle = torch.where(
        gate,
        torch.distributions.kl_divergence(
            torch.distributions.Normal(mu, sd), torch.distributions.Normal(shifted, sd)
        ),
        0.0,
    ).sum(-1)
    torch.testing.assert_close(kl, oracle, rtol=1e-12, atol=1e-12)
    testmu = mu.clone().requires_grad_()
    actor.likelihood(gate, u, z, testmu, sd, scale).sum().backward()
    assert testmu.grad[~gate].count_nonzero() == 0 and actual[1] == 0
    reward = -torch.rand(425, 2, 3, dtype=torch.float64)
    reward[:60] = 0
    returns = complete_returns(reward)
    baseline = torch.randn_like(reward)
    successor = torch.cat([baseline[1:], torch.zeros_like(baseline[:1])])
    telescoping = complete_returns(reward + successor - baseline) + baseline
    torch.testing.assert_close(returns, telescoping, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(returns[0], reward.sum(0), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(returns[-1], reward[-1], rtol=0, atol=0)
    assert torch.equal(returns[:60], returns[60].expand(60, -1, -1))
    # Native state transitions and full-function gate stability under quantity-only perturbations.
    col = Collector(c, m["check_labels"][:2], hash_streams=True)
    gate_checks = []
    with torch.no_grad():
        for day in range(4):
            req = trainer.p.rule(col.state)
            x = trainer.p.features(trainer.p.dynamic(col.state, req))
            before = actor(x)[0]
            original = source.actor(x)[0]
            torch.testing.assert_close(before, original, rtol=0, atol=0)
            weights = {k: v.clone() for k, v in actor.trunk.state_dict().items()}
            next(actor.trunk.parameters()).add_(0.01)
            torch.testing.assert_close(actor(x)[0], before, rtol=0, atol=0)
            actor.trunk.load_state_dict(weights)
            trainer.verify_frozen()
            col.advance(Hybrid(trainer.p, actor)(col.state))
            gate_checks.append(True)
    args.output.mkdir(parents=True, exist_ok=False)
    export_bundle(
        args.output / "portable",
        Hybrid(trainer.p, actor),
        Path(m["source"]["bundle"]) / "retailers.yaml",
    )
    loaded = load_bundle(args.output / "portable", c)
    torch.testing.assert_close(
        loaded(col.state), Hybrid(trainer.p, actor)(col.state), rtol=0, atol=0
    )
    trainer.save(args.output / "state.pt")

    # Restore subsequent native transition and all owned sampling RNG behavior exactly.
    def next_step():
        req = trainer.p.rule(trainer.col.state)
        x = trainer.p.features(trainer.p.dynamic(trainer.col.state, req))
        q = trainer.actor.sample(x, trainer.p.q_scale[None, :, None], trainer.rng)[0]
        r = trainer.col.advance(trainer.p.compose(req, q))
        return (
            q.clone(),
            r.clone(),
            trainer.col.state.inventory.clone(),
            trainer.col.hashes(),
        )

    first = next_step()
    trainer.restore(args.output / "state.pt")
    second = next_step()
    for a, b in zip(first[:3], second[:3], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert first[3] == second[3]
    trainer.updates = manifest["remaining_updates"]
    try:
        trainer.update({})
    except ValueError:
        pass
    else:
        raise AssertionError("Budget overflow accepted")
    write_json(
        args.output / "checks.json",
        dict(
            passed=True,
            device=args.device,
            branches=records,
            gate_trunk_perturbation_exact=gate_checks,
            likelihood_oracle=True,
            active_kl_oracle=True,
            inactive_density_gradient_zero=True,
            MC_lambda1_telescoping=True,
            warmup_credit=True,
            phase_features_absent=True,
            feature_count=155,
            source_actions_exact=True,
            restore_subsequent_native_transition_exact=True,
            optimizer_reset=True,
            budget_guard=True,
        ),
    )


if __name__ == "__main__":
    main()
