# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete-return PPO with an immutable source gate and fixed quantity spread."""

from __future__ import annotations

from pathlib import Path

import torch
from continuation import ContinuationTrainer, file_hash, tensor_hash
from inventory_lab.sim.kpi import compute_episode_kpis
from simulation import Collector


def complete_returns(reward: torch.Tensor) -> torch.Tensor:
    """Undiscounted realized reward-to-go, with zero terminal salvage/bootstrap."""
    return reward.flip(0).cumsum(0).flip(0)


class RepairTrainer(ContinuationTrainer):
    """Fit only quantity locations against full finite native cost trajectories."""

    def __init__(self, c, p, actor, manifest):
        super().__init__(c, p, actor, manifest)
        self.rollout = 425
        self.actor_parameters = list(actor.trunk.parameters()) + list(
            actor.quantities.parameters()
        )
        self.actor_optimizer = torch.optim.Adam(
            self.actor_parameters, lr=manifest["actor_lr"], eps=1e-8
        )
        self.frozen = {
            k: v.detach().clone()
            for k, v in actor.state_dict().items()
            if not k.startswith(("trunk.", "quantities."))
        }
        self.frozen_projection = {
            k: v.detach().clone() for k, v in p.state_dict().items()
        }
        self.verify_frozen()

    def inherit(self, path: Path):
        """Use only exactly matching critic weights; reset all optimizer moments."""
        if file_hash(path) != self.manifest["source"]["training_state_sha256"]:
            raise ValueError("Source state hash changed")
        saved = torch.load(path, map_location=self.c.graph.device, weights_only=False)
        if saved["updates"] != self.manifest["source"]["update"]:
            raise ValueError("Source actor/critic checkpoint mismatch")
        for key, value in saved["actor"].items():
            torch.testing.assert_close(
                value, self.actor.state_dict()[key], rtol=0, atol=0
            )
        self.critic.load_state_dict(saved["critic"])
        if self.actor_optimizer.state or self.critic_optimizer.state:
            raise ValueError("Repair optimizer moments must start empty")

    def verify_frozen(self):
        super().verify_frozen()
        if hasattr(self, "frozen_projection"):
            for k, v in self.frozen_projection.items():
                torch.testing.assert_close(self.p.state_dict()[k], v, rtol=0, atol=0)
            torch.testing.assert_close(
                self.actor.gate_static, self.p.static, rtol=0, atol=0
            )
            torch.testing.assert_close(
                self.actor.gate_q_scale, self.p.q_scale, rtol=0, atol=0
            )

    @torch.no_grad()
    def collect(self):
        """Collect complete episodes under one unchanged policy and baseline."""
        if self.col.day == 425:
            self.stream_evidence.append(
                {"labels": self.col.labels, "hashes": self.col.hashes()}
            )
            group = self.labels[self.next_group : self.next_group + self.num_envs]
            if len(group) != self.num_envs:
                raise ValueError("Training stream reservation exhausted")
            self.next_group += self.num_envs
            self.col = Collector(self.c, group, hash_streams=True)
        if self.col.day != 0:
            raise ValueError("Complete-return update must start at episode boundary")
        rows = []
        warmup_native_cost = None
        for _ in range(425):
            if self.col.day == 60:
                warmup_native_cost = compute_episode_kpis(self.col.state, self.c.graph)[
                    "total_cost"
                ].clone()
            req = self.p.rule(self.col.state)
            dynamic = self.p.dynamic(self.col.state, req)
            x = self.p.features(dynamic)
            self.last_observation = x
            self.pre_action_rng = self.rng.get_state()
            value = self.critic(x)
            q, gate, u, lp, z, mu, sd = self.actor.sample(
                x, self.p.q_scale[None, :, None], self.rng
            )
            self.last_sample = (q, gate, u, z, mu, sd)
            reward = self.col.advance(self.p.compose(req, q))
            rows.append(
                dict(
                    dynamic=dynamic,
                    value=value,
                    reward=reward,
                    gate=gate,
                    u=u,
                    logp=lp,
                    z=z,
                    mu=mu,
                    sd=sd,
                )
            )
            self.support += gate.sum(0)
        batch = {k: torch.stack([r[k] for r in rows]) for k in rows[0]}
        del rows
        native_measured_cost = (
            compute_episode_kpis(self.col.state, self.c.graph)["total_cost"]
            - warmup_native_cost
        )
        reward_cost = -100 * batch["reward"].sum((0, 2))
        torch.testing.assert_close(
            reward_cost, native_measured_cost, rtol=2e-6, atol=0.01
        )
        returns = complete_returns(batch["reward"])
        advantage = returns - batch["value"]
        rms = advantage.square().mean().sqrt().clamp_min(1e-8)
        batch["returns"] = returns
        batch["advantage"] = advantage / rms
        if batch["reward"][:60].count_nonzero() or self.col.day != 425:
            raise ValueError("Native reward window or full episode boundary changed")
        if not all(torch.isfinite(v).all() for v in batch.values()):
            raise FloatingPointError("Nonfinite complete-return rollout")
        self.collection_diagnostics = {
            "advantage_rms": float(rms),
            "native_full_window_cost_max_absolute_error": float(
                (reward_cost - native_measured_cost).abs().max()
            ),
            "baseline_preupdate_sha256": tensor_hash(self.critic.state_dict()),
            "gate_activity_by_route": batch["gate"].float().mean((0, 1, 2)).tolist(),
            "all_routes_off_fraction": float((~batch["gate"].any(-1)).float().mean()),
            "phase_baseline_rmse": [
                float((returns[a:b] - batch["value"][a:b]).square().mean().sqrt())
                for a, b in [(0, 60), (60, 150), (150, 250), (250, 350), (350, 425)]
            ],
            "mean_measured_network_cost": float(
                -100 * batch["reward"].sum((0, 2)).mean()
            ),
            "warmup_return_nonzero": bool(returns[:60].count_nonzero()),
            "effective_location": self.summary(batch["mu"]),
            "compressed_dynamic": self.summary(batch["dynamic"]),
        }
        return batch

    def update(self, batch: dict[str, torch.Tensor]) -> dict:
        """Fit frozen rollout targets with separate four-epoch network budgets."""
        if self.updates >= self.manifest["remaining_updates"]:
            raise ValueError("Cumulative update budget exhausted")
        if not all(torch.isfinite(v).all() for v in batch.values()):
            raise FloatingPointError("Nonfinite update batch")
        before = self.actor_hash()
        warmup = self.updates < self.manifest["critic_only_updates"]
        count = batch["value"].numel()
        actor_metrics, critic_metrics, tails = [], [], []
        stop = False
        grad_routes = torch.zeros(4, device=self.c.graph.device)
        if not warmup:
            for _ in range(self.epochs):
                order = torch.randperm(
                    count, device=self.c.graph.device, generator=self.shuffle
                )
                for start in range(0, count, 8192):
                    idx = order[start : start + 8192]
                    sku = idx % self.c.graph.num_skus
                    x = self.p.features(batch["dynamic"].reshape(-1, 24)[idx], sku)
                    z, mu, sd = self.actor(x, sku)
                    oldz, oldmu, oldsd = (
                        batch[k].reshape(-1, 4)[idx] for k in ("z", "mu", "sd")
                    )
                    gate = batch["gate"].reshape(-1, 4)[idx]
                    if not torch.equal(gate, z >= 0):
                        raise ValueError("Frozen gate changed on stored observations")
                    normal_kl = (
                        (sd / oldsd).log()
                        + (oldsd.square() + (oldmu - mu).square()) / (2 * sd.square())
                        - 0.5
                    )
                    kl_rows = torch.where(gate, normal_kl, 0.0).sum(-1)
                    kl = kl_rows.mean()
                    if not torch.isfinite(kl_rows).all():
                        raise FloatingPointError("Nonfinite joint actor KL")
                    tails.append([float(kl), *self.summary(kl_rows).values()])
                    if float(kl.detach()) > 0.02:
                        stop = True
                        break
                    lp = self.actor.likelihood(
                        batch["gate"].reshape(-1, 4)[idx],
                        batch["u"].reshape(-1, 4)[idx],
                        z,
                        mu,
                        sd,
                        self.p.q_scale[sku, None],
                    )
                    ratio = (lp - batch["logp"].flatten()[idx]).exp()
                    adv = batch["advantage"].flatten()[idx]
                    surrogate = -torch.minimum(
                        ratio * adv, ratio.clamp(1 - self.clip, 1 + self.clip) * adv
                    ).mean()
                    entropy = torch.zeros((), device=z.device)
                    norm = self._step(
                        surrogate,
                        self.actor_optimizer,
                        self.actor_parameters,
                    )
                    grad_routes += (
                        self.actor.quantities.weight.grad.detach().abs().sum(1)
                    )
                    actor_metrics.append(
                        [
                            float(surrogate.detach()),
                            float(entropy.detach()),
                            float(kl.detach()),
                            norm,
                        ]
                    )
                if stop:
                    break
        # This loop is independent: even rejection of the first actor minibatch
        # leaves the full declared critic fitting budget available.
        for _ in range(self.epochs):
            order = torch.randperm(
                count, device=self.c.graph.device, generator=self.critic_shuffle
            )
            for start in range(0, count, 8192):
                idx = order[start : start + 8192]
                sku = idx % self.c.graph.num_skus
                x = self.p.features(batch["dynamic"].reshape(-1, 24)[idx], sku)
                mse = (self.critic(x) - batch["returns"].flatten()[idx]).square().mean()
                norm = self._step(
                    0.5 * mse, self.critic_optimizer, self.critic_parameters
                )
                critic_metrics.append([float(mse.detach()), norm])
        self.verify_frozen()
        after = self.actor_hash()
        if warmup and before != after:
            raise ValueError("Critic-only update changed learned actor")
        target = batch["returns"].flatten()
        errors = []
        with torch.no_grad():
            for start in range(0, count, 8192):
                idx = torch.arange(
                    start, min(start + 8192, count), device=self.c.graph.device
                )
                errors.append(
                    target[idx]
                    - self.critic(
                        self.p.features(
                            batch["dynamic"].reshape(-1, 24)[idx],
                            idx % self.c.graph.num_skus,
                        )
                    )
                )
        error = torch.cat(errors)
        variance = target.var(unbiased=False)
        explained = (
            float(1 - error.var(unbiased=False) / variance)
            if float(variance) > 0
            else None
        )
        self.updates += 1
        self.steps += len(actor_metrics) + len(critic_metrics)
        return {
            "update": self.updates,
            "phase_new_updates": self.updates,
            "critic_only": warmup,
            "actor_hash_before": before,
            "actor_hash_after": after,
            "actor_steps": len(actor_metrics),
            "critic_steps": len(critic_metrics),
            "kl_stopped": stop,
            "actor_loss_entropy_kl_grad_mean": torch.tensor(actor_metrics)
            .mean(0)
            .tolist()
            if actor_metrics
            else None,
            "critic_mse_grad_mean": torch.tensor(critic_metrics).mean(0).tolist(),
            "value_mse_after": float(error.square().mean()),
            "explained_variance_after": explained,
            "kl_mean_max_p99_p999_max_across_minibatches": torch.tensor(tails)
            .amax(0)
            .tolist()
            if tails
            else None,
            "quantity_gradient_by_route": grad_routes.tolist(),
            "collection_diagnostics": self.collection_diagnostics,
            "environment_transitions": self.updates * self.num_envs * self.rollout,
            "sku_transitions": self.updates
            * self.num_envs
            * self.rollout
            * self.c.graph.num_skus,
        }
