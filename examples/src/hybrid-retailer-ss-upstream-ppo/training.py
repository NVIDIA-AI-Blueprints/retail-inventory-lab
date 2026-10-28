# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Finite-horizon PPO with joint upstream likelihood and native SKU costs."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from inventory_lab.config.scenario import ScenarioComponents
from policy import Actor, Critic, Projection
from simulation import Collector


def gae(
    reward: torch.Tensor,
    value: torch.Tensor,
    successor: torch.Tensor,
    terminal: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gamma=1 GAE; finite terminals zero bootstrap and stop reset recursion."""
    advantage = torch.empty_like(reward)
    running = torch.zeros_like(reward[0])
    for day in reversed(range(reward.shape[0])):
        alive = (~terminal[day]).to(reward.dtype)
        delta = reward[day] + alive * successor[day] - value[day]
        running = delta + 0.95 * alive * running
        advantage[day] = running
    return advantage, advantage + value


class Trainer:
    """One independent learner; no rollout or policy sharing between learners."""

    def __init__(
        self,
        c: ScenarioComponents,
        p: Projection,
        actor: Actor,
        labels: list[int],
        seed: int,
        lr: float,
        clip: float,
        *,
        num_envs: int = 32,
        rollout: int = 128,
        epochs: int = 4,
    ) -> None:
        """Bind frozen retailer rules, independent RNGs and declared optimizers."""
        self.c, self.p, self.actor = c, p, actor
        torch.manual_seed(seed)
        self.critic = Critic(p.features_count).to(c.graph.device)
        self.optimizer = torch.optim.Adam(
            [
                {
                    "params": [
                        v
                        for name, v in actor.named_parameters()
                        if name != "rho" and v.requires_grad
                    ],
                    "lr": lr,
                },
                {"params": [actor.rho], "lr": lr / 10},
                {"params": self.critic.parameters(), "lr": 0.0003},
            ]
        )
        self.labels = labels
        self.next_group = num_envs
        self.num_envs, self.rollout, self.epochs = num_envs, rollout, epochs
        self.col = Collector(c, labels[:num_envs], hash_streams=True)
        self.stream_evidence = []
        self.rng = torch.Generator(device=c.graph.device).manual_seed(seed + 100000)
        self.shuffle = torch.Generator(device=c.graph.device).manual_seed(seed + 200000)
        self.clip = clip
        self.updates = 0
        self.steps = 0
        self.last_observation = None
        self.last_sample = None
        self.collection_diagnostics = {}
        self.support = torch.zeros(
            c.graph.num_skus, 4, device=c.graph.device, dtype=torch.int64
        )
        self.frozen_a = p.rule.a.clone()
        self.frozen_b = p.rule.b.clone()

    @staticmethod
    def summary(value: torch.Tensor) -> dict[str, float]:
        """Record exact maximum and bounded deterministic subsample upper quantiles."""
        flat = value.detach().flatten()
        sample = flat[:: max(1, flat.numel() // 65536)].float()
        q = torch.quantile(sample, torch.tensor([0.99, 0.999], device=flat.device))
        return {
            "max": float(flat.max()),
            "p99_subsample": float(q[0]),
            "p999_subsample": float(q[1]),
        }

    def save_failure(self, path: Path, error: Exception) -> None:
        """Persist first failure with one native environment and bounded actor inputs."""
        if path.exists():
            return
        x = self.last_observation
        context = {}
        row = sku = route = 0
        if x is not None:
            with torch.no_grad():
                raw = self.actor.quantities(self.actor.trunk(x))
                invalid = (~torch.isfinite(raw)).nonzero()
                if len(invalid):
                    row, sku, route = invalid[0].tolist()
                else:
                    flat = int(raw.argmax())
                    row, sku, route = (
                        flat // (raw.shape[1] * 4),
                        (flat // 4) % raw.shape[1],
                        flat % 4,
                    )
                reference = self.actor.reference_quantities(
                    self.actor.reference_trunk(x[row, sku])
                )
                effective = torch.where(
                    self.actor.alternate,
                    (self.actor.prior[sku] / self.actor.scale[sku]).log()
                    + 1.38629436112
                    * torch.tanh((raw[row, sku] - reference) / 1.38629436112),
                    raw[row, sku],
                )
                context = {
                    "input": x[row, sku].detach().cpu(),
                    "raw_location": raw[row, sku].detach().cpu(),
                    "effective_location": effective.detach().cpu(),
                    "reference_location": reference.cpu(),
                    "rho": self.actor.rho.detach().cpu(),
                    "sample": [v[row, sku].detach().cpu() for v in self.last_sample]
                    if self.last_sample is not None
                    else None,
                }
        action_index = int(self.p.mapping[sku, route])
        torch.save(
            {
                "error": repr(error),
                "update": self.updates + 1,
                "day": self.col.day,
                "environment_row": row,
                "sku": sku,
                "route": route,
                "action_index": action_index,
                "edge": int(self.c.graph.action_edge[action_index]),
                "alternative": bool(self.actor.alternate[route]),
                "labels": self.col.labels,
                "group_seed": self.col.seed,
                "sampling_rng_before_action": getattr(
                    self, "pre_action_rng", self.rng.get_state()
                ),
                "sampling_rng": self.rng.get_state(),
                "shuffle_rng": self.shuffle.get_state(),
                "demand_rng": self.col.demand_rng.get_state(),
                "lead_rng": self.col.lead_rng.get_state(),
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "actor_sha256": self.actor_hash(),
                "source_hashes": {
                    f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                    for f in Path(__file__).parent.glob("*.py")
                },
                "native_state_row": {
                    name: getattr(self.col.state, name)[row].cpu()
                    for name in ("inventory", "pipeline", "costs", "realized_shipments")
                },
                "actor_context": context,
            },
            path,
        )

    def actor_hash(self) -> str:
        """Hash actor, spread, reference and prior in stable tensor order."""
        digest = hashlib.sha256()
        for name, value in self.actor.state_dict().items():
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
        return digest.hexdigest()

    @torch.no_grad()
    def collect(self) -> dict[str, torch.Tensor]:
        """Retain warmup transitions, actual successor values and finite terminals."""
        rows = []
        for _ in range(self.rollout):
            if self.col.day == 425:
                self.stream_evidence.append(
                    {"labels": self.col.labels, "hashes": self.col.hashes()}
                )
                group = self.labels[self.next_group : self.next_group + self.num_envs]
                if len(group) != self.num_envs:
                    raise ValueError("Training seed reservation exhausted")
                self.next_group += self.num_envs
                self.col = Collector(self.c, group, hash_streams=True)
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
            if reward is None:
                raise RuntimeError("Missing per-SKU native reward")
            next_req = self.p.rule(self.col.state)
            next_dynamic = self.p.dynamic(self.col.state, next_req)
            successor = self.critic(self.p.features(next_dynamic))
            terminal = torch.full_like(value, self.col.day == 425, dtype=torch.bool)
            rows.append(
                {
                    "dynamic": dynamic,
                    "value": value,
                    "successor": successor,
                    "terminal": terminal,
                    "reward": reward,
                    "gate": gate,
                    "u": u,
                    "logp": lp,
                    "z": z,
                    "mu": mu,
                    "sd": sd,
                }
            )
            self.support += gate.sum(0)
        batch = {key: torch.stack([row[key] for row in rows]) for key in rows[0]}
        advantage, returns = gae(
            batch["reward"], batch["value"], batch["successor"], batch["terminal"]
        )
        sampled_q = self.p.q_scale[None, None, :, None] * batch["u"].exp()
        self.collection_diagnostics = {
            "requested_quantity": self.summary(
                torch.where(batch["gate"], sampled_q, 0.0)
            ),
            "effective_location": self.summary(batch["mu"]),
            "compressed_dynamic": self.summary(batch["dynamic"]),
            "alternative_gate_fraction": float(
                batch["gate"][..., [1, 3]].float().mean()
            ),
            "alternative_bound_saturation": float(
                (
                    (
                        batch["mu"][..., [1, 3]]
                        - (self.actor.prior[:, [1, 3]] / self.actor.scale).log()
                    ).abs()
                    > 0.99 * 1.38629436112
                )
                .float()
                .mean()
            ),
            "inventory": self.summary(self.col.state.inventory[:, self.p.nodes]),
            "pipeline": self.summary(self.col.state.pipeline),
        }
        batch["advantage"] = advantage / advantage.square().mean().sqrt().clamp_min(
            1e-8
        )
        batch["returns"] = returns
        if not all(torch.isfinite(v).all() for v in batch.values()):
            raise FloatingPointError("Nonfinite rollout, GAE or value target")
        return batch

    def update(
        self, batch: dict[str, torch.Tensor]
    ) -> dict[str, float | int | bool | list[float]]:
        """Uniformly shuffle all SKU transitions and optimize clipped joint ratios."""
        warmup = self.updates < 2
        before = self.actor_hash()
        count = batch["value"].numel()
        stop = False
        grad_by_route = torch.zeros(4, device=self.c.graph.device)
        metrics = []
        kl_tails = []
        steps = 0
        for _ in range(self.epochs):
            order = torch.randperm(
                count, device=self.c.graph.device, generator=self.shuffle
            )
            for start in range(0, count, 8192):
                idx = order[start : start + 8192]
                sku = idx % self.c.graph.num_skus
                x = self.p.features(batch["dynamic"].reshape(-1, 24)[idx], sku)
                with torch.set_grad_enabled(not warmup):
                    z, mu, sd = self.actor(x, sku)
                gate = batch["gate"].reshape(-1, 4)[idx]
                u = batch["u"].reshape(-1, 4)[idx]
                lp = self.actor.likelihood(
                    gate, u, z, mu, sd, self.p.q_scale[sku, None]
                )
                oldz = batch["z"].reshape(-1, 4)[idx]
                oldmu = batch["mu"].reshape(-1, 4)[idx]
                oldsd = batch["sd"].reshape(-1, 4)[idx]
                oldprob = oldz.sigmoid()
                normal_kl = (
                    (sd / oldsd).log()
                    + (oldsd.square() + (oldmu - mu).square()) / (2 * sd.square())
                    - 0.5
                )
                per_sku_kl = (
                    oldprob
                    * (
                        torch.nn.functional.logsigmoid(oldz)
                        - torch.nn.functional.logsigmoid(z)
                    )
                    + (1 - oldprob)
                    * (
                        torch.nn.functional.logsigmoid(-oldz)
                        - torch.nn.functional.logsigmoid(-z)
                    )
                    + oldprob * normal_kl
                ).sum(-1)
                kl = per_sku_kl.mean()
                kl_tails.append(
                    torch.stack(
                        [
                            per_sku_kl.max(),
                            torch.quantile(per_sku_kl.detach(), 0.99),
                            torch.quantile(per_sku_kl.detach(), 0.999),
                        ]
                    )
                )
                if not torch.isfinite(kl):
                    raise ValueError("Nonfinite joint KL")
                if float(kl.detach()) > 0.02:
                    stop = True
                    break
                ratio = (lp - batch["logp"].flatten()[idx]).exp()
                adv = batch["advantage"].flatten()[idx]
                actor_loss = -torch.minimum(
                    ratio * adv, ratio.clamp(1 - self.clip, 1 + self.clip) * adv
                ).mean()
                value_loss = (
                    (self.critic(x) - batch["returns"].flatten()[idx]).square().mean()
                )
                entropy = torch.distributions.Bernoulli(logits=z).entropy().mean()
                loss = (
                    0.5 * value_loss
                    if warmup
                    else actor_loss + 0.5 * value_loss - 0.001 * entropy
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite PPO loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.actor.quantities.weight.grad is not None:
                    grad_by_route += self.actor.quantities.weight.grad.abs().sum(1)
                norm = torch.nn.utils.clip_grad_norm_(
                    [*self.actor.parameters(), *self.critic.parameters()],
                    0.5,
                    error_if_nonfinite=True,
                )
                self.optimizer.step()
                if not all(
                    torch.isfinite(v).all()
                    for group in self.optimizer.param_groups
                    for v in group["params"]
                ):
                    raise FloatingPointError("Nonfinite parameter after optimizer step")
                metrics.append(
                    torch.stack(
                        [
                            actor_loss.detach(),
                            value_loss.detach(),
                            entropy.detach(),
                            kl.detach(),
                            norm.detach(),
                        ]
                    )
                )
                steps += 1
            if stop:
                break
        if not metrics:
            raise ValueError("No optimizer steps completed")
        torch.testing.assert_close(self.p.rule.a, self.frozen_a, rtol=0, atol=0)
        torch.testing.assert_close(self.p.rule.b, self.frozen_b, rtol=0, atol=0)
        after = self.actor_hash()
        if warmup and before != after:
            raise ValueError("Actor or spread changed during critic-only warmup")
        self.updates += 1
        self.steps += steps
        mean = torch.stack(metrics).mean(0).tolist()
        return {
            "update": self.updates,
            "collection_diagnostics": self.collection_diagnostics,
            "kl_max_p99_p999_max_across_minibatches": torch.stack(kl_tails)
            .amax(0)
            .tolist(),
            "critic_only": warmup,
            "actor_hash_before": before,
            "actor_hash_after": after,
            "optimizer_steps": steps,
            "total_optimizer_steps": self.steps,
            "kl_stopped": stop,
            "actor_loss": mean[0],
            "value_loss": mean[1],
            "gate_entropy": mean[2],
            "kl": mean[3],
            "gradient_norm": mean[4],
            "all_route_gradients": bool((grad_by_route > 0).all()),
            "both_dc_gradients": bool((grad_by_route.reshape(2, 2).sum(1) > 0).all()),
            "quantity_gradient_by_route": grad_by_route.tolist(),
            "environment_transitions": self.updates * self.rollout * self.num_envs,
            "sku_transitions": self.updates
            * self.rollout
            * self.num_envs
            * self.c.graph.num_skus,
        }
