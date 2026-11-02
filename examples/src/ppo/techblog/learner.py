# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One learner with the original independent SKU shuffle and optimizer ordering."""

from __future__ import annotations

from pathlib import Path

import torch
from artifacts import initialize
from collector import NativeCollector
from config import Recipe
from inventory_lab.config.scenario import ScenarioComponents
from model import gae, optimizer_for


class Trainer:
    """Collect 128 native days then optimize 8,192 independently shuffled SKU rows."""

    def __init__(
        self, components: ScenarioComponents, initial: Path, config: Recipe
    ) -> None:
        """Create a fresh learner from the verified imitation actor and seed domains."""
        self.c = components
        self.config = config
        self.num_envs = config.runtime.num_envs
        self.final = True
        self.lr = config.actor_lr
        self.clip = config.clip
        self.p, self.d, self.v = initialize(initial, components)
        self.opt = optimizer_for(self.d, self.v, self.lr)
        device = components.graph.device
        self.rng = torch.Generator(device=device).manual_seed(config.sampling_seed)
        self.shuffle = torch.Generator(device=device).manual_seed(config.shuffle_seed)
        self.base_seed = config.seed_base
        self.next_episode = self.num_envs
        self.used_seeds = list(range(self.base_seed, self.base_seed + self.num_envs))
        self.col = NativeCollector(components, self.p, self.used_seeds)
        self.iteration = 0
        self.transitions = 0
        self.minibatches = 0
        self.partial = []
        self.pending = None
        self.update_epoch = 0
        self.update_offset = 0
        self.order = None
        self.support = torch.zeros(2000, 12, device=device, dtype=torch.long)
        self.requested = torch.zeros(2000, 12, device=device, dtype=torch.float64)
        self.realized = torch.zeros_like(self.requested)
        self.audits = []
        self.curves = []
        self.update_stats = []
        self.kl_rejections = []
        self.location_grad = torch.zeros(3, 12, device=device, dtype=torch.float64)
        self.head_grad = torch.zeros(12, device=device, dtype=torch.float64)
        self.class_ids = torch.tensor(
            [
                0
                if (int(key) - 1) % 1000 < 200
                else 1
                if (int(key) - 1) % 1000 < 700
                else 2
                for key, _ in sorted(
                    components.graph.sku_id_to_idx.items(), key=lambda item: item[1]
                )
            ],
            device=device,
        )

    @torch.no_grad()
    def collect(self, steps: int | None = None) -> None:
        """Collect pre-reset values and form the original pooled RMS-scaled GAE batch."""
        steps = self.config.rollout_steps if steps is None else steps
        while len(self.partial) < steps:
            if self.col.day == 545:
                self.audits.append(self.col.audit())
                if not self.next_episode + self.num_envs < (
                    1000000 if self.final else 100000
                ):
                    raise RuntimeError(
                        "Invariant failed: self.next_episode + self.num_envs < (1000000 if self.final else 100000)"
                    )
                seeds = list(
                    range(
                        self.base_seed + self.next_episode,
                        self.base_seed + self.next_episode + self.num_envs,
                    )
                )
                self.next_episode += self.num_envs
                self.used_seeds.extend(seeds)
                self.col.reset(seeds)
            dynamic = self.p.dynamic(self.col.state)
            x = self.p.features(dynamic)
            value = self.v(x)
            request, gate, u, ell, params = self.d.sample(x, self.rng)
            reward, detail, successor, reset = self.col.advance(self.p.native(request))
            nextvalue = self.v(self.p.features(successor))
            self.partial.append(
                {
                    "dynamic": dynamic,
                    "value": value,
                    "reward": reward,
                    "successor_value": nextvalue,
                    "gate": gate,
                    "u": u,
                    "request": request,
                    "ell": ell,
                    "logp": params[0],
                    "logoff": params[1],
                    "mu": params[2],
                    "sigma": params[3].expand_as(params[2]).clone(),
                    "reset": torch.full(
                        (self.num_envs,),
                        reset,
                        device=self.c.graph.device,
                        dtype=torch.bool,
                    ),
                    "absorbing": torch.zeros(
                        self.num_envs, device=self.c.graph.device, dtype=torch.bool
                    ),
                }
            )
            self.transitions += self.num_envs
            self.support += gate.sum(0)
            self.requested += request.double().sum(0)
            self.realized += (
                self.p.canonical(
                    self.col.state.realized_shipments[
                        :, self.c.graph.action_edge, self.c.graph.action_sku
                    ]
                )
                .double()
                .sum(0)
            )
        batch = {k: torch.stack([r[k] for r in self.partial]) for k in self.partial[0]}
        adv, returns = gae(
            batch["reward"],
            batch["value"],
            batch["successor_value"],
            batch["reset"],
            batch["absorbing"],
        )
        batch["advantage"] = adv / adv.square().mean().sqrt().clamp_min(1e-08)
        batch["returns"] = returns
        batch["pooled_advantage_rms"] = adv.square().mean().sqrt()
        self.pending = batch
        self.partial = []
        self.update_epoch = 0
        self.update_offset = 0
        self.order = None
        self.update_stats = []

    def update(self) -> dict[str, object]:
        """Run four independent SKU permutations, stopping before a KL-rejected step."""
        b = self.pending
        n = b["value"].numel()
        warm = self.iteration < 2
        d = self.d
        v = self.v
        d.rho.requires_grad_(not warm)
        stats = self.update_stats
        stopped = False
        while self.update_epoch < 4 and (not stopped):
            if self.order is None:
                self.order = torch.randperm(
                    n, device=self.c.graph.device, generator=self.shuffle
                )
            for offset in range(self.update_offset, n, 8192):
                index = self.order[offset : offset + 8192]
                sku = index % 2000
                dynamic = b["dynamic"].reshape(-1, 12)[index]
                x = self.p.features(dynamic, sku)
                value = v(x)
                target = b["returns"].flatten()[index]
                value_loss = (value - target).square().mean()
                actor_loss = value_loss * 0
                entropy = actor_loss
                kl = actor_loss
                tail = actor_loss
                if not warm:
                    lp, lq, mu, sd = d.parameters_at(x, sku)
                    mu.retain_grad()

                    def get(key: str) -> torch.Tensor:
                        """Gather the same independently shuffled SKU rows."""
                        return b[key].reshape(-1, 12)[index]

                    ell = d.likelihood(
                        get("gate"), get("u"), lp, lq, mu, sd, self.p.q_scale[sku, None]
                    )
                    ratio = (ell - b["ell"].flatten()[index]).exp()
                    advantages = b["advantage"].flatten()[index]
                    actor_loss = -torch.minimum(
                        ratio * advantages,
                        ratio.clamp(1 - self.clip, 1 + self.clip) * advantages,
                    ).mean()
                    entropy = -(lp.exp() * lp + lq.exp() * lq).mean()
                    with torch.no_grad():
                        oldp = get("logp")
                        oldq = get("logoff")
                        oldmu = get("mu")
                        oldsd = get("sigma")
                        normal_kl = (
                            (sd / oldsd).log()
                            + (oldsd.square() + (oldmu - mu).square())
                            / (2 * sd.square())
                            - 0.5
                        )
                        sku_kl = (
                            oldp.exp() * (oldp - lp)
                            + oldq.exp() * (oldq - lq)
                            + oldp.exp() * normal_kl
                        ).sum(-1)
                        kl = sku_kl.mean()
                        tail = torch.quantile(sku_kl, 0.95)
                    if kl > 0.02:
                        self.kl_rejections.append(
                            {
                                "iteration": self.iteration + 1,
                                "epoch": self.update_epoch,
                                "minibatch_offset": offset,
                                "mean_sku_kl": float(kl),
                                "q95_sku_kl": float(tail),
                                "max_sku_kl": float(sku_kl.max()),
                            }
                        )
                        stopped = True
                        break
                loss = actor_loss + 0.5 * value_loss - 0.001 * entropy
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite PPO loss")
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                if not warm:
                    with torch.no_grad():
                        self.location_grad.index_add_(
                            0, self.class_ids[sku], mu.grad.detach().abs().double()
                        )
                        self.head_grad += (
                            d.actor.quantities.weight.grad.detach().double().norm(dim=1)
                        )
                trainable = list(v.parameters()) + (
                    [] if warm else list(d.actor.parameters()) + [d.rho]
                )
                norm = torch.nn.utils.clip_grad_norm_(
                    trainable, 0.5, error_if_nonfinite=True
                )
                self.opt.step()
                self.minibatches += 1
                self.update_offset = offset + 8192
                stats.append(
                    torch.stack(
                        [
                            actor_loss.detach(),
                            value_loss.detach(),
                            entropy.detach(),
                            kl.detach(),
                            tail.detach(),
                            norm.detach(),
                        ]
                    )
                )
            self.update_epoch += 1
            self.update_offset = 0
            self.order = None
        self.iteration += 1
        result = {
            "iteration": self.iteration,
            "environment_transitions": self.transitions,
            "sku_transitions": self.transitions * 2000,
            "optimizer_minibatches": self.minibatches,
            "critic_only": warm,
            "kl_epoch_stop": stopped,
            "sigma": d.sigma().tolist(),
            "pooled_advantage_rms": float(b["pooled_advantage_rms"]),
            "native_reward_mean": float(b["reward"].mean()),
        }
        if stats:
            result.update(
                dict(
                    zip(
                        [
                            "policy_loss",
                            "value_mse",
                            "gate_entropy",
                            "mean_sku_kl",
                            "q95_sku_kl",
                            "unclipped_gradient_norm",
                        ],
                        torch.stack(stats).mean(0).tolist(),
                    )
                )
            )
        self.pending = None
        self.update_stats = []
        self.curves.append(result)
        return result
