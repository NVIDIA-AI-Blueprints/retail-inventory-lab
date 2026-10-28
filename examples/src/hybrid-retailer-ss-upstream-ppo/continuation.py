# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Separated PPO fitting and complete state for one budgeted policy continuation."""

from __future__ import annotations

import hashlib
from dataclasses import fields
from pathlib import Path

import torch
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from policy import Actor, Projection
from simulation import Collector
from training import Trainer


class ContinuationTrainer(Trainer):
    """Retain a trained actor while fitting the critic independently of actor KL."""

    def __init__(self, c, p: Projection, actor: Actor, manifest: dict) -> None:
        """Initialize explicitly fresh critic/optimizers and new declared streams."""
        actor_lr = manifest.get("actor_lr", 1e-5)
        clip = manifest.get("clip", 0.2)
        rng_seed = manifest.get("rng_seed", manifest["seed"])
        super().__init__(
            c, p, actor, manifest["training_labels"], rng_seed, actor_lr, clip
        )
        del self.optimizer
        self.manifest = manifest
        self.actor_parameters = [v for v in actor.parameters() if v.requires_grad]
        self.critic_parameters = list(self.critic.parameters())
        self.actor_optimizer = torch.optim.Adam(
            [
                {
                    "params": [
                        v
                        for n, v in actor.named_parameters()
                        if n != "rho" and v.requires_grad
                    ],
                    "lr": actor_lr,
                },
                {"params": [actor.rho], "lr": actor_lr / 10},
            ],
            eps=1e-8,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic_parameters, lr=3e-4, eps=1e-8
        )
        self.critic_shuffle = torch.Generator(device=c.graph.device).manual_seed(
            rng_seed + 300000
        )
        self.frozen = {
            k: v.detach().clone()
            for k, v in actor.state_dict().items()
            if k.startswith("reference_") or k in ("prior", "scale", "alternate")
        }
        actor_ids = {id(v) for v in self.actor_parameters}
        critic_ids = {id(v) for v in self.critic_parameters}
        if actor_ids & critic_ids or any(
            id(v) in actor_ids
            for n, v in actor.named_parameters()
            if n.startswith("reference_")
        ):
            raise ValueError("Optimizer ownership overlaps or includes reference")

    def inherit(self, path: Path) -> None:
        """Branch matching model/moments while retaining fresh declared branch RNGs."""
        if file_hash(path) != self.manifest["source"]["training_state_sha256"]:
            raise ValueError("Source training state hash differs")
        saved = torch.load(path, map_location=self.c.graph.device, weights_only=False)
        if saved["updates"] != self.manifest["source"]["update"]:
            raise ValueError("Training state belongs to a different source checkpoint")
        for key, value in self.actor.state_dict().items():
            torch.testing.assert_close(value, saved["actor"][key], rtol=0, atol=0)
        self.critic.load_state_dict(saved["critic"])
        self.actor_optimizer.load_state_dict(saved["actor_optimizer"])
        self.critic_optimizer.load_state_dict(saved["critic_optimizer"])
        self.actor_optimizer.param_groups[0]["lr"] = self.manifest["actor_lr"]
        self.actor_optimizer.param_groups[1]["lr"] = self.manifest["actor_lr"] / 10
        if self.critic_optimizer.param_groups[0]["lr"] != 0.0003:
            raise ValueError("Inherited critic learning rate changed")
        self.verify_frozen()
        if self.updates != 0 or self.col.day != 0:
            raise ValueError("New branch counters and collector must start at zero")

    def verify_frozen(self) -> None:
        """Reject any change to retailer, reference, prior or scale tensors."""
        for key, value in self.frozen.items():
            torch.testing.assert_close(
                self.actor.state_dict()[key], value, rtol=0, atol=0
            )
        torch.testing.assert_close(self.p.rule.a, self.frozen_a, rtol=0, atol=0)
        torch.testing.assert_close(self.p.rule.b, self.frozen_b, rtol=0, atol=0)

    @staticmethod
    def _step(
        loss: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        parameters: list[torch.Tensor],
    ) -> float:
        """Reject nonfinite losses/gradients/parameters and apply declared clipping."""
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite optimization loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 0.5, error_if_nonfinite=True)
        optimizer.step()
        if not all(torch.isfinite(v).all() for v in parameters):
            raise FloatingPointError("Nonfinite parameter after update")
        return float(norm)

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
                    prob = oldz.sigmoid()
                    normal_kl = (
                        (sd / oldsd).log()
                        + (oldsd.square() + (oldmu - mu).square()) / (2 * sd.square())
                        - 0.5
                    )
                    kl_rows = (
                        prob
                        * (
                            torch.nn.functional.logsigmoid(oldz)
                            - torch.nn.functional.logsigmoid(z)
                        )
                        + (1 - prob)
                        * (
                            torch.nn.functional.logsigmoid(-oldz)
                            - torch.nn.functional.logsigmoid(-z)
                        )
                        + prob * normal_kl
                    ).sum(-1)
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
                    entropy = torch.distributions.Bernoulli(logits=z).entropy().mean()
                    norm = self._step(
                        surrogate - 0.001 * entropy,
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
            "cumulative_updates": self.manifest["U_spent"] + self.updates,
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

    def save(self, path: Path) -> None:
        """Save complete state, excluding native resolver trust caches and scratch."""
        self.verify_frozen()
        state = {
            "schema": 1,
            "manifest": self.manifest,
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "sampling_rng": self.rng.get_state(),
            "shuffle_rng": self.shuffle.get_state(),
            "critic_shuffle_rng": self.critic_shuffle.get_state(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else [],
            "updates": self.updates,
            "steps": self.steps,
            "next_group": self.next_group,
            "support": self.support,
            "stream_evidence": self.stream_evidence,
            "collector": {
                "labels": self.col.labels,
                "day": self.col.day,
                "hashes": self.col.hashes(),
                "demand_rng": self.col.demand_rng.get_state(),
                "lead_rng": self.col.lead_rng.get_state(),
                "tensors": {
                    f.name: getattr(self.col.state, f.name)
                    for f in fields(self.col.state)
                    if not f.name.startswith("_")
                    and isinstance(getattr(self.col.state, f.name), torch.Tensor)
                },
            },
        }
        temporary = path.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(path)

    def restore(self, path: Path) -> None:
        """Restore native tensors and RNGs; replay only exogenous bytes for hashes."""
        state = torch.load(path, map_location=self.c.graph.device, weights_only=False)
        if state["schema"] != 1 or state["manifest"] != self.manifest:
            raise ValueError("Training-state manifest mismatch")
        for name in ("actor", "critic", "actor_optimizer", "critic_optimizer"):
            getattr(self, name).load_state_dict(state[name])
        for name, key in (
            ("rng", "sampling_rng"),
            ("shuffle", "shuffle_rng"),
            ("critic_shuffle", "critic_shuffle_rng"),
        ):
            getattr(self, name).set_state(state[key].cpu())
        for name in ("updates", "steps", "next_group", "support", "stream_evidence"):
            setattr(self, name, state[name])
        saved = state["collector"]
        self.col = Collector(self.c, saved["labels"], hash_streams=True)
        for _ in range(saved["day"]):
            demand = self.c.demand_sampler.sample(
                len(saved["labels"]),
                generator=self.col.demand_rng,
                out=self.col.buffers.demand_noise,
            )
            lead = self.c.lead_time_module.sample(
                len(saved["labels"]),
                generator=self.col.lead_rng,
                out=self.col.buffers.lead_time_noise,
            )
            self.col.streams["demand"].update(demand.cpu().numpy().tobytes())
            self.col.streams["lead_time"].update(lead.cpu().numpy().tobytes())
        if self.col.hashes() != saved["hashes"]:
            raise ValueError("Restored exogenous stream hashes differ")
        for name in ("demand_rng", "lead_rng"):
            torch.testing.assert_close(
                getattr(self.col, name).get_state(), saved[name].cpu(), rtol=0, atol=0
            )
        for name, value in saved["tensors"].items():
            getattr(self.col.state, name).copy_(value)
        self.col.day = saved["day"]
        resolve_policy_inputs(
            self.col.state,
            self.c.graph,
            self.c.demand_sampler,
            self.c.lead_time_module,
            self.c.cost_module,
        )
        torch.set_rng_state(state["cpu_rng"].cpu())
        if state["cuda_rng"]:
            torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda_rng"]])
        self.verify_frozen()


def file_hash(path: Path) -> str:
    """Return SHA256 identity for a bounded input artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_hash(values: dict) -> str:
    """Hash nested tensor states without serialization-storage identity effects."""
    digest = hashlib.sha256()

    def visit(value: object) -> None:
        """Hash sorted mappings, tensors and scalar metadata deterministically."""
        if isinstance(value, dict):
            for key in sorted(value, key=str):
                digest.update(str(key).encode())
                visit(value[key])
        elif isinstance(value, torch.Tensor):
            digest.update(str(value.dtype).encode())
            digest.update(str(tuple(value.shape)).encode())
            digest.update(value.detach().cpu().numpy().tobytes())
        else:
            digest.update(repr(value).encode())

    visit(values)
    return digest.hexdigest()
