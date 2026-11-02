# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Original gated LogNormal distribution, separate critic, GAE, and Adam."""

from __future__ import annotations

import copy
import math

import torch
from inventory_lab.config.scenario import ScenarioComponents
from torch import nn
from torch.nn import functional as F

from .features import Actor, Policy


class Critic(nn.Module):
    """Independent per-SKU value network."""

    def __init__(self, actor: Actor) -> None:
        """Create an independent critic with the actor's frozen normalization."""
        super().__init__()
        self.register_buffer("center", actor.center.detach().clone())
        self.register_buffer("scale", actor.scale.detach().clone())
        self.net = nn.Sequential(
            nn.Linear(635, 256, device=next(actor.parameters()).device),
            nn.SiLU(),
            nn.Linear(256, 256, device=next(actor.parameters()).device),
            nn.SiLU(),
            nn.Linear(256, 1, device=next(actor.parameters()).device),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return per-SKU values for [...,635] permitted features."""
        return self.net((x - self.center) / self.scale).squeeze(-1)


class Distribution(nn.Module):
    """Bernoulli gates and physical-unit LogNormal requests."""

    def __init__(self, policy: Policy, c: ScenarioComponents) -> None:
        """Create learned spread and immutable reference residuals for alternate routes."""
        super().__init__()
        self.actor = policy.actor
        self.reference = copy.deepcopy(policy.actor).requires_grad_(False)
        self.register_buffer("q_scale", policy.projection.q_scale.clone())
        mu = c.demand_sampler.mu
        g = c.graph
        p = policy.projection
        priors = []
        for node in p.nodes.tolist():
            if node in g.retailer_indices.tolist():
                demand = mu[g.retailer_indices.tolist().index(node)]
            else:
                downstream = sorted(
                    {
                        int(g.edge_dst[e])
                        for e in range(g.num_edges)
                        if int(g.edge_src[e]) == node
                        and e in set(p.routes[:, ::2].flatten().tolist())
                        and (int(g.edge_dst[e]) in g.retailer_indices.tolist())
                    }
                )
                if not downstream:
                    raise RuntimeError("Invariant failed: downstream")
                demand = mu[
                    [g.retailer_indices.tolist().index(d) for d in downstream]
                ].sum(0)
            priors.extend([torch.maximum(torch.ones_like(demand), 0.25 * demand)] * 2)
        self.register_buffer("prior", torch.stack(priors, -1))
        self.register_buffer("alternate", torch.arange(12, device=g.device) % 2 == 1)
        lo, hi = (math.log(0.05), math.log(0.3))
        fraction = (math.log(0.1) - lo) / (hi - lo)
        self.rho = nn.Parameter(
            torch.full(
                (12,), math.log(fraction / (1 - fraction)), device=c.graph.device
            )
        )

    def sigma(self) -> torch.Tensor:
        """Return twelve smoothly bounded LogNormal standard deviations."""
        return (
            math.log(0.05) + (math.log(0.3) - math.log(0.05)) * self.rho.sigmoid()
        ).exp()

    def parameters_at(
        self, x: torch.Tensor, sku: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return gate log-probabilities, effective locations, and learned spread."""
        z, mu = self.actor(x)
        with torch.no_grad():
            _, mu0 = self.reference(x)
        prior = self.prior if sku is None else self.prior[sku]
        scale = self.q_scale[..., None] if sku is None else self.q_scale[sku, None]
        raw = F.logsigmoid(z)
        off = F.logsigmoid(-z)
        logp = torch.where(
            self.alternate,
            torch.logaddexp(
                raw + math.log(0.99), torch.full_like(raw, math.log(0.005))
            ),
            raw,
        )
        logoff = torch.where(
            self.alternate,
            torch.logaddexp(
                off + math.log(0.99), torch.full_like(off, math.log(0.005))
            ),
            off,
        )
        eff = torch.where(
            self.alternate,
            (prior / scale).log() + math.log(4) * torch.tanh((mu - mu0) / math.log(4)),
            mu,
        )
        return (logp, logoff, eff, self.sigma())

    @staticmethod
    def likelihood(
        gates: torch.Tensor,
        u: torch.Tensor,
        logp: torch.Tensor,
        logoff: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        """Sum twelve gate terms and active quantity densities once per SKU."""
        normal = (
            -0.5 * ((u - mu) / sigma).square()
            - sigma.log()
            - 0.5 * math.log(2 * math.pi)
        )
        quantity = normal - u - scale.log()
        return (
            torch.where(gates, logp, logoff) + torch.where(gates, quantity, 0.0)
        ).sum(-1)

    def sample(
        self, x: torch.Tensor, generator: torch.Generator
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        """Sample gates then Gaussian log quantities using one explicitly owned RNG."""
        pars = self.parameters_at(x)
        lp, lq, mu, sd = pars
        gates = torch.rand(lp.shape, device=x.device, generator=generator) < lp.exp()
        u = mu + sd * torch.randn(mu.shape, device=x.device, generator=generator)
        q = torch.where(gates, self.q_scale[None, :, None] * u.exp(), 0.0)
        if not (torch.isfinite(q).all() and (q >= 0).all()):
            raise RuntimeError(
                "Invariant failed: torch.isfinite(q).all() and (q >= 0).all()"
            )
        ell = self.likelihood(gates, u, *pars, self.q_scale[None, :, None])
        return (q, gates, u, ell, pars)

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        """Use gate probability >= 0.5 and the conditional median without clipping."""
        lp, lq, mu, sd = self.parameters_at(x)
        return torch.where(lp >= lq, self.q_scale[None, :, None] * mu.exp(), 0.0)

    def metadata(self) -> dict[str, object]:
        """Describe the deployable distribution independently of training code."""
        return {
            "epsilon": 0.01,
            "sigma_bounds": [0.05, 0.3],
            "sigma_parameterization": "exp(log(.05)+(log(.30)-log(.05))*sigmoid(rho))",
            "sigma": self.sigma().detach().tolist(),
            "alternate_median": "prior*exp(log(4)*tanh((mu-mu_frozen)/log(4)))",
            "prior": "max(1,.25*destination_mean_daily_demand)",
            "decode": "actual gate probability >= .5; conditional median",
            "likelihood": "per-SKU sum of 12 Bernoulli and active LogNormal physical-unit terms",
            "critic_interface": {
                "version": 2,
                "input": "[B,2000,635]",
                "output": "[B,2000]",
            },
            "initial_positive_support": [j % 2 == 0 for j in range(12)],
        }


def gae(
    reward: torch.Tensor,
    values: torch.Tensor,
    successor: torch.Tensor,
    reset: torch.Tensor,
    absorbing: torch.Tensor,
    gamma: float = 0.999,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bootstrap pre-reset successors while stopping GAE recursion across resets."""
    delta = reward + gamma * successor * ~absorbing[..., None] - values
    advantage = torch.empty_like(delta)
    tail = torch.zeros_like(delta[0])
    for t in range(len(delta) - 1, -1, -1):
        tail = delta[t] + gamma * lam * ~reset[t, :, None] * tail
        advantage[t] = tail
    return (advantage, advantage + values)


def optimizer_for(
    dist: Distribution, critic: Critic, lr: float = 3e-05
) -> torch.optim.Adam:
    """Create original Adam parameter groups, including one-tenth-rate spread."""
    return torch.optim.Adam(
        [
            {"params": dist.actor.parameters(), "lr": lr},
            {"params": [dist.rho], "lr": lr * 0.1},
            {"params": critic.parameters(), "lr": 0.0003},
        ],
        weight_decay=0,
        capturable=next(critic.parameters()).is_cuda,
    )
