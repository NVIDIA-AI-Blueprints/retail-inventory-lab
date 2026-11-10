# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed three-pass proportional refill; a causal allocation heuristic, not a solver."""

import torch


def refill_allocate(self, st, need, lot, marginal, price, bucket):
    """Allocate primary then alternate routes with source and shared-pool projections."""
    g = self.graph
    b = need.shape[0]
    q = torch.zeros(b, self.A, device=g.device)
    stock = self.available_stock(st)
    delivered = torch.zeros_like(need)
    caps = self.caps[:, bucket].expand(b, -1).clone()
    for alternate in [False, True]:
        mask = self.alt == alternate
        positive = marginal[:, 0, self.dest] > price
        desired = (
            need[:, self.dest]
            * torch.where(marginal[:, 1, self.dest] > price, 1.0, 0.5)
            * positive
            * mask
        )
        for _ in range(3):
            proposal = (desired - delivered[:, self.dest]).clamp_min(0) * mask
            proposal = torch.minimum(
                proposal, (g.edge_ship_bounds[self.e, 1] - q).clamp_min(0)
            )
            source_total = self.grouped_sum(proposal, self.source_groups)
            source_scale = (stock / source_total.clamp_min(1e-12)).clamp_max(1)
            proposal[:, self.source_mask] *= source_scale[
                :, self.source[self.source_mask]
            ]
            pool_total = self.grouped_sum(proposal * self.poolcoeff, self.pool_groups)
            pool_scale = (caps / pool_total.clamp_min(1e-12)).clamp_max(1)
            proposal = torch.floor(proposal * pool_scale[:, self.pool])
            minimum = torch.where(q > 0, 1.0, (0.25 * lot[:, self.dest]).clamp_min(1))
            proposal = torch.where(proposal >= minimum, proposal, 0.0)
            q += proposal
            delivered += self.grouped_sum(proposal, self.destination_groups)
            stock = (stock - self.grouped_sum(proposal, self.source_groups)).clamp_min(
                0
            )
            caps = (
                caps - self.grouped_sum(proposal * self.poolcoeff, self.pool_groups)
            ).clamp_min(0)
    return q
