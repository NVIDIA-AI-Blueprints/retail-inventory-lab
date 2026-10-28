# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed post-wrapper teacher-to-GNN KL objective and fidelity diagnostics."""

from __future__ import annotations

import torch
from numerics import joint_kl
from reference.model import Distribution
from torch import nn


class EffectiveActor(nn.Module):
    """Expose effective parameters through DDP while keeping copied spread frozen."""

    def __init__(self, distribution: Distribution) -> None:
        """Bind one actor plus its immutable imitation-reference dependency."""
        super().__init__()
        self.distribution = distribution
        self.distribution.rho.requires_grad_(False)

    def forward(
        self, features: torch.Tensor, sku: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Evaluate the effective, post-wrapper distribution on arbitrary SKUs."""
        return self.distribution.parameters_at(features, sku)


def diagnostics(
    teacher: tuple[torch.Tensor, ...],
    student: tuple[torch.Tensor, ...],
    scale: torch.Tensor,
) -> torch.Tensor:
    """Return per-example KL, gate errors, quantity errors, and requested-flow errors."""
    tlp, tlq, tmu, tsd = teacher
    slp, slq, smu, ssd = student
    tgate, sgate = tlp >= tlq, slp >= slq
    tq, sq = tmu.exp() * scale[:, None], smu.exp() * scale[:, None]
    return torch.stack(
        (
            joint_kl(teacher, student),
            (tgate != sgate).float().mean(-1),
            (tq - sq).abs().mean(-1),
            (torch.where(tgate, tq, 0) - torch.where(sgate, sq, 0)).abs().mean(-1),
        ),
        -1,
    )
