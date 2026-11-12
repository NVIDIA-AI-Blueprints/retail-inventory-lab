# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Selected cohort actor; likelihood applies to 54 controls, not shipments."""

import torch
from tensordict.nn import TensorDictModule
from torch import nn
from torchrl.modules import ProbabilisticActor, TanhNormal, ValueOperator

OBS = 157
ACT = 54


class ControlNet(nn.Module):
    """Cohort observation network producing bounded-control distribution parameters."""

    def __init__(self, width=64, std=0.18, obs=OBS, act=ACT):
        """Initialize the selected policy tensors and static graph mappings."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, act),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.act = act
        self.log_std = nn.Parameter(torch.full((act,), float(torch.tensor(std).log())))

    def forward(self, x):
        """Return actor location and clamped learned scale without changing tensor keys."""
        return (
            self.net(x),
            self.log_std.clamp(-3.5, -0.3).exp().expand(*x.shape[:-1], self.act),
        )


def models(device="cpu", width=64, std=0.18):
    """Construct the selected 157-input, 54-control actor and its value network."""
    obs, act = (157, 54)
    net = ControlNet(width, std, obs, act).to(device)
    actor = ProbabilisticActor(
        TensorDictModule(net, in_keys=["observation"], out_keys=["loc", "scale"]),
        in_keys=["loc", "scale"],
        out_keys=["action"],
        distribution_class=TanhNormal,
        distribution_kwargs={"low": -1.0, "high": 1.0, "event_dims": 1},
        return_log_prob=True,
    )
    critic = ValueOperator(
        nn.Sequential(
            nn.Linear(obs, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 1),
        ).to(device),
        in_keys=["observation"],
    )
    return (actor, critic)
