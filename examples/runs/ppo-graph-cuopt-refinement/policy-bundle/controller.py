# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable deterministic deployment of the PPO actor and fixed allocation map."""

import torch

from .allocator import Allocator
from .information import business_view
from .model import models


class RLPolicy(Allocator):
    """Reloaded deterministic actor plus the selected fixed allocation map."""

    def __init__(self, graph, parameters, checkpoint=None):
        """Initialize the selected policy tensors and static graph mappings."""
        super().__init__(graph, parameters)
        self.actor, self.critic = models(
            graph.device, parameters.get("width", 64), parameters.get("std", 0.18)
        )
        if checkpoint:
            state = torch.load(
                checkpoint, map_location=graph.device, weights_only=True
            )
            validate_checkpoint(state)
            self.actor.load_state_dict(state["actor"])
            if state.get("critic") is None:
                self.critic = None
            else:
                self.critic.load_state_dict(state["critic"])
        self.actor.eval()
        if self.critic is not None:
            self.critic.eval()

    def reset(self):
        """Clear policy memory at a new physical episode, not a metric-only reset."""
        super().reset()
        self.held_control = None

    def __call__(self, st):
        """Map current native business inputs to requested shipment quantities."""
        st = business_view(st)
        with torch.no_grad():
            if (
                self.held_control is None
                or self.day % self.parameters.get("control_interval", 1) == 0
            ):
                loc, _ = self.actor.module[0].module(self.features(st))
                self.held_control = loc.tanh()
            self.last_control = self.held_control
            return super().__call__(st, self.held_control)


def validate_checkpoint(state: dict) -> None:
    """Reject superseded training contracts and unsupported allocation maps."""
    SOURCE_DIGEST = "f8ff8bb80f8623c290edb328648b1b113cd476ecc978fe523e0f3d0f446ec940"

    if state["config"].get("training_contract") != "audit-v2-continuing-time-limit":
        raise ValueError("Superseded checkpoint training contract")
    if state.get("scenario_source_digest", SOURCE_DIGEST) != SOURCE_DIGEST:
        raise ValueError("Checkpoint scenario identity mismatch")
    params = state["config"]["parameters"]
    if (
        params.get("arrival_budget", 0.0)
        or params.get("architecture") != "cohort"
        or params.get("allocation") != "refill"
    ):
        raise ValueError("Checkpoint is not the selected cohort/refill architecture")
