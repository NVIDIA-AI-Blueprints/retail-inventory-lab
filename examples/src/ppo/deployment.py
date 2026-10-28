# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen PPO action rules with independent, reproducible action random streams."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Literal

import torch
from inventory_lab.sim import SimState
from inventory_lab.sim.randomness import derive_rollout_group_seed
from torch import Tensor

from common.gated_mlp_policy.distribution import effective_gate_logits
from common.gated_mlp_policy.model import GatedActorCritic

DeploymentMode = Literal[
    "deterministic", "gates", "full", "upstream_gates", "upstream_threshold"
]
DEPLOYMENT_MODES = (
    "deterministic",
    "gates",
    "full",
    "upstream_gates",
    "upstream_threshold",
)


class DeploymentPolicy:
    """Decode a frozen actor without consuming the simulator or global RNG.

    Stochastic modes require ``reset_group`` before each native rollout group.
    Deterministic modes can be called directly; evaluators may still reset them.
    Group labels and their order determine separate gate and quantity streams;
    action mode is deliberately absent from seed derivation so related modes
    use matching random draws. Deterministic quantities use the actor's latent
    location, as the existing callback does, rather than a logistic-normal mean.
    """

    def __init__(
        self,
        model: GatedActorCritic,
        mode: DeploymentMode,
        action_seed: int,
        *,
        upstream_threshold: float = 0.5,
    ) -> None:
        """Keep the loaded model on its current device and validate the rule."""
        if mode not in DEPLOYMENT_MODES:
            raise ValueError(f"Unknown deployment mode: {mode!r}")
        if (
            not isinstance(action_seed, int)
            or isinstance(action_seed, bool)
            or not 0 <= action_seed < (1 << 63)
        ):
            raise ValueError("action_seed must be an integer in [0, 2**63)")
        if not math.isfinite(upstream_threshold) or not 0 < upstream_threshold < 1:
            raise ValueError("upstream_threshold must be finite and strictly in (0, 1)")
        self.model = model.eval()
        self.mode = mode
        self.action_seed = action_seed
        self.upstream_threshold = float(upstream_threshold)
        self._upstream_logit_threshold = math.log(upstream_threshold) - math.log1p(
            -upstream_threshold
        )
        self._device = model.bounds.device
        self._batch_size: int | None = None
        self._gate_generator: torch.Generator | None = None
        self._quantity_generator: torch.Generator | None = None
        graph = model.graph_contract
        supplier_edges = graph["supplier_mask"][graph["edge_src"]].to(self._device)
        self._upstream_mask = (
            supplier_edges & model.supported_mask & model.eligible_mask
        )

    def reset_group(self, labels: list[int]) -> None:
        """Reset streams for one ordered, nonempty native episode group."""
        group_seed = derive_rollout_group_seed(labels, len(labels))
        if any(label < -(1 << 63) or label >= (1 << 63) for label in labels):
            raise ValueError("Episode labels must fit the signed 64-bit domain")
        generators = []
        for stream in ("gates", "quantities"):
            payload = json.dumps(
                {
                    "namespace": "ppo-deployment-v1",
                    "action_seed": self.action_seed,
                    "rollout_group_seed": group_seed,
                    "stream": stream,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            digest = hashlib.sha256(payload).digest()
            seed = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
            generators.append(torch.Generator(device=self._device).manual_seed(seed))
        self._gate_generator, self._quantity_generator = generators
        self._batch_size = len(labels)

    @torch.no_grad()
    def __call__(self, state: SimState) -> Tensor:
        """Return native flat actions, requiring initialized RNGs when sampling."""
        if self._batch_size is None and self.mode not in (
            "deterministic",
            "upstream_threshold",
        ):
            raise RuntimeError("Call reset_group(labels) before evaluating the policy")
        if (
            self._batch_size is not None
            and state.inventory.shape[0] != self._batch_size
        ):
            raise ValueError("State batch size differs from the active episode group")
        if self.model.bounds.device != self._device:
            raise ValueError("Construct DeploymentPolicy after placing the model")
        features = self.model.features_from_state(state)
        logits, quantity_loc, _ = self.model(features)
        effective = effective_gate_logits(
            logits, self.model.supported_mask, self.model.exploration_floor
        )
        gates = (effective >= 0).to(quantity_loc.dtype)
        if self.mode == "upstream_threshold":
            upstream_gates = (effective >= self._upstream_logit_threshold).to(
                quantity_loc.dtype
            )
            gates = torch.where(self._upstream_mask, upstream_gates, gates)
        elif self.mode in ("gates", "full", "upstream_gates"):
            sampled_gates = torch.bernoulli(
                effective.sigmoid(), generator=self._gate_generator
            )
            gates = (
                torch.where(self._upstream_mask, sampled_gates, gates)
                if self.mode == "upstream_gates"
                else sampled_gates
            )
        latents = quantity_loc
        if self.mode == "full":
            noise = torch.randn(
                quantity_loc.shape,
                dtype=quantity_loc.dtype,
                device=quantity_loc.device,
                generator=self._quantity_generator,
            )
            latents = quantity_loc + self.model.quantity_std * noise
        return self.model.decode(gates * self.model.eligible_mask, latents)
