# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TorchRL distribution adapter for the inventory policy's gated routes."""

import torch
from tensordict.nn import TensorDictModule
from torch import Tensor
from torch.distributions import Bernoulli, Distribution, Normal
from torchrl.modules import ProbabilisticActor

from common.gated_mlp_policy.distribution import effective_gate_logits, sample_routes
from common.gated_mlp_policy.model import GatedActorCritic


class GatedRoutes(Distribution):
    """Joint per-SKU action over gates and active pre-sigmoid quantities.

    The action retains latents so likelihoods never invert rounded shipments.
    Closed and ineligible routes have a zero latent atom. PPO operates on this
    latent action; the fixed quantity decoder's Jacobian cancels in its ratio.
    Gate-only entropy regularization is applied separately from PPO's loss.
    """

    arg_constraints = {}

    def __init__(
        self, gate_logits: Tensor, quantity_loc: Tensor, *, model: GatedActorCritic
    ) -> None:
        self.gate_logits = gate_logits
        self.quantity_loc = quantity_loc
        self.model = model
        self.gates = Bernoulli(
            logits=effective_gate_logits(
                gate_logits, model.supported_mask, model.exploration_floor
            ),
            validate_args=False,
        )
        # Normal otherwise turns a Python scale into a synchronous CPU->CUDA copy.
        self.quantities = Normal(
            quantity_loc,
            quantity_loc.new_full((), model.quantity_std),
            validate_args=False,
        )
        super().__init__(
            batch_shape=gate_logits.shape[:-1],
            event_shape=torch.Size((2, gate_logits.shape[-1])),
            validate_args=False,
        )

    def _sample(self, sample_shape: torch.Size, deterministic: bool) -> Tensor:
        shape = sample_shape + self.gate_logits.shape
        gates, latents = sample_routes(
            self.gate_logits.expand(shape),
            self.quantity_loc.expand(shape),
            eligible=self.model.eligible_mask,
            supported=self.model.supported_mask,
            quantity_std=self.model.quantity_std,
            exploration_floor=self.model.exploration_floor,
            deterministic=deterministic,
        )
        return torch.stack((gates, latents * gates), dim=-2)

    @torch.no_grad()
    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        return self._sample(sample_shape, False)

    @property
    def mode(self) -> Tensor:
        return self._sample(torch.Size(), True)

    @property
    def deterministic_sample(self) -> Tensor:
        return self.mode

    def log_prob(self, action: Tensor) -> Tensor:
        gates, latents = action.unbind(-2)
        terms = self.gates.log_prob(gates) + gates * self.quantities.log_prob(latents)
        return terms.masked_fill(~self.model.eligible_mask, 0).sum(-1)

    def gate_entropy(self) -> Tensor:
        return self.gates.entropy().masked_fill(~self.model.eligible_mask, 0).sum(-1)


def distribution_actor(model: GatedActorCritic) -> ProbabilisticActor:
    """Reuse a DDP forward's outputs rather than invoking the model twice."""
    parameters = TensorDictModule(
        lambda gate_logits, quantity_loc: (gate_logits, quantity_loc),
        in_keys=["gate_logits", "quantity_loc"],
        out_keys=["gate_logits", "quantity_loc"],
    )
    return ProbabilisticActor(
        parameters,
        in_keys=["gate_logits", "quantity_loc"],
        out_keys=["route_sample"],
        distribution_class=GatedRoutes,
        distribution_kwargs={"model": model},
        return_log_prob=True,
        log_prob_key="log_prob",
    )
