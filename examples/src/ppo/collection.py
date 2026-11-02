# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small caller of native transitions for teacher collection and PPO."""

from __future__ import annotations

from dataclasses import fields
from typing import Any

import torch
from inventory_lab.config.scenario import ScenarioComponents
from inventory_lab.sim import SimState, StepBuffers, step
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.randomness import derive_rollout_group_seed, make_named_generator
from torch import Tensor


class NativeSimulator:
    """A batched caller of public native transitions, without automatic reset."""

    def __init__(
        self,
        components: ScenarioComponents,
        num_envs: int,
        horizon: int,
        seed_labels: list[int],
    ) -> None:
        if num_envs <= 0 or horizon <= 0:
            raise ValueError("num_envs and horizon must be positive")
        self.components = components
        self.num_envs = num_envs
        self.horizon = horizon
        self.device = torch.device(components.device)
        self.state = SimState.zeros(
            num_envs,
            components.graph,
            components.lead_time_module.L_max,
            self.device,
            initial_inventory_template=components.initial_inventory_template,
        )
        self.buffers = StepBuffers.create(
            num_envs, components.graph, components.lead_time_module.L_max, self.device
        )
        self.reset_mask = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        self.period = 0
        self.reset(seed_labels)

    def _resolve_inputs(self) -> None:
        components = self.components
        resolve_policy_inputs(
            self.state,
            components.graph,
            components.demand_sampler,
            components.lead_time_module,
            components.cost_module,
        )

    def reset(self, seed_labels: list[int]) -> None:
        if len(seed_labels) != self.num_envs:
            raise ValueError("A reset requires exactly one label per environment")
        self.state.reset(self.reset_mask)
        self.seed_labels = list(seed_labels)
        group_seed = derive_rollout_group_seed(self.seed_labels, self.num_envs)
        self.demand_generator = make_named_generator(group_seed, "demand", self.device)
        self.lead_time_generator = make_named_generator(
            group_seed, "actual_lead_time", self.device
        )
        self.period = 0
        self._resolve_inputs()

    @torch.no_grad()
    def step(self, actions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return native negative per-SKU cost, reset flags and total reward.

        The final state remains available until the caller explicitly resets.
        Quantities are already decoded; native feasibility owns acceptance.
        """
        if self.period >= self.horizon:
            raise RuntimeError("Read the final observation, then reset before stepping")
        components = self.components
        if actions.shape != (self.num_envs, components.graph.num_actions):
            raise ValueError("Actions do not match the native eligible-action contract")
        torch._assert_async(
            torch.isfinite(actions).all(), "Nonfinite requested actions"
        )
        torch._assert_async((actions >= 0).all(), "Negative requested actions")
        demand = components.demand_sampler.sample(
            self.num_envs,
            generator=self.demand_generator,
            out=self.buffers.demand_noise,
        )
        lead_times = components.lead_time_module.sample(
            self.num_envs, generator=self.lead_time_generator
        )
        result = step(
            state=self.state,
            actions=actions,
            graph=components.graph,
            demand_sampler=components.demand_sampler,
            lead_time_module=components.lead_time_module,
            episode_length=self.horizon,
            cost_module=components.cost_module,
            demand_override=demand,
            lead_time_override=lead_times,
            compute_detailed_costs=True,
            buffers=self.buffers,
        )
        if not isinstance(result, tuple):
            raise RuntimeError(
                "Native detailed cost API did not return its cost tensor"
            )
        total_reward, detailed_costs = result
        sku_reward = -detailed_costs.sum(dim=(1, 3))
        self.period += 1
        # Refresh the next actionable snapshot even at an administrative cutoff.
        self._resolve_inputs()
        return sku_reward, self.state.done.clone(), total_reward

    def state_dict(self) -> dict[str, Any]:
        """Training state only; policy-visible snapshots are rebuilt on reload."""
        tensors = {
            field.name: getattr(self.state, field.name).detach().clone()
            for field in fields(self.state)
            if isinstance(getattr(self.state, field.name), Tensor)
        }
        return {
            "tensors": tensors,
            "period": self.period,
            "seed_labels": self.seed_labels,
            "demand_rng": self.demand_generator.get_state(),
            "lead_time_rng": self.lead_time_generator.get_state(),
        }
