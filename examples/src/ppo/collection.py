# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-SKU native transition adapter and TorchRL rollout collection."""

from __future__ import annotations

from dataclasses import fields
from typing import Any

import torch
from actor import distribution_actor
from inventory_lab.config.scenario import ScenarioComponents
from inventory_lab.sim import SimState, StepBuffers, step
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.randomness import derive_rollout_group_seed, make_named_generator
from tensordict import TensorDict, TensorDictBase
from tensordict.nn import TensorDictModule, TensorDictSequential
from torch import Tensor
from torchrl.collectors import Collector
from torchrl.data import Binary, Bounded, Composite, Unbounded
from torchrl.envs import EnvBase

from common.gated_mlp_policy.model import GatedActorCritic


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


class SKUTrainingEnv(EnvBase):
    """Expose native SKU costs and final observations before TorchRL resets.

    The general Inventory Lab adapter provides scalar rewards and autoresets.
    This policy-specific view needs detailed SKU rewards and explicit cutoffs;
    the native simulator still owns every physical transition and cost.
    """

    def __init__(
        self,
        simulator: NativeSimulator,
        model: GatedActorCritic,
        reward_scale: float,
        *,
        seed_start: int,
        rank: int,
        global_num_envs: int,
    ) -> None:
        super().__init__(device=simulator.device, batch_size=[simulator.num_envs])
        self.simulator = simulator
        self.model = model
        self.reward_scale = reward_scale
        self.seed_start = seed_start
        self.rank = rank
        self.global_num_envs = global_num_envs
        self.next_cycle = 1
        self._initialized = False
        batch, skus = simulator.num_envs, model.bounds.shape[0]
        feature_dim = model.encoder.feature_dim

        def continuous(*shape: int) -> Unbounded:
            return Unbounded(shape=shape, device=self.device, dtype=torch.float32)

        self.observation_spec = Composite(
            features=continuous(batch, skus, feature_dim),
            next_values=continuous(batch, skus),
            native_reward=continuous(batch),
            native_cost_components=continuous(batch, 5),
            demand_units=continuous(batch),
            lost_units=continuous(batch),
            reward_reconciliation=continuous(batch),
            shape=self.batch_size,
            device=self.device,
        )
        self.action_spec = Bounded(
            low=0.0,
            high=model.encoder.routes_to_flat(model.bounds).expand(batch, -1),
            device=self.device,
        )
        self.reward_spec = continuous(batch, skus)
        self.done_spec = Composite(
            {
                name: Binary(shape=(batch, 1), dtype=torch.bool, device=self.device)
                for name in ("done", "terminated", "truncated")
            },
            shape=self.batch_size,
            device=self.device,
        )

    def _reset(self, tensordict: TensorDictBase | None = None) -> TensorDict:
        reset = True
        if tensordict is not None and "_reset" in tensordict:
            # Explicit resets are episode-boundary operations. This recipe uses
            # one clock and RNG stream per batch, so partial resets are invalid.
            mask = tensordict["_reset"]
            reset = bool(mask.any())
            if reset and not bool(mask.all()):
                raise ValueError(
                    "SKUTrainingEnv requires synchronized full-batch resets"
                )
        if self._initialized and reset:
            start = (
                self.seed_start
                + self.next_cycle * self.global_num_envs
                + self.rank * self.simulator.num_envs
            )
            self.simulator.reset(list(range(start, start + self.simulator.num_envs)))
            self.next_cycle += 1
        self._initialized = True
        data = self.observation_spec.zero()
        data["features"] = self.model.features_from_state(self.simulator.state)
        data.update(self.done_spec.zero())
        return data

    def maybe_reset(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Use the batch's known cutoff instead of a Python test of CUDA done flags."""
        cutoff = self.simulator.period == self.simulator.horizon
        torch._assert_async(
            (tensordict["done"] == cutoff).all(),
            "Native done flags disagree with the synchronized training cutoff",
        )
        if cutoff:
            return self.reset(tensordict)
        return tensordict

    @torch.no_grad()
    def _step(self, tensordict: TensorDictBase) -> TensorDict:
        sku_reward, done, native_reward = self.simulator.step(tensordict["action"])
        state = self.simulator.state
        features = self.model.features_from_state(state)
        return TensorDict(
            {
                "features": features,
                "next_values": self.model.value(features),
                "reward": sku_reward / self.reward_scale,
                "native_reward": native_reward.clone(),
                "native_cost_components": state.costs.clone(),
                "demand_units": state.demand.sum(dim=(1, 2)),
                "lost_units": state.lost_sales.sum(dim=(1, 2)),
                "reward_reconciliation": (sku_reward.sum(-1) - native_reward).abs(),
                "done": done.unsqueeze(-1),
                "terminated": torch.zeros_like(done).unsqueeze(-1),
                "truncated": done.unsqueeze(-1),
            },
            batch_size=self.batch_size,
        )

    def _set_seed(self, seed: int | None) -> int | None:
        if seed is not None:
            self.seed_start = seed
            start = seed + self.rank * self.simulator.num_envs
            self.simulator.reset(list(range(start, start + self.simulator.num_envs)))
            self.next_cycle = 1
            self._initialized = False
        return seed


def make_collector(
    model: GatedActorCritic,
    simulator: NativeSimulator,
    length: int,
    reward_scale: float,
    *,
    seed_start: int,
    rank: int,
    global_num_envs: int,
) -> Collector:
    """Keep a single collector alive across optimizer updates and rollouts."""
    env = SKUTrainingEnv(
        simulator,
        model,
        reward_scale,
        seed_start=seed_start,
        rank=rank,
        global_num_envs=global_num_envs,
    )

    def decode(route_sample: Tensor) -> Tensor:
        return model.decode(*route_sample.unbind(-2))

    policy = TensorDictSequential(
        TensorDictModule(
            model,
            in_keys=["features"],
            out_keys=["gate_logits", "quantity_loc", "values"],
        ),
        distribution_actor(model),
        TensorDictModule(decode, in_keys=["route_sample"], out_keys=["action"]),
    )
    return Collector(
        env,
        policy,
        frames_per_batch=length * simulator.num_envs,
        total_frames=-1,
        device=simulator.device,
        reset_at_each_iter=False,
        trust_policy=True,
        track_traj_ids=False,
        auto_register_policy_transforms=False,
    )


@torch.no_grad()
def collect_rollout(
    model: GatedActorCritic, collector: Collector
) -> tuple[dict[str, Tensor], int]:
    """Read a TorchRL batch and summarize native diagnostics on the device."""
    model.eval()
    data = collector.next().transpose(0, 1)  # [time, environment]
    following = data["next"]
    result = {
        name: data[name] for name in ("features", "route_sample", "log_prob", "values")
    }
    result.update(
        next_values=following["next_values"],
        rewards=following["reward"],
        resets=following["done"].squeeze(-1),
        native_cost_components=following["native_cost_components"].sum(dim=(0, 1)),
        demand_units=following["demand_units"].sum(),
        lost_units=following["lost_units"].sum(),
        reward_reconciliation_max_abs=following["reward_reconciliation"].max(),
        reward_reconciliation_max_rel=(
            following["reward_reconciliation"]
            / following["native_reward"].abs().clamp_min(1)
        ).max(),
    )
    return result, collector.env.next_cycle
