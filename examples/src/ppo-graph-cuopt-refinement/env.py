# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TorchRL adapter around native Inventory Lab transitions; no simulator equations."""

import json
from pathlib import Path

import torch
from allocator import Allocator
from inventory_lab.sim.buffers import StepBuffers
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.randomness import make_named_generator
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step
from tensordict import TensorDict
from torchrl.data import Bounded, Categorical, Composite, Unbounded
from torchrl.envs import EnvBase


class ControlEnv(EnvBase):
    """Native transition adapter with continuing-task time-limit bootstrap."""

    def __init__(self, c, params, specs, output, batch=32, training_gamma=0.99):
        """Initialize the selected policy tensors and static graph mappings."""
        super().__init__(device=c.graph.device, batch_size=[batch])
        self.c = c
        self.g = c.graph
        self.b = batch
        self.native_days = 0
        self.training_gamma = training_gamma
        self.decoder = Allocator(self.g, params)
        self.seed_specs = specs
        self.episode = 0
        self.output = Path(output)
        self.observation_spec = Composite(
            observation=Unbounded(
                shape=(batch, self.decoder.observation_dim), device=self.device
            ),
            native_cost=Unbounded(shape=(batch, 1), device=self.device),
            elapsed_days=Unbounded(shape=(batch, 1), device=self.device),
            shape=(batch,),
            device=self.device,
        )
        self.action_spec = Bounded(
            -1.0, 1.0, shape=(batch, self.decoder.action_dim), device=self.device
        )
        self.reward_spec = Unbounded(shape=(batch, 1), device=self.device)
        self.done_spec = Composite(
            **{
                k: Categorical(
                    2, shape=(batch, 1), dtype=torch.bool, device=self.device
                )
                for k in ["done", "terminated", "truncated"]
            },
            shape=(batch,),
            device=self.device,
        )

    def _set_seed(self, seed):
        """Return the requested seed; episode streams are supplied explicitly."""
        return seed

    def _resolve(self):
        """Resolve simulator-owned demand, lead-time and cost inputs."""
        resolve_policy_inputs(
            self.st,
            self.g,
            self.c.demand_sampler,
            self.c.lead_time_module,
            self.c.cost_module,
        )

    def _obs(self, reward=None):
        """Retain the actual next observation and mark administrative truncation."""
        done = self.st.done[:, None]
        self._resolve()
        d = dict(
            observation=self.decoder.features(self.st),
            native_cost=self.st.costs.sum(-1, keepdim=True),
            done=done.clone(),
            terminated=torch.zeros_like(done),
            truncated=done.clone(),
            elapsed_days=torch.zeros(self.b, 1, device=self.device),
        )
        if reward is not None:
            d["reward"] = reward
        return TensorDict(d, batch_size=[self.b], device=self.device)

    def _reset(self, td=None, **kwargs):
        """Start a fresh native episode using the next declared seed and cutoff."""
        spec = self.seed_specs[self.episode]
        self.episode += 1
        interval = self.decoder.parameters.get("control_interval", 1)
        self.horizon = (int(spec["cutoff_days"]) + interval - 1) // interval * interval
        with (self.output / "consumed-seeds.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    dict(
                        episode=self.episode,
                        spec=spec,
                        actual_batch=self.b,
                        actual_horizon=self.horizon,
                    )
                )
                + "\n"
            )
        self.st = SimState.zeros(
            self.b,
            self.g,
            self.c.lead_time_module.L_max,
            self.device,
            initial_inventory_template=self.c.initial_inventory_template,
        )
        self.buffers = StepBuffers.create(
            self.b, self.g, self.c.lead_time_module.L_max, self.device
        )
        self.dr = make_named_generator(spec["group_seed"], "demand", self.device)
        self.lr = make_named_generator(
            spec["group_seed"], "actual_lead_time", self.device
        )
        self.decoder.reset()
        return self._obs()

    def _step(self, td):
        """Apply daily controls and charge every native cost before bootstrap."""
        days = self.decoder.parameters.get("control_interval", 1)
        reward = torch.zeros(self.b, 1, device=self.device)
        cost_sum = torch.zeros_like(reward)
        center = self.decoder.parameters.get("reward_center", 60000.0)
        for j in range(days):
            self._resolve()
            with torch.no_grad():
                a = self.decoder(self.st, td["action"])
            lt = self.c.lead_time_module.sample(
                self.b, generator=self.lr, out=self.buffers.lead_time_noise
            )
            dem = self.c.demand_sampler.sample(
                self.b, generator=self.dr, out=self.buffers.demand_noise
            )
            step(
                state=self.st,
                actions=a,
                graph=self.g,
                demand_sampler=self.c.demand_sampler,
                lead_time_module=self.c.lead_time_module,
                episode_length=self.horizon,
                cost_module=self.c.cost_module,
                demand_override=dem,
                lead_time_override=lt,
                buffers=self.buffers,
            )
            cost = self.st.costs.sum(-1, keepdim=True)
            cost_sum += cost
            reward += self.training_gamma**j * (center - cost) / 20000
        self.native_days += days
        out = self._obs(reward)
        out["native_cost"] = cost_sum / days
        out["elapsed_days"] = torch.full((self.b, 1), float(days), device=self.device)
        return out
