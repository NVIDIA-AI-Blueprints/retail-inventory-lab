# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real Collector regression for advancing and replaying simulator RNG streams."""

from __future__ import annotations

import pytest
import torch
from torchrl.collectors import Collector

from inventory_lab.config import ActionConfig, ObservationConstructionConfig, RuntimeConfig
from inventory_lab.envs import make_scenario_torchrl_env


def _collector_sequence(device: str, seed: int, *, reseed: str | None = None):
    env = make_scenario_torchrl_env(
        scenario="constrained_economic_sku_classes",
        runtime=RuntimeConfig(device=device, num_envs=2),
        horizon=4,
        base_seed=seed,
        observation=ObservationConstructionConfig(time_scale_steps=4),
        action_decoder=ActionConfig(method="clamp", scale=1.0, round_to_int=False),
        include_kpis=True,
    )

    def zero_action(td):
        return td.set("action", torch.zeros(2, env.num_actions, device=device))

    # Consume draws before explicitly restarting the same stream. The collector
    # must retain this new position across all subsequent ordinary resets.
    if reseed is not None:
        env.rollout(8, policy=zero_action, break_when_any_done=False)
        if reseed == "set_seed":
            env.set_seed(seed)
        else:
            from tensordict import TensorDict

            env.reset(TensorDict({"seed": torch.full((2,), seed, device=device)}, batch_size=[2]))

    collector = Collector(
        env,
        zero_action,
        frames_per_batch=8,
        total_frames=24,
        device=device,
        storing_device=device,
        policy_device=device,
        env_device=device,
        split_trajs=False,
        use_buffers=False,
    )
    try:
        batches = [batch.clone() for batch in collector]
        assert len(batches) == 3
        return torch.cat(batches, dim=1)
    finally:
        collector.shutdown()


@pytest.mark.parametrize("reseed", ["set_seed", "tensordict"])
def test_collector_episode_stream_lifecycle(device: str, reseed: str) -> None:
    first = _collector_sequence(device, 7)
    next_steps = first["next"]
    demand = next_steps["kpi_cumulative_demand_by_node_sku"][:, 3::4]
    costs = next_steps["kpi_total_cost"][:, 3::4]
    assert demand.device == torch.device(device)
    assert demand.shape[:2] == (2, 3)
    assert (demand[:, 1:] != demand[:, :-1]).flatten(2).any(-1).all(), (
        f"Repeated terminal demand; episode costs: {costs.tolist()}"
    )

    expected_done = torch.zeros(2, 12, 1, dtype=torch.bool, device=device)
    expected_done[:, 3::4] = True
    for key in ("done", "terminated", "kpi_done"):
        torch.testing.assert_close(next_steps[key], expected_done)
    assert not next_steps["truncated"].any()
    torch.testing.assert_close(next_steps["reward"], next_steps["raw_reward"])
    torch.testing.assert_close(
        costs, -next_steps["raw_reward"].reshape(2, 3, 4).sum(-1),
    )
    torch.testing.assert_close(costs, next_steps["kpi_cost_by_component"][:, 3::4].sum(-1))
    # Same-step autoreset exposes a fresh initial observation even though
    # terminal diagnostics still describe the completed episode.
    initial = first["observation"][:, :1]
    torch.testing.assert_close(next_steps["observation"][:, 3::4], initial.expand(-1, 3, -1))

    for replay in (
        _collector_sequence(device, 7),
        _collector_sequence(device, 7, reseed=reseed),
    ):
        for key in next_steps.keys():  # noqa: SIM118 - TensorDict iterates rows.
            torch.testing.assert_close(next_steps[key], replay["next"][key], rtol=0, atol=0)
    different = _collector_sequence(device, 8)["next", "kpi_cumulative_demand_by_node_sku"][:, 3::4]
    assert (demand != different).flatten(1).any(-1).all()
