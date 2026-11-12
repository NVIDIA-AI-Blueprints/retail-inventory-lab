# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Policy-input and action-metric coverage through scenario evaluation."""

from __future__ import annotations

import pytest
import torch

from inventory_lab.config import EvaluationProtocol, RuntimeConfig
from inventory_lab.evaluation import run_scenario_evaluation
from inventory_lab.sim import PolicyInputs, SimState
from inventory_lab.sim.policy_inputs import configured_policy_inputs
from tests.scenario_fixtures import load_test_scenario_components


def test_provider_is_forwarded_and_action_mask_is_validated() -> None:
    components = load_test_scenario_components("baseline", device="cpu")
    protocol = EvaluationProtocol(
        num_episodes=1, episode_seeds=[123], metrics=["total_cost"]
    )

    class Provider:
        calls = 0

        def resolve(self, state: SimState) -> PolicyInputs:
            self.calls += 1
            return configured_policy_inputs(
                state,
                components.demand_sampler,
                components.lead_time_module,
                components.cost_module,
            )

    provider = Provider()
    result = run_scenario_evaluation(
        scenario_components=components,
        policy=lambda state: torch.zeros(1, components.graph.num_actions),
        runtime=RuntimeConfig(device="cpu", num_envs=1),
        evaluation_protocol=protocol,
        horizon=1,
        include_node_sku_records=False,
        policy_input_provider=provider,
    )
    assert provider.calls == 1
    assert result.episode_records[0]["randomness_scope"] == "fixed_execution_topology"

    with pytest.raises(ValueError, match="Boolean with shape"):
        run_scenario_evaluation(
            scenario_components=components,
            policy=lambda state: torch.zeros(1, components.graph.num_actions),
            runtime=RuntimeConfig(device="cpu", num_envs=1),
            evaluation_protocol=protocol,
            horizon=1,
            action_metric_mask=torch.ones(components.graph.num_actions),
        )
