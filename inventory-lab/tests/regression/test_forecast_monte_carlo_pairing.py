"""Common-random-number regression for policy-input treatments."""

from __future__ import annotations

import torch

from inventory_lab.config import EvaluationProtocol, RuntimeConfig, load_scenario_components
from inventory_lab.evaluation import run_scenario_evaluation
from inventory_lab.policies import DynamicSSPolicy
from inventory_lab.sim import ForecastMoments, PolicyInputs, SimState
from inventory_lab.sim.policy_inputs import configured_policy_inputs


def test_treatments_share_actual_random_streams_but_change_actions() -> None:
    components = load_scenario_components("baseline", device="cpu")
    policy = DynamicSSPolicy(components.graph)
    protocol = EvaluationProtocol(
        num_episodes=2,
        episode_seeds=[123, 456],
        metrics=["total_cost", "fill_rate"],
    )

    class Provider:
        def __init__(self, days: float) -> None:
            self.days = days

        def resolve(self, state: SimState) -> PolicyInputs:
            configured = configured_policy_inputs(
                state,
                components.demand_sampler,
                components.lead_time_module,
                components.cost_module,
            )
            return PolicyInputs(
                configured.demand_forecast,
                ForecastMoments(
                    torch.full_like(configured.lead_time_forecast.mu, self.days),
                    torch.zeros_like(configured.lead_time_forecast.sigma),
                ),
                configured.costs,
            )

    def run(days: float):
        return run_scenario_evaluation(
            scenario_components=components,
            policy=policy,
            runtime=RuntimeConfig(device="cpu", num_envs=2),
            evaluation_protocol=protocol,
            horizon=3,
            store_trajectories=True,
            policy_input_provider=Provider(days),
            action_metric_mask=policy.active_action_mask,
        )

    short, long = run(1.0), run(8.0)
    assert [row["rollout_seed"] for row in short.episode_records] == [123.0, 456.0]
    for left, right in zip(short.rollout_results, long.rollout_results, strict=True):
        assert left.trajectories is not None and right.trajectories is not None
        torch.testing.assert_close(left.trajectories["demand"], right.trajectories["demand"])
        torch.testing.assert_close(
            left.trajectories["lead_times"], right.trajectories["lead_times"]
        )
    assert any(
        not torch.equal(left.trajectories["actions"], right.trajectories["actions"])
        for left, right in zip(short.rollout_results, long.rollout_results, strict=True)
        if left.trajectories is not None and right.trajectories is not None
    )
