"""Policy-input provider and action-metric coverage through Monte Carlo."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch

from inventory_lab.config import EvaluationConfig, SimulatorConfig, load_experiment
from inventory_lab.envs import load_experiment_components
from inventory_lab.evaluation.monte_carlo import run_monte_carlo_evaluation
from inventory_lab.sim import ForecastMoments, PolicyInputs, SimState
from inventory_lab.sim.policy_inputs import configured_policy_inputs

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def _components(horizon: int = 1):
    config = load_experiment(CONFIGS / "experiments" / "baseline_experiment.yaml")
    simulator = SimulatorConfig(
        **{
            **config.simulator.model_dump(),
            "device": "cpu",
            "device_source": None,
            "num_envs": 1,
            "episode_horizon": horizon,
        }
    )
    evaluation = EvaluationConfig(
        **{
            **config.evaluation.model_dump(),
            "num_episodes": 1,
            "seeds": [123],
            "warmup_steps": 0,
            "measurement_steps": horizon,
        }
    )
    return load_experiment_components(
        config.model_copy(update={"simulator": simulator, "evaluation": evaluation})
    )


def _zero_policy(num_actions: int):
    def policy(state: SimState):
        return torch.zeros(state.inventory.shape[0], num_actions)

    return policy


def test_public_signature_exposes_provider_and_keyword_mask() -> None:
    signature = inspect.signature(run_monte_carlo_evaluation)
    assert list(signature.parameters) == [
        "experiment_config",
        "policy",
        "store_trajectories",
        "graph",
        "device",
        "num_envs_override",
        "dist_info",
        "retain_rollout_results",
        "include_node_sku_records",
        "policy_input_provider",
        "action_metric_mask",
    ]
    assert signature.parameters["policy_input_provider"].default is None
    assert (
        signature.parameters["action_metric_mask"].kind
        is inspect.Parameter.KEYWORD_ONLY
    )


def test_provider_is_forwarded_and_named_provenance_is_unconditional() -> None:
    components = _components()

    class Provider:
        calls = 0

        def resolve(self, state: SimState) -> PolicyInputs:
            self.calls += 1
            configured = configured_policy_inputs(
                state,
                components.demand_sampler,
                components.lead_time_module,
                components.cost_module,
            )
            return PolicyInputs(
                configured.demand_forecast,
                ForecastMoments(
                    configured.lead_time_forecast.mu * 2,
                    configured.lead_time_forecast.sigma,
                ),
                configured.costs,
            )

    provider = Provider()
    result = run_monte_carlo_evaluation(
        components.experiment,
        _zero_policy(components.graph.num_actions),
        graph=components.graph,
        device=components.device,
        include_node_sku_records=False,
        policy_input_provider=provider,
    )
    assert provider.calls == 1
    record = result.episode_records[0]
    assert record["randomness_contract_version"] == 3
    assert record["randomness_scope"] == "rollout_group"
    assert result.metadata["randomness_contract_version"] == 3


def test_action_metric_mask_changes_only_metric_scope() -> None:
    components = _components(horizon=2)
    mask = torch.zeros(components.graph.num_actions, dtype=torch.bool)
    mask[0] = True

    def request_all(state: SimState):
        return torch.full(
            (state.inventory.shape[0], components.graph.num_actions),
            10.0,
        )

    result = run_monte_carlo_evaluation(
        components.experiment,
        request_all,
        graph=components.graph,
        device=components.device,
        include_node_sku_records=False,
        action_metric_mask=mask,
    )
    assert result.metadata["action_metric_scope"] == "explicit"
    assert result.metadata["action_metric_count"] == 1
    assert result.metadata["action_metric_indices"] == [0]


@pytest.mark.parametrize(
    "mask",
    [
        torch.ones(1),
        torch.ones(2, dtype=torch.bool),
        torch.ones(1, dtype=torch.bool, device="meta"),
    ],
)
def test_invalid_action_mask_fails(mask: torch.Tensor) -> None:
    components = _components()
    with pytest.raises(ValueError, match=r"Boolean with shape|simulator device"):
        run_monte_carlo_evaluation(
            components.experiment,
            _zero_policy(components.graph.num_actions),
            graph=components.graph,
            device=components.device,
            action_metric_mask=mask,
        )
