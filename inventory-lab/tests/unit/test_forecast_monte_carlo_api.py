"""Generic forecast-provider and action-metric coverage through Monte Carlo."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from inventory_lab.config import EvaluationConfig, SimulatorConfig, load_experiment
from inventory_lab.distributed import DistInfo
from inventory_lab.envs import ExperimentComponents, load_experiment_components
from inventory_lab.evaluation import monte_carlo
from inventory_lab.evaluation.monte_carlo import (
    MonteCarloResult,
    run_monte_carlo_evaluation,
)
from inventory_lab.sim.state import SimState

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"


def _small_ts1_config(*, horizon: int = 1):
    config = load_experiment(CONFIGS_DIR / "experiments" / "ts1_experiment.yaml")
    simulator = SimulatorConfig(
        **{
            **config.simulator.model_dump(),
            "device": "cpu",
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
    return config.model_copy(
        update={"simulator": simulator, "evaluation": evaluation}
    )


@pytest.fixture(scope="module")
def components() -> ExperimentComponents:
    return load_experiment_components(_small_ts1_config())


class ConstantForecaster:
    """Test-only deterministic forecast provider."""

    def __init__(self, days: float = 1.0) -> None:
        self.days = days
        self.calls = 0

    def forecast(self, state: SimState) -> Tensor:
        self.calls += 1
        return torch.full(
            (state.inventory.shape[0], state.pipeline.shape[1]),
            self.days,
            dtype=torch.float32,
            device=state.inventory.device,
        )


def _zero_policy(num_actions: int):
    def policy(state: SimState) -> Tensor:
        return torch.zeros(
            state.inventory.shape[0],
            num_actions,
            dtype=torch.float32,
            device=state.inventory.device,
        )

    return policy


def _run_with_components(
    components: ExperimentComponents,
    *,
    policy: Any | None = None,
    action_metric_mask: Tensor | None = None,
    lead_time_forecaster: Any | None = None,
    store_trajectories: bool = False,
) -> MonteCarloResult:
    return run_monte_carlo_evaluation(
        components.experiment,
        policy or _zero_policy(components.graph.num_actions),
        store_trajectories=store_trajectories,
        graph=components.graph,
        device=components.device,
        include_node_sku_records=False,
        lead_time_forecaster=lead_time_forecaster,
        action_metric_mask=action_metric_mask,
    )


def test_public_signature_preserves_existing_parameters_and_adds_keyword_mask() -> None:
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
        "lead_time_forecaster",
        "action_metric_mask",
    ]
    expected_defaults = {
        "experiment_config": inspect.Parameter.empty,
        "policy": inspect.Parameter.empty,
        "store_trajectories": False,
        "graph": None,
        "device": None,
        "num_envs_override": None,
        "dist_info": None,
        "retain_rollout_results": True,
        "include_node_sku_records": True,
        "lead_time_forecaster": None,
    }
    for name, default in expected_defaults.items():
        parameter = signature.parameters[name]
        assert parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert parameter.default is default
    mask_parameter = signature.parameters["action_metric_mask"]
    assert mask_parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert mask_parameter.default is None


@pytest.mark.parametrize("explicit", [False, True])
def test_plain_callable_policy_runs_with_and_without_explicit_mask(
    components: ExperimentComponents,
    explicit: bool,
) -> None:
    forecaster = ConstantForecaster()
    mask = None
    if explicit:
        mask = torch.zeros(components.graph.num_actions, dtype=torch.bool)
        mask[[1, 4]] = True

    result = _run_with_components(
        components,
        action_metric_mask=mask,
        lead_time_forecaster=forecaster,
    )

    assert isinstance(result, MonteCarloResult)
    assert forecaster.calls == 1
    assert result.episode_records[0]["randomness_contract_version"] == 3
    expected_metadata = (
        {
            "action_metric_scope": "explicit",
            "action_metric_count": 2,
            "action_metric_indices": [1, 4],
        }
        if explicit
        else {
            "action_metric_scope": "all_eligible",
            "action_metric_count": components.graph.num_actions,
            "action_metric_indices": list(range(components.graph.num_actions)),
        }
    )
    assert {
        key: result.metadata[key]
        for key in (
            "action_metric_scope",
            "action_metric_count",
            "action_metric_indices",
        )
    } == expected_metadata


def test_all_false_explicit_mask_records_empty_selection(
    components: ExperimentComponents,
) -> None:
    result = _run_with_components(
        components,
        action_metric_mask=torch.zeros(
            components.graph.num_actions,
            dtype=torch.bool,
        ),
    )

    assert {
        key: result.metadata[key]
        for key in (
            "action_metric_scope",
            "action_metric_count",
            "action_metric_indices",
        )
    } == {
        "action_metric_scope": "explicit",
        "action_metric_count": 0,
        "action_metric_indices": [],
    }
    record = result.episode_records[0]
    assert record["requested_order_frequency"] == 0.0
    assert record["total_requested_quantity"] == 0.0
    assert record["total_accepted_quantity"] == 0.0
    assert record["constraint_binding_frequency"] == 0.0


def test_caller_mask_is_forwarded_unchanged_without_policy_introspection(
    components: ExperimentComponents,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class AttributeGuardPolicy:
        @property
        def active_action_mask(self) -> Tensor:
            raise AssertionError("Monte Carlo must not inspect policy attributes")

        def __call__(self, state: SimState) -> Tensor:
            return torch.zeros(
                state.inventory.shape[0],
                components.graph.num_actions,
                dtype=torch.float32,
                device=state.inventory.device,
            )

    supplied_mask = torch.zeros(components.graph.num_actions, dtype=torch.bool)
    supplied_mask[3] = True
    forwarded_masks: list[Tensor | None] = []
    real_run_rollout = monte_carlo.run_rollout

    def recording_run_rollout(*args: object, **kwargs: Any):
        forwarded_masks.append(kwargs["action_metric_mask"])
        return real_run_rollout(*args, **kwargs)

    monkeypatch.setattr(monte_carlo, "run_rollout", recording_run_rollout)

    _run_with_components(
        components,
        policy=AttributeGuardPolicy(),
        action_metric_mask=supplied_mask,
        lead_time_forecaster=ConstantForecaster(),
    )

    assert len(forwarded_masks) == 1
    assert forwarded_masks[0] is supplied_mask


@pytest.mark.parametrize("invalid_kind", ["dtype", "shape", "device"])
def test_invalid_explicit_mask_fails_before_episode_planning(
    components: ExperimentComponents,
    monkeypatch: pytest.MonkeyPatch,
    invalid_kind: str,
) -> None:
    if invalid_kind == "dtype":
        mask = torch.ones(components.graph.num_actions)
        message = "Boolean with shape"
    elif invalid_kind == "shape":
        mask = torch.ones(
            components.graph.num_actions + 1,
            dtype=torch.bool,
        )
        message = "Boolean with shape"
    else:
        mask = torch.ones(
            components.graph.num_actions,
            dtype=torch.bool,
            device="meta",
        )
        message = "simulator device"

    def unexpected_plan(*args: object, **kwargs: object) -> None:
        pytest.fail("episode planning ran before action-metric validation")

    monkeypatch.setattr(monte_carlo, "_build_episode_plan", unexpected_plan)

    with pytest.raises(ValueError, match=message):
        _run_with_components(components, action_metric_mask=mask)


def test_metric_metadata_exists_when_distributed_rank_has_no_local_episodes(
    components: ExperimentComponents,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mask = torch.zeros(components.graph.num_actions, dtype=torch.bool)
    mask[[7, 2]] = True
    monkeypatch.setattr(monte_carlo, "all_gather_object", lambda payload: [payload])

    result = run_monte_carlo_evaluation(
        components.experiment,
        _zero_policy(components.graph.num_actions),
        graph=components.graph,
        device=components.device,
        dist_info=DistInfo(
            rank=1,
            world_size=2,
            local_rank=1,
            is_distributed=True,
        ),
        include_node_sku_records=False,
        action_metric_mask=mask,
    )

    assert result.episode_records == []
    assert result.metadata["rank"] == 1
    assert result.metadata["action_metric_scope"] == "explicit"
    assert result.metadata["action_metric_count"] == 2
    assert result.metadata["action_metric_indices"] == [2, 7]


def test_metric_mask_changes_only_ordering_accounting() -> None:
    components = load_experiment_components(_small_ts1_config(horizon=2))

    def request_every_action(state: SimState) -> Tensor:
        return torch.full(
            (state.inventory.shape[0], components.graph.num_actions),
            10.0,
            dtype=torch.float32,
            device=state.inventory.device,
        )

    explicit_mask = torch.zeros(components.graph.num_actions, dtype=torch.bool)
    explicit_mask[0] = True
    all_actions = _run_with_components(
        components,
        policy=request_every_action,
        lead_time_forecaster=ConstantForecaster(),
        store_trajectories=True,
    )
    one_action = _run_with_components(
        components,
        policy=request_every_action,
        action_metric_mask=explicit_mask,
        lead_time_forecaster=ConstantForecaster(),
        store_trajectories=True,
    )

    all_rollout = all_actions.rollout_results[0]
    one_rollout = one_action.rollout_results[0]
    assert all_rollout.trajectories is not None
    assert one_rollout.trajectories is not None
    assert all_rollout.trajectories.keys() == one_rollout.trajectories.keys()
    for key, trajectory in all_rollout.trajectories.items():
        torch.testing.assert_close(trajectory, one_rollout.trajectories[key])
    all_rewards = -all_rollout.trajectories["costs"].sum(dim=-1)
    one_rewards = -one_rollout.trajectories["costs"].sum(dim=-1)
    torch.testing.assert_close(all_rewards, one_rewards)

    metric_only_keys = {
        "requested_order_frequency",
        "average_accepted_order_size",
        "total_requested_quantity",
        "total_accepted_quantity",
        "constraint_binding_frequency",
        "positive_requested_action_lines",
        "positive_accepted_action_lines",
        "constraint_binding_action_lines",
    }
    all_kpis = all_rollout.episode_kpis[0]
    one_kpis = one_rollout.episode_kpis[0]
    for key in all_kpis.keys() - metric_only_keys:
        torch.testing.assert_close(all_kpis[key], one_kpis[key])
    assert all_actions.episode_records[0]["fill_rate"] == pytest.approx(
        one_action.episode_records[0]["fill_rate"]
    )
    assert all_actions.episode_records[0]["service_level"] == pytest.approx(
        one_action.episode_records[0]["service_level"]
    )
    assert all_actions.episode_records[0]["total_requested_quantity"] != pytest.approx(
        one_action.episode_records[0]["total_requested_quantity"]
    )
