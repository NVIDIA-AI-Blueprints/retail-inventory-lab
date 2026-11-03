# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measured-window rollout and KPI regression tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from inventory_lab.config import (
    ActualDemandConfig,
    ActualLeadTimeConfig,
    ObjectiveConfig,
)
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.kpi import compute_episode_kpis
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.randomness import (
    RANDOMNESS_CONTRACT_VERSION,
    RANDOMNESS_SCOPE,
    derive_named_stream_seed,
    derive_rollout_group_seed,
)
from inventory_lab.sim.rollout import RolloutResult, run_rollout
from inventory_lab.sim.state import SimState

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"
BASELINE_NETWORK = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "scenarios" / "baseline" / "graph"


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as stream:
        return yaml.safe_load(stream)


def _deterministic_components():
    graph = compile_graph(BASELINE_NETWORK, device="cpu")
    demand_config = ActualDemandConfig(
        family="normal",
        nonnegative_projection="clamp_zero",
        integer_projection="round",
        target_nodes={
            "retailer_0": {"mean": 1.0, "std": 0.0},
            "retailer_1": {"mean": 1.0, "std": 0.0},
        },
    )
    lead_time_config = ActualLeadTimeConfig.model_validate(_load_yaml(CONFIGS_DIR / "lead_times" / "fixed.yaml"))
    cost_config = ObjectiveConfig.model_validate(_load_yaml(CONFIGS_DIR / "costs" / "baseline_costs.yaml"))
    return (
        graph,
        DemandSampler(demand_config, graph, device="cpu"),
        LeadTimeModule(lead_time_config, graph, device="cpu"),
        CostModule(cost_config, graph, device="cpu"),
    )


def _run_deterministic_window(**window: int) -> RolloutResult:
    graph, demand_sampler, lead_time_module, cost_module = _deterministic_components()
    initial_inventory_template = torch.zeros(graph.num_nodes, graph.num_skus)
    initial_inventory_template[graph.retailer_mask] = 5.0

    return run_rollout(
        num_envs=1,
        episode_horizon=5,
        device="cpu",
        graph=graph,
        policy=lambda state: torch.zeros(1, graph.num_actions),
        cost_module=cost_module,
        demand_sampler=demand_sampler,
        lead_time_module=lead_time_module,
        num_episodes=1,
        seeds=[17],
        store_trajectories=True,
        initial_inventory_template=initial_inventory_template,
        **window,
    )


def _expected_rollout_metadata(
    *,
    warmup_steps: int | None = None,
    measurement_steps: int | None = None,
) -> dict[str, Any]:
    group_seed = derive_rollout_group_seed([17], 1)
    metadata: dict[str, Any] = {
        "num_envs": 1,
        "device": "cpu",
        "randomness_contract_version": RANDOMNESS_CONTRACT_VERSION,
        "randomness_scope": RANDOMNESS_SCOPE,
        "rollout_group_seed": group_seed,
        "rollout_batch_size": 1,
        "episode_batch_rows": [0],
        "episode_batch_cycles": [0],
        "random_stream_seeds": {
            "demand": derive_named_stream_seed(group_seed, "demand"),
            "actual_lead_time": derive_named_stream_seed(
                group_seed,
                "actual_lead_time",
            ),
        },
    }
    if warmup_steps is not None:
        metadata.update(
            {
                "warmup_steps": warmup_steps,
                "measurement_steps": measurement_steps,
            }
        )
    return metadata


def test_two_warmup_steps_preserve_state_and_measure_exact_three_step_window() -> None:
    result = _run_deterministic_window(warmup_steps=2, measurement_steps=3)
    assert result.trajectories is not None
    inventory = result.trajectories["inventory"][0]
    graph = compile_graph(BASELINE_NETWORK, device="cpu")

    # The second warm-up transition leaves three units at every retailer/SKU;
    # measurement continues from there instead of resetting physical state.
    torch.testing.assert_close(
        inventory[1, graph.retailer_mask],
        torch.full((2, graph.num_skus), 3.0),
    )
    torch.testing.assert_close(
        inventory[2, graph.retailer_mask],
        torch.full((2, graph.num_skus), 2.0),
    )

    kpis = result.episode_kpis[0]
    assert kpis["measured_step_count"].item() == 3
    assert kpis["total_cost"].item() == pytest.approx(60.0)
    assert kpis["average_daily_total_cost"].item() == pytest.approx(20.0)
    assert kpis["average_daily_holding_cost"].item() == pytest.approx(20.0)
    assert kpis["fill_rate"].item() == pytest.approx(1.0)
    assert kpis["service_level"].item() == pytest.approx(1.0)
    assert kpis["total_lost_units"].item() == pytest.approx(0.0)
    assert kpis["average_on_hand_units"].item() == pytest.approx(20.0)
    assert kpis["inventory_turns"].item() == pytest.approx(3.0)
    assert kpis["average_pipeline_units"].item() == pytest.approx(0.0)
    assert kpis["requested_order_frequency"].item() == pytest.approx(0.0)
    assert kpis["average_accepted_order_size"].item() == pytest.approx(0.0)
    assert kpis["constraint_binding_frequency"].item() == pytest.approx(0.0)
    assert result.metadata == _expected_rollout_metadata(
        warmup_steps=2,
        measurement_steps=3,
    )


def test_warmup_lifecycle_resets_reused_env_slots_and_trajectories() -> None:
    graph, demand_sampler, lead_time_module, cost_module = _deterministic_components()
    initial_inventory_template = torch.zeros(graph.num_nodes, graph.num_skus)
    initial_inventory_template[graph.retailer_mask] = 5.0

    result = run_rollout(
        num_envs=2,
        episode_horizon=5,
        device="cpu",
        graph=graph,
        policy=lambda state: torch.zeros(state.inventory.shape[0], graph.num_actions),
        cost_module=cost_module,
        demand_sampler=demand_sampler,
        lead_time_module=lead_time_module,
        num_episodes=3,
        seeds=[17, 18, 19],
        store_trajectories=True,
        initial_inventory_template=initial_inventory_template,
        warmup_steps=2,
        measurement_steps=3,
    )

    assert [kpis["measured_step_count"].item() for kpis in result.episode_kpis] == [3, 3, 3]
    assert [kpis["total_cost"].item() for kpis in result.episode_kpis] == pytest.approx(
        [60.0, 60.0, 60.0]
    )
    assert [kpis["average_on_hand_units"].item() for kpis in result.episode_kpis] == (
        pytest.approx([20.0, 20.0, 20.0])
    )
    assert all(kpis["inventory_turns"].item() == pytest.approx(3.0) for kpis in result.episode_kpis)
    assert all(kpis["fill_rate"].item() == pytest.approx(1.0) for kpis in result.episode_kpis)
    assert result.trajectories is not None
    retailer_inventory = result.trajectories["inventory"][:, :, graph.retailer_mask, 0]
    torch.testing.assert_close(
        retailer_inventory[:2],
        torch.tensor([[[4.0, 4.0], [3.0, 3.0], [2.0, 2.0], [1.0, 1.0], [0.0, 0.0]]]).expand(2, -1, -1),
    )
    torch.testing.assert_close(retailer_inventory[2], retailer_inventory[0])


@pytest.mark.parametrize("num_envs", [2, 3])
def test_rollout_retains_batched_kpis_and_ordered_episode_views(
    num_envs: int,
) -> None:
    graph, demand_sampler, lead_time_module, cost_module = _deterministic_components()
    initial_inventory_template = torch.zeros(graph.num_nodes, graph.num_skus)
    initial_inventory_template[graph.retailer_mask] = 5.0

    result = run_rollout(
        num_envs=num_envs,
        episode_horizon=5,
        device="cpu",
        graph=graph,
        policy=lambda state: torch.zeros(state.inventory.shape[0], graph.num_actions),
        cost_module=cost_module,
        demand_sampler=demand_sampler,
        lead_time_module=lead_time_module,
        num_episodes=3,
        seeds=[17, 18, 19],
        initial_inventory_template=initial_inventory_template,
        warmup_steps=2,
        measurement_steps=3,
    )

    assert "var_95" not in result.batched_kpis
    assert "cvar_95" not in result.batched_kpis
    assert result.episode_seeds == [17, 18, 19]
    assert len(result.episode_kpis) == result.num_episodes == 3
    assert all(value.shape[0] == 3 for value in result.batched_kpis.values())
    assert all(value.device == torch.device("cpu") for value in result.batched_kpis.values())
    torch.testing.assert_close(
        result.batched_kpis["total_cost"],
        torch.full((3,), 60.0),
    )
    assert result.batched_kpis["cost_by_component"].shape == (3, 5)
    for index, episode in enumerate(result.episode_kpis):
        assert episode.keys() == result.batched_kpis.keys()
        for key, batched_value in result.batched_kpis.items():
            episode_value = episode[key]
            assert episode_value.shape == (1, *batched_value.shape[1:])
            assert (
                episode_value.untyped_storage().data_ptr()
                == batched_value.untyped_storage().data_ptr()
            )
            torch.testing.assert_close(episode_value, batched_value[index : index + 1])

    result.episode_kpis[1]["total_cost"].add_(5.0)
    torch.testing.assert_close(
        result.batched_kpis["total_cost"],
        torch.tensor([60.0, 65.0, 60.0]),
    )
    holding_cost = result.batched_kpis["holding_cost"].clone()
    cost_by_component = result.batched_kpis["cost_by_component"].clone()
    result.episode_kpis[1]["holding_cost"].add_(5.0)
    torch.testing.assert_close(
        result.batched_kpis["holding_cost"],
        holding_cost + torch.tensor([0.0, 5.0, 0.0]),
    )
    torch.testing.assert_close(
        result.batched_kpis["cost_by_component"],
        cost_by_component,
    )


def test_zero_warmup_matches_omitted_legacy_full_horizon() -> None:
    omitted = _run_deterministic_window()
    explicit_zero = _run_deterministic_window(warmup_steps=0, measurement_steps=3)

    assert omitted.metadata == explicit_zero.metadata == _expected_rollout_metadata()
    assert omitted.trajectories is not None
    assert explicit_zero.trajectories is not None
    assert omitted.trajectories.keys() == explicit_zero.trajectories.keys()
    for key in omitted.trajectories:
        torch.testing.assert_close(omitted.trajectories[key], explicit_zero.trajectories[key])
    for key, value in omitted.episode_kpis[0].items():
        torch.testing.assert_close(value, explicit_zero.episode_kpis[0][key])
    assert omitted.episode_kpis[0]["measured_step_count"].item() == 5
    assert omitted.episode_kpis[0]["total_cost"].item() == pytest.approx(200.0)


def test_measured_denominators_and_ordering_metrics_are_hand_computed() -> None:
    graph = compile_graph(BASELINE_NETWORK, device="cpu")
    state = SimState.zeros(1, graph, L_max=5, device="cpu")
    state.time_step[:] = 5
    state.measured_step_count[:] = 3
    state.cumulative_costs_by_component[:] = torch.tensor([[30.0, 6.0, 9.0, 12.0, 15.0]])
    state.cumulative_cost[:] = 72.0
    state.cumulative_demand[:] = 5.0
    state.cumulative_lost_sales[:] = 0.5
    state.stockout_steps[0, 0, 0] = 3
    state.cumulative_on_hand_units[:] = 90.0
    state.cumulative_pipeline_units[:] = 60.0
    state.cumulative_requested_quantity[:] = 50.0
    state.cumulative_accepted_quantity[:] = 20.0
    state.positive_requested_action_lines[:] = 4
    state.positive_accepted_action_lines[:] = 2
    state.constraint_binding_action_lines[:] = 3

    kpis = compute_episode_kpis(
        state,
        graph,
        action_metric_count=torch.tensor(2),
    )

    assert kpis["average_daily_total_cost"].item() == pytest.approx(24.0)
    assert kpis["average_daily_holding_cost"].item() == pytest.approx(10.0)
    assert kpis["average_on_hand_units"].item() == pytest.approx(30.0)
    assert kpis["inventory_turns"].item() == pytest.approx(100.0 / 30.0)
    assert kpis["average_pipeline_units"].item() == pytest.approx(20.0)
    assert kpis["requested_order_frequency"].item() == pytest.approx(4.0 / 6.0)
    assert kpis["average_accepted_order_size"].item() == pytest.approx(10.0)
    assert kpis["constraint_binding_frequency"].item() == pytest.approx(0.75)
    expected_service = 1.0 - 1.0 / (graph.retailer_indices.numel() * graph.num_skus)
    assert kpis["service_level"].item() == pytest.approx(expected_service)

    state.reset_metrics()
    zeros = compute_episode_kpis(
        state,
        graph,
        action_metric_count=torch.tensor(0),
    )
    assert zeros["inventory_turns"].item() == 0.0
    assert zeros["requested_order_frequency"].item() == 0.0
    assert zeros["average_accepted_order_size"].item() == 0.0
    assert zeros["constraint_binding_frequency"].item() == 0.0


def test_rollout_rejects_invalid_window_and_action_mask() -> None:
    graph, demand_sampler, lead_time_module, cost_module = _deterministic_components()
    kwargs = {
        "num_envs": 1,
        "episode_horizon": 5,
        "device": "cpu",
        "graph": graph,
        "policy": lambda state: torch.zeros(1, graph.num_actions),
        "cost_module": cost_module,
        "demand_sampler": demand_sampler,
        "lead_time_module": lead_time_module,
        "num_episodes": 1,
        "seeds": [17],
    }
    with pytest.raises(ValueError, match="must equal episode_horizon"):
        run_rollout(**kwargs, warmup_steps=2, measurement_steps=2)
    with pytest.raises(ValueError, match="Boolean with shape"):
        run_rollout(**kwargs, action_metric_mask=torch.ones(graph.num_actions))
