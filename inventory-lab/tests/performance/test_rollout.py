"""CUDA rollout profiling and bounded large-scale stress gates."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config import load_scenario_components
from inventory_lab.config.cost import ObjectiveConfig
from inventory_lab.config.demand import ActualDemandConfig
from inventory_lab.config.lead_time import ActualLeadTimeConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.policies import DynamicSSPolicy
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.rollout import run_rollout
from inventory_lab.sim.state import SimState
from tests.profiler_helpers import assert_profile_range_has_no_sync_or_d2h
from tests.rollout_fixtures import _dev as _dev
from tests.rollout_fixtures import cost_module as cost_module
from tests.rollout_fixtures import demand_sampler as demand_sampler
from tests.rollout_fixtures import graph as graph
from tests.rollout_fixtures import lead_time_module as lead_time_module
from tests.rollout_fixtures import policy as policy

BASELINE_CSV_DIR = Path(__file__).resolve().parents[2] / "src" / "scenarios" / "baseline" / "graph"


CONFIGS_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"


@pytest.mark.gpu
@pytest.mark.performance
def test_warmed_configured_resolver_default_path_has_no_cuda_sync_or_d2h(
    gpu_device,
) -> None:
    """Profile the resolver-only path used by default/MLP policy callers."""
    graph = compile_graph(BASELINE_CSV_DIR, device=gpu_device)
    lead_time_module = LeadTimeModule(
        ActualLeadTimeConfig.model_validate(yaml.safe_load((CONFIGS_DIR / "lead_times" / "fixed.yaml").read_text())),
        graph,
        gpu_device,
    )
    demand_sampler = DemandSampler(
        ActualDemandConfig.model_validate(yaml.safe_load((CONFIGS_DIR / "demand" / "normal_iid.yaml").read_text())),
        graph,
        gpu_device,
    )
    cost_module = CostModule(
        ObjectiveConfig.model_validate(yaml.safe_load((CONFIGS_DIR / "costs" / "baseline_costs.yaml").read_text())),
        graph,
        gpu_device,
    )
    state = SimState.zeros(32, graph, lead_time_module.L_max, gpu_device)
    for _ in range(3):
        resolve_policy_inputs(
            state,
            graph,
            demand_sampler,
            lead_time_module,
            cost_module,
        )
    torch.cuda.synchronize()

    range_name = "configured_resolver_default_policy"
    with (
        torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as profiler,
        torch.profiler.record_function(range_name),
    ):
        resolve_policy_inputs(
            state,
            graph,
            demand_sampler,
            lead_time_module,
            cost_module,
        )
    assert_profile_range_has_no_sync_or_d2h(profiler.events(), range_name)


@pytest.mark.gpu
@pytest.mark.performance
@pytest.mark.parametrize("scenario", ["baseline", "ts1"])
@pytest.mark.parametrize("store_trajectories", [False, True])
def test_warmed_synchronized_rollout_cycle_has_no_cuda_sync_d2h_or_nonzero(
    gpu_device, scenario, store_trajectories,
) -> None:
    """Profile one product cycle before boundary result materialization."""
    graph = compile_graph(BASELINE_CSV_DIR, device=gpu_device)
    lead_time_module = LeadTimeModule(
        ActualLeadTimeConfig.model_validate(yaml.safe_load((CONFIGS_DIR / "lead_times" / "fixed.yaml").read_text())),
        graph,
        gpu_device,
    )
    demand_sampler = DemandSampler(
        ActualDemandConfig.model_validate(yaml.safe_load((CONFIGS_DIR / "demand" / "normal_iid.yaml").read_text())),
        graph,
        gpu_device,
    )
    cost_module = CostModule(
        ObjectiveConfig.model_validate(yaml.safe_load((CONFIGS_DIR / "costs" / "baseline_costs.yaml").read_text())),
        graph,
        gpu_device,
    )
    if scenario == "ts1":
        components = load_scenario_components("ts1", device=gpu_device)
        graph = components.graph
        lead_time_module = components.lead_time_module
        demand_sampler = components.demand_sampler
        cost_module = components.cost_module
    policy = DynamicSSPolicy(graph)
    kwargs = {
        "num_envs": 32,
        "episode_horizon": 8,
        "store_trajectories": store_trajectories,
        "device": gpu_device,
        "graph": graph,
        "policy": policy,
        "cost_module": cost_module,
        "demand_sampler": demand_sampler,
        "lead_time_module": lead_time_module,
        "num_episodes": 32,
        "seeds": list(range(32)),
    }

    # Establish kernels and allocator state before profiling the product range.
    run_rollout(**kwargs)
    torch.cuda.synchronize()

    range_name = "inventory_lab.rollout.synchronized_cycle"
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profiler:
        result = run_rollout(**kwargs)

    assert result.num_episodes == 32
    assert_profile_range_has_no_sync_or_d2h(profiler.events(), range_name, require_cuda_activity=True)


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.performance
class TestLargeScale:
    """4096-env, 365-step episodes on GPU."""

    def test_large_rollout(self):
        """Full-scale rollout matching acceptance criteria."""
        device = "cuda:0"
        graph = compile_graph(BASELINE_CSV_DIR, device=device)

        lt_path = CONFIGS_DIR / "lead_times" / "fixed.yaml"
        with open(lt_path) as f:
            lt_raw = yaml.safe_load(f)
        lt_config = ActualLeadTimeConfig.model_validate(lt_raw)
        lt_module = LeadTimeModule(lt_config, graph, device=device)

        demand_path = CONFIGS_DIR / "demand" / "normal_iid.yaml"
        with open(demand_path) as f:
            demand_raw = yaml.safe_load(f)
        demand_config = ActualDemandConfig.model_validate(demand_raw)
        ds = DemandSampler(demand_config, graph, device=device)

        cost_path = CONFIGS_DIR / "costs" / "baseline_costs.yaml"
        with open(cost_path) as f:
            cost_raw = yaml.safe_load(f)
        cost_config = ObjectiveConfig.model_validate(cost_raw)
        cm = CostModule(cost_config, graph, device=device)

        pol = DynamicSSPolicy(graph)

        result = run_rollout(
            num_envs=4096,
            episode_horizon=365,
            device=device,
            graph=graph,
            policy=pol,
            cost_module=cm,
            demand_sampler=ds,
            lead_time_module=lt_module,
            num_episodes=4096,
            seeds=list(range(4096)),
        )
        assert result.num_episodes == 4096
        assert result.horizon == 365
        # Sanity: at least some cost > 0
        some_cost = result.episode_kpis[0]["total_cost"].item()
        assert some_cost > 0.0, "Expected positive costs for baseline scenario"
