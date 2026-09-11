"""TS1 configured-policy profiling, Monte Carlo batch scaling and stress gates."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config import EvaluationProtocol, RuntimeConfig, load_scenario_components
from inventory_lab.config.cost import ObjectiveConfig
from inventory_lab.config.demand import ActualDemandConfig
from inventory_lab.config.lead_time import ActualLeadTimeConfig
from inventory_lab.config.policy import DynamicSSPolicyConfig
from inventory_lab.evaluation import run_scenario_evaluation
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.policies import DynamicSSPolicy
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.rollout import run_rollout
from inventory_lab.sim.state import SimState
from tests.profiler_helpers import assert_profile_range_has_no_sync_or_d2h
from tests.ts1_fixtures import _dev as _dev
from tests.ts1_fixtures import cost_module as cost_module
from tests.ts1_fixtures import demand_sampler as demand_sampler
from tests.ts1_fixtures import graph as graph
from tests.ts1_fixtures import lead_time_module as lead_time_module
from tests.ts1_fixtures import policy as policy
from tests.ts1_fixtures import ss_config as ss_config

TS1_NETWORK_DIR = Path(__file__).resolve().parents[2] / "src" / "scenarios" / "ts1" / "graph"


CONFIGS_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "configs"




@pytest.mark.gpu
@pytest.mark.performance
def test_warmed_configured_resolver_dynamic_ss_has_no_cuda_sync_or_d2h(
    gpu_device,
) -> None:
    components = load_scenario_components("ts1", device=gpu_device)
    policy = DynamicSSPolicy(components.graph)
    state = SimState.zeros(
        32,
        components.graph,
        components.lead_time_module.L_max,
        gpu_device,
    )
    for _ in range(3):
        resolve_policy_inputs(
            state,
            components.graph,
            components.demand_sampler,
            components.lead_time_module,
            components.cost_module,
        )
        policy(state)
    torch.cuda.synchronize()

    range_name = "configured_resolver_dynamic_ss"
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
            components.graph,
            components.demand_sampler,
            components.lead_time_module,
            components.cost_module,
        )
        policy(state)
    assert_profile_range_has_no_sync_or_d2h(profiler.events(), range_name, require_cuda_activity=True)


@pytest.mark.gpu
@pytest.mark.performance
class TestTS1MonteCarloScaling:
    """Synchronized fixed-workload CUDA scaling regression."""

    def test_dynamic_ss_monte_carlo_batch_scaling(self, gpu_device):
        components = load_scenario_components("ts1", device=gpu_device)
        policy = DynamicSSPolicy(components.graph)
        protocol = EvaluationProtocol(
            num_episodes=32,
            episode_seeds=list(range(32)),
            metrics=["total_cost"],
        )
        measurements: dict[int, dict[str, float | int]] = {}

        for batch_size in (1, 8, 32):
            runtime = RuntimeConfig(device=gpu_device, num_envs=batch_size)
            kwargs = {
                "scenario_components": components,
                "policy": policy,
                "runtime": runtime,
                "evaluation_protocol": protocol,
                "horizon": 64,
                "store_trajectories": False,
                "retain_rollout_results": False,
                "include_node_sku_records": False,
            }

            # One untimed warm-up establishes kernels and allocator state.
            warm = run_scenario_evaluation(**kwargs)
            expected_groups = [batch_size] * (32 // batch_size)
            assert warm.metadata["rollout_batch_sizes"] == expected_groups

            throughputs: list[float] = []
            peak_bytes: list[int] = []
            for _ in range(5):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                result = run_scenario_evaluation(**kwargs)
                end.record()
                end.synchronize()
                elapsed_seconds = start.elapsed_time(end) / 1_000.0
                throughputs.append((32 * 64) / elapsed_seconds)
                peak_bytes.append(torch.cuda.max_memory_allocated())
                assert result.metadata["rollout_batch_sizes"] == expected_groups

            measurements[batch_size] = {
                "median_environment_steps_per_second": statistics.median(throughputs),
                "peak_allocated_cuda_bytes": max(peak_bytes),
            }

        baseline = float(measurements[1]["median_environment_steps_per_second"])
        for batch_size in (1, 8, 32):
            measurements[batch_size]["speedup_vs_batch_1"] = (
                float(measurements[batch_size]["median_environment_steps_per_second"]) / baseline
            )

        assert float(measurements[8]["median_environment_steps_per_second"]) >= baseline
        assert float(measurements[32]["median_environment_steps_per_second"]) >= float(
            measurements[8]["median_environment_steps_per_second"]
        )
        assert float(measurements[32]["speedup_vs_batch_1"]) >= 1.25
        print(json.dumps(measurements, sort_keys=True))


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.performance
class TestTS1LargeScale:
    """Large-scale TS1 GPU rollout stress test (memory / kernel surface)."""

    def test_large_rollout(self, gpu_device):
        graph = compile_graph(TS1_NETWORK_DIR, device=gpu_device)
        DynamicSSPolicyConfig.model_validate(yaml.safe_load((CONFIGS_DIR / "policies" / "ss_policy_ts1.yaml").open()))
        policy = DynamicSSPolicy(graph)
        lt_mod = LeadTimeModule(
            ActualLeadTimeConfig.model_validate(yaml.safe_load((CONFIGS_DIR / "lead_times" / "fixed_ts1.yaml").open())),
            graph,
            device=gpu_device,
        )
        dm_mod = DemandSampler(
            ActualDemandConfig.model_validate(yaml.safe_load((CONFIGS_DIR / "demand" / "normal_iid_ts1.yaml").open())),
            graph,
            device=gpu_device,
        )
        c_mod = CostModule(
            ObjectiveConfig.model_validate(yaml.safe_load((CONFIGS_DIR / "costs" / "ts1_costs.yaml").open())),
            graph,
            device=gpu_device,
        )
        # Smaller (B, T) than baseline TestLargeScale — TS1 per-env tensor
        # footprint is ~20-30x baseline, so 1024 x 90 keeps the test within
        # a single H100 budget while still exercising the scaled (N, E, K, |F|)
        # dimensions.
        result = run_rollout(
            num_envs=1024,
            episode_horizon=90,
            device=gpu_device,
            graph=graph,
            policy=policy,
            cost_module=c_mod,
            demand_sampler=dm_mod,
            lead_time_module=lt_mod,
            num_episodes=1024,
            seeds=list(range(1024)),
        )
        assert result.num_episodes == 1024
        assert result.horizon == 90
        assert result.episode_kpis[0]["total_cost"].item() > 0.0
