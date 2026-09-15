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
from tests.performance.test_rollout import (
    _benchmark_payload,
    _ExternalConfiguredProvider,
    _profile_counts,
    _profile_external_decision,
    _timed_evaluation_trials,
)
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


def _evaluation_case(components, batch_size, episodes, *, external=False, detail=False):
    policy = DynamicSSPolicy(components.graph)
    kwargs = {
        "scenario_components": components, "policy": policy,
        "runtime": RuntimeConfig(device=str(components.graph.device), num_envs=batch_size),
        "evaluation_protocol": EvaluationProtocol(num_episodes=episodes,
                                                  episode_seeds=list(range(episodes)), metrics=["total_cost"]),
        "horizon": 64, "store_trajectories": False, "retain_rollout_results": False,
        "include_node_sku_records": detail,
        "policy_input_provider": _ExternalConfiguredProvider(components) if external else None,
    }

    def run():
        result = run_scenario_evaluation(**kwargs)
        assert result.metadata["rollout_batch_sizes"] == [batch_size] * (episodes // batch_size)
        assert bool(result.node_sku_records) == detail
        return result

    return run


@pytest.mark.gpu
@pytest.mark.performance
class TestTS1ExternalProviderMonteCarloScaling:
    def test_dynamic_ss_external_provider_batch_scaling(self, gpu_device):
        components = load_scenario_components("ts1", device=gpu_device)
        cases = []
        for batch in (1, 8, 32):
            run = _evaluation_case(components, batch, 32, external=True)
            cases.append({"batch_size": batch, "episodes": 32, "seeds": list(range(32)),
                          "include_node_sku_records": False,
                          "measurements": _timed_evaluation_trials(run, episodes=32)})
        baseline = cases[0]["measurements"]["median_environment_steps_per_second"]
        # Profile only after every timing trial, avoiding profiler allocator pollution.
        for case in cases:
            case["speedup_vs_batch_1"] = case["measurements"]["median_environment_steps_per_second"] / baseline
            case["profile"] = _profile_external_decision(components, case["batch_size"])
        payload = _benchmark_payload("external_provider_monte_carlo_scaling", components, cases, cuda=True)
        payload["workload"]["provider"] = "external configured moments and costs; normal validation"
        print(json.dumps(payload, sort_keys=True, allow_nan=False))


def _profile_materialization(run, monkeypatch, *, episodes, detail):
    """Capture actual conversion blocks, excluding rollouts and profiler shutdown."""
    from inventory_lab.evaluation import monte_carlo

    totals = []
    active = None
    row = 0
    boundary = None

    def start_group(original):
        def wrapped(*args, **kwargs):
            nonlocal active, boundary, row
            assert active is None
            row = 0
            # Synchronization preceding collection is outside the measured boundary.
            torch.cuda.synchronize()
            active = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                        torch.profiler.ProfilerActivity.CUDA])
            active.__enter__()
            boundary = torch.profiler.record_function("monte_carlo_group_materialization")
            boundary.__enter__()
            return original(*args, **kwargs)
        return wrapped

    def end_group():
        nonlocal active, boundary
        boundary.__exit__(None, None, None)
        active.__exit__(None, None, None)
        # Only CPU descendants and their correlated device activities count.
        events = list(active.events())
        active = boundary = None
        selected, ids = [], set()
        for event in events:
            ancestor = event
            while ancestor is not None:
                if ancestor.name == "monte_carlo_group_materialization":
                    selected.append(event)
                    ids.add(event.id)
                    break
                ancestor = ancestor.cpu_parent
        selected.extend(event for event in events if event.linked_correlation_id in ids
                        and event.device_type == torch.autograd.DeviceType.CUDA)
        totals.append(_profile_counts(selected))

    def flat_wrapper(original):
        def wrapped(*args, **kwargs):
            nonlocal row
            result = original(*args, **kwargs)
            row += 1
            if row == 32 and not detail:
                end_group()
            return result
        return wrapped

    def node_wrapper(original):
        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            end_group()
            return result
        return wrapped

    with monkeypatch.context() as patch:
        patch.setattr(monte_carlo, "_materialize_kpi_batch", start_group(monte_carlo._materialize_kpi_batch))
        patch.setattr(monte_carlo, "_kpi_dict_to_flat_record", flat_wrapper(monte_carlo._kpi_dict_to_flat_record))
        patch.setattr(monte_carlo, "_node_sku_records_from_materialized_batch",
                      node_wrapper(monte_carlo._node_sku_records_from_materialized_batch))
        try:
            result = run()
        finally:
            if active is not None:
                boundary.__exit__(None, None, None)
                active.__exit__(None, None, None)
    assert len(result.episode_records) == episodes
    assert len(totals) == episodes // 32
    counts = {key: sum(group[key] for group in totals) for key in totals[0]}
    assert counts["cuda_activity_events"] > 0
    return {"range": "monte_carlo_group_materialization", "groups": len(totals),
            "counts": counts, "per_group_counts": totals,
            "scope": ("KPI transfer, scalar row slicing/conversion, optional node/SKU records; "
                      "excludes rollout, metadata, summary")}


@pytest.mark.gpu
@pytest.mark.performance
class TestTS1MonteCarloMaterialization:
    def test_group_materialization_scaling(self, gpu_device, monkeypatch):
        components = load_scenario_components("ts1", device=gpu_device)
        cases = []
        for episodes in (32, 512):
            for detail in (False, True):
                run = _evaluation_case(components, 32, episodes, detail=detail)
                cases.append({"batch_size": 32, "episodes": episodes, "seeds": list(range(episodes)),
                              "include_node_sku_records": detail,
                              "measurements": _timed_evaluation_trials(run, episodes=episodes)})
        for case in cases:
            run = _evaluation_case(components, 32, case["episodes"], detail=case["include_node_sku_records"])
            case["profile"] = _profile_materialization(run, monkeypatch, episodes=case["episodes"],
                                                       detail=case["include_node_sku_records"])
        payload = _benchmark_payload("monte_carlo_materialization", components, cases, cuda=True)
        payload["workload"]["provider"] = "configured"
        print(json.dumps(payload, sort_keys=True, allow_nan=False))
