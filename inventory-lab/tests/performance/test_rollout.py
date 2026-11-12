# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA rollout profiling and bounded large-scale stress gates."""

from __future__ import annotations

import gc
import json
import os
import platform
import resource
import statistics
import subprocess
import time
from pathlib import Path

import pytest
import torch
import yaml

from inventory_lab.config.cost import ObjectiveConfig
from inventory_lab.config.demand import ActualDemandConfig
from inventory_lab.config.lead_time import ActualLeadTimeConfig
from inventory_lab.graph.compiler import compile_graph
from inventory_lab.policies import BaselineSSPolicy
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import configured_policy_inputs, resolve_policy_inputs
from inventory_lab.sim.rollout import run_rollout
from inventory_lab.sim.state import SimState
from tests.profiler_helpers import assert_profile_range_has_no_sync_or_d2h
from tests.rollout_fixtures import _dev as _dev
from tests.rollout_fixtures import cost_module as cost_module
from tests.rollout_fixtures import demand_sampler as demand_sampler
from tests.rollout_fixtures import graph as graph
from tests.rollout_fixtures import lead_time_module as lead_time_module
from tests.rollout_fixtures import policy as policy
from tests.scenario_fixtures import load_test_scenario_components

BASELINE_CSV_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "scenarios" / "baseline" / "graph"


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
@pytest.mark.parametrize("scenario", ["baseline", "retail_18n_100sku_v1"])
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
    if scenario == "retail_18n_100sku_v1":
        components = load_test_scenario_components("retail_18n_100sku_v1", device=gpu_device)
        graph = components.graph
        lead_time_module = components.lead_time_module
        demand_sampler = components.demand_sampler
        cost_module = components.cost_module
    policy = BaselineSSPolicy(graph)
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

        pol = BaselineSSPolicy(graph)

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


class _ExternalConfiguredProvider:
    """Configured values deliberately crossing the external trust boundary."""

    def __init__(self, components):
        self.components = components

    def resolve(self, state):
        c = self.components
        return configured_policy_inputs(state, c.demand_sampler, c.lead_time_module, c.cost_module)


def _benchmark_payload(identity, components, cases, *, cuda):
    """JSON-ready schema also exercised without CUDA discovery or allocation."""
    graph = components.graph
    hardware = {"cpu": platform.processor(), "machine": platform.machine(), "cuda": None}
    if cuda:
        props = torch.cuda.get_device_properties(graph.device)
        hardware["cuda"] = {
            "name": props.name, "uuid": str(props.uuid), "total_memory_bytes": props.total_memory,
            "compute_capability": [props.major, props.minor],
            "driver_version": subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
            ).strip().splitlines(),
        }
    return {
        "schema_version": 1, "measurement_identity": identity,
        "software": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "cuda_runtime": torch.version.cuda, "platform": platform.platform()},
        "hardware": hardware,
        "topology": {"device": str(graph.device), "world_size": 1, "rank": 0,
                     "torch_threads": torch.get_num_threads(),
                     "torch_interop_threads": torch.get_num_interop_threads(),
                     "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                     "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                     "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")},
        "workload": {"scenario": "retail_18n_100sku_v1", "scenario_digest": components.scenario.digest,
                     "nodes": graph.num_nodes, "edges": graph.num_edges,
                     "skus": graph.num_skus, "actions": graph.num_actions,
                     "retailers": graph.retailer_indices.numel(),
                     "pipeline_depth": components.lead_time_module.L_max,
                     "dtype": "float32", "horizon": 64, "randomness_contract_version": 4,
                     "policy": "BaselineSSPolicy", "store_trajectories": False,
                     "retain_rollout_results": False, "metrics": ["total_cost"]},
        "measurement": {
            "warmups": 1, "timed_trials": 5,
            "timing": "perf_counter wall seconds; CUDA synchronized before and after evaluation",
            "cpu": "process_time seconds / wall seconds (one core = 1.0)",
            "cuda_memory": "reset_peak_memory_stats before each trial; absolute allocated bytes",
            "host_memory": "getrusage ru_maxrss bytes; cumulative process high-water mark, not per-case delta",
            "profiler": "separate untimed execution; CPU and CUDA events; no profiler during trials",
            "counts": "raw profiler events by category; overlapping categories are not additive",
            "claim": "measurement only; no before/after performance assertion",
        }, "cases": cases,
    }


def _profile_counts(events):
    events = list(events)
    names = [event.name.lower() for event in events]
    return {
        "synchronization_events": sum(any(token in name for token in (
            "cudadevicesynchronize", "cudastreamsynchronize", "cudaeventsynchronize"
        )) for name in names),
        "d2h_transfer_events": sum(
            event.device_type == torch.autograd.DeviceType.CUDA
            and any(token in event.name.lower() for token in ("memcpy dtoh", "memcpy d2h"))
            for event in events),
        "transfer_events": sum(event.device_type == torch.autograd.DeviceType.CUDA
                               and "memcpy" in event.name.lower() for event in events),
        "local_scalar_dense_events": names.count("aten::_local_scalar_dense"),
        "dynamic_nonzero_events": names.count("aten::nonzero"),
        "cpu_self_time_us": sum(event.self_cpu_time_total for event in events
                                if event.device_type == torch.autograd.DeviceType.CPU),
        "cuda_activity_time_us": sum((event.time_range.end - event.time_range.start) for event in events
                                     if event.device_type == torch.autograd.DeviceType.CUDA),
        "cuda_activity_events": sum(event.device_type == torch.autograd.DeviceType.CUDA for event in events),
    }


def _timed_evaluation_trials(run, *, episodes):
    warm = run()
    assert len(warm.episode_records) == episodes
    del warm
    trials = []
    for _ in range(5):
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        cpu_start, start = time.process_time(), time.perf_counter()
        result = run()
        torch.cuda.synchronize()
        wall, cpu = time.perf_counter() - start, time.process_time() - cpu_start
        peak = torch.cuda.max_memory_allocated()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        trials.append({
            "wall_seconds": wall, "process_cpu_seconds": cpu, "cpu_time_wall_ratio": cpu / wall,
            "environment_steps_per_second": episodes * 64 / wall, "peak_allocated_cuda_bytes": peak,
            "process_peak_host_rss_bytes": int(rss * (1 if platform.system() == "Darwin" else 1024)),
        })
        assert len(result.episode_records) == episodes
        assert not result.rollout_results
        del result
    return {"trials": trials, "median_environment_steps_per_second": statistics.median(
        trial["environment_steps_per_second"] for trial in trials)}


def _profile_external_decision(components, batch_size):
    """One full resolver-plus-policy decision; setup and shutdown excluded."""
    state = SimState.zeros(batch_size, components.graph, components.lead_time_module.L_max,
                           components.graph.device,
                           initial_inventory_template=components.initial_inventory_template)
    policy = BaselineSSPolicy(components.graph)
    provider = _ExternalConfiguredProvider(components)

    def decision():
        resolve_policy_inputs(state, components.graph, components.demand_sampler,
                              components.lead_time_module, components.cost_module, provider)
        return policy(state)

    decision()
    torch.cuda.synchronize()
    name = "external_provider_resolver_plus_baseline_ss"
    with (
        torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                          torch.profiler.ProfilerActivity.CUDA]) as profiler,
        torch.profiler.record_function(name),
    ):
        actions = decision()
    events = list(profiler.events())
    selected, ids = [], set()
    for event in events:
        ancestor = event
        while ancestor is not None:
            if ancestor.name == name:
                selected.append(event)
                ids.add(event.id)
                break
            ancestor = ancestor.cpu_parent
    selected.extend(event for event in events if event.linked_correlation_id in ids
                    and event.device_type == torch.autograd.DeviceType.CUDA)
    counts = _profile_counts(selected)
    assert counts["cuda_activity_events"] > 0
    assert actions.shape == (batch_size, components.graph.num_actions)
    return {"range": name, "decision_steps": 1, "state": "scenario initial inventory, clock zero",
            "counts": counts}


def test_accelerator_benchmark_payload_is_stable_without_cuda(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CPU payload must not access CUDA")

    components = load_test_scenario_components("retail_18n_100sku_v1", device="cpu")
    monkeypatch.setattr(torch.cuda, "get_device_properties", forbidden)
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    cases = [{"seeds": list(range(32)), "batch_size": 32, "measurements": None}]
    payload = _benchmark_payload("cpu_schema_only", components, cases, cuda=False)
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False)
    assert encoded == json.dumps(json.loads(encoded), sort_keys=True, allow_nan=False)
    assert json.loads(encoded)["cases"][0]["seeds"] == list(range(32))
    assert payload["hardware"]["cuda"] is None
    assert payload["measurement"]["timed_trials"] == 5
    print(encoded)


@pytest.mark.gpu
@pytest.mark.performance
def test_external_provider_baseline_ss_has_bounded_cuda_validation(gpu_device):
    """Record current boundaries; the deferred optimization owns any count bound."""
    components = load_test_scenario_components("retail_18n_100sku_v1", device=gpu_device)
    profile = _profile_external_decision(components, 32)
    payload = _benchmark_payload("external_provider_validation_profile", components,
                                 [{"batch_size": 32, "seeds": list(range(32)), "profile": profile}], cuda=True)
    payload["measurement"].update(warmups=1, timed_trials=0)
    print(json.dumps(payload, sort_keys=True, allow_nan=False))
