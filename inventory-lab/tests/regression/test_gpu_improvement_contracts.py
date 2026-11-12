# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU benchmark and bounded trajectory behavior preserved during integration."""

from pathlib import Path

import pytest
import torch

from inventory_lab.policies import BaselineSSPolicy
from inventory_lab.sim.rollout import run_rollout
from tests.scenario_fixtures import load_test_scenario_components


def _gpu_benchmark_namespace():
    import runpy

    return runpy.run_path(str(Path(__file__).parents[2] / "scripts" / "benchmark_gpu_simulator.py"))


def test_gpu_benchmark_matrix_keeps_scaling_work_constant():
    ns = _gpu_benchmark_namespace()
    rows = ns["workloads"]("execution")
    assert len(rows) == 8
    for scenario in ("constrained_economic_sku_classes",):
        fixed = [w for w in rows if w.scenario == scenario and not w.stochastic and w.horizon == 8]
        assert [(w.batch, w.episodes) for w in fixed] == [(1, 32), (8, 32), (32, 32), (128, 512), (512, 512)]
        assert {(w.horizon, w.stochastic) for w in rows if w.scenario == scenario and w.batch == 32} == {
            (8, False), (64, False), (8, True), (64, True),
        }
    assert len(ns["workloads"]("pipeline")) == 9
    assert len(ns["workloads"]("trajectories")) == 16


def test_gpu_benchmark_summarizes_wall_time_and_full_spread():
    ns = _gpu_benchmark_namespace()
    samples = [{"wall_seconds": t, "device_seconds": t / 2,
                "peak_allocated_bytes": 100, "peak_reserved_bytes": 200} for t in (1, 2, 3, 4, 5)]
    result = ns["summarize"](samples, 300)
    assert result["median_environment_steps_per_second"] == 100
    assert result["relative_spread"] == 4 / 3
    assert result["median_device_seconds"] == 1.5


@pytest.mark.parametrize("episodes", [2, 6])
@pytest.mark.parametrize("mode", ["legacy", "chunked", "disabled"])
def test_gpu_benchmark_trajectory_accounting_with_partial_batches(episodes, mode):
    from inventory_lab.sim.rollout import RolloutResult

    # Four allocated rows, with either a partial only batch or partial last batch.
    metadata = {"num_envs": 4, "device": "cuda:0"}
    tensors = None if mode == "disabled" else {
        "inventory": torch.empty(episodes, 5, 3, 2, dtype=torch.float32),
        "actions": torch.empty(episodes, 5, 2, dtype=torch.float32),
    }
    if mode == "chunked":
        metadata.update(trajectory_chunk_size=2, trajectory_device_buffer_bytes=256,
                        trajectory_pinned_staging_bytes=256)
    result = RolloutResult([], [], episodes, 5, 0.0, tensors, metadata)
    accounting = _gpu_benchmark_namespace()["trajectory_accounting"](result)
    host = episodes * 160 if mode != "disabled" else 0
    buffer = {"legacy": 640, "chunked": 256, "disabled": 0}[mode]
    clones = host if mode == "legacy" else 0
    concat = episodes * 120 if mode == "legacy" else 0
    assert accounting == {
        "host_result_bytes": host,
        "trajectory_device_buffer_bytes": buffer,
        "trajectory_pinned_staging_bytes": 256 if mode == "chunked" else 0,
        "trajectory_retained_clone_bytes": clones,
        "trajectory_concatenation_bytes": concat,
        "trajectory_logical_peak_bytes": buffer + clones + concat,
    }
    if mode == "legacy":
        assert metadata == {"num_envs": 4, "device": "cuda:0"}


@pytest.mark.gpu
def test_gpu_benchmark_resolves_modes_and_replays_cycles(gpu_device):
    ns = _gpu_benchmark_namespace()
    for stochastic in (False, True):
        runner = ns["Runner"](ns["Workload"]("constrained_economic_sku_classes", 2, 4, 2, stochastic))
        assert runner.lt._config.mode == ("stochastic" if stochastic else "fixed")
        for complete in (False, True):
            runner.prepare()
            runner.cycle(complete)
            inventory = runner.state.inventory.clone()
            pipeline = runner.state.pipeline.clone()
            costs = runner.state.cumulative_cost.clone()
            runner.prepare()
            runner.cycle(complete)
            torch.testing.assert_close(runner.state.inventory, inventory, rtol=0, atol=0)
            torch.testing.assert_close(runner.state.pipeline, pipeline, rtol=0, atol=0)
            torch.testing.assert_close(runner.state.cumulative_cost, costs, rtol=0, atol=0)


@pytest.mark.gpu
def test_gpu_benchmark_pipeline_overrides_survive_repeated_multicycle_resets(gpu_device, monkeypatch):
    ns = _gpu_benchmark_namespace()
    from inventory_lab.sim import transition

    runner = ns["Runner"](ns["Workload"]("constrained_economic_sku_classes", 2, 4, 5, depth=3))
    assert runner.matched_demand is None
    assert runner.matched_lead_times is None
    runner.prepare_matched_inputs()
    expected_demand = runner.matched_demand.clone()
    expected_lead_times = runner.matched_lead_times.clone()
    snapshots = []
    for implementation in (
        transition._advance_pipeline, ns["reference_advance_pipeline"], transition._advance_pipeline
    ):
        runner.prepare()
        torch.testing.assert_close(runner.matched_demand, expected_demand, rtol=0, atol=0)
        with monkeypatch.context() as patcher:
            patcher.setattr(transition, "_advance_pipeline", implementation)
            runner.cycle(True, matched_inputs=True)
        # Within-cycle reset must also restore the nonzero demand fixture.
        torch.testing.assert_close(runner.state.demand, expected_demand, rtol=0, atol=0)
        torch.testing.assert_close(runner.state.cumulative_demand, 5 * expected_demand, rtol=0, atol=0)
        torch.testing.assert_close(runner.matched_lead_times, expected_lead_times, rtol=0, atol=0)
        snapshots.append({key: value.clone() for key, value in vars(runner.state).items()
                          if isinstance(value, torch.Tensor)})
    torch.testing.assert_close(snapshots[0], snapshots[1], rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(snapshots[0], snapshots[2], rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("initial", [False, True])
def test_gpu_benchmark_pipeline_restores_determinism_on_failure(initial, monkeypatch):
    ns = _gpu_benchmark_namespace()
    scope = ns["benchmark_pipeline"].__globals__
    original = torch.are_deterministic_algorithms_enabled()
    original_warn = torch.is_deterministic_algorithms_warn_only_enabled()

    def ordinary(*args):
        assert torch.are_deterministic_algorithms_enabled() is initial
        return {}

    def paired(*args):
        assert torch.are_deterministic_algorithms_enabled()
        raise RuntimeError("paired measurement failed")

    monkeypatch.setitem(scope, "benchmark", ordinary)
    monkeypatch.setitem(scope, "_paired_pipeline", paired)
    try:
        torch.use_deterministic_algorithms(initial, warn_only=True)
        with pytest.raises(RuntimeError, match="paired measurement failed"):
            ns["benchmark_pipeline"](ns["Workload"]("constrained_economic_sku_classes", 2, 2, 2, depth=3), 5)
        assert torch.are_deterministic_algorithms_enabled() is initial
        assert torch.is_deterministic_algorithms_warn_only_enabled()
    finally:
        torch.use_deterministic_algorithms(original, warn_only=original_warn)


@pytest.mark.parametrize("chunk", [1, 3, 20])
@pytest.mark.parametrize("fields", [None, ("lead_times", "costs", "inventory", "actions")])
def test_chunked_trajectories_match_full_recording(device, chunk, fields):
    """Partial chunks/batches, warmup and three reset cycles retain owned values."""
    components = load_test_scenario_components("baseline", device=device)
    kwargs = dict(
        num_envs=2, num_episodes=5, episode_horizon=7, warmup_steps=2,
        graph=components.graph, device=device, policy=BaselineSSPolicy(components.graph),
        demand_sampler=components.demand_sampler, lead_time_module=components.lead_time_module,
        cost_module=components.cost_module, initial_inventory_template=components.initial_inventory_template,
        seeds=[10, 11, 12, 13, 14], store_trajectories=True,
    )
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        reference = run_rollout(**kwargs)
        actual = run_rollout(**kwargs, trajectory_chunk_size=chunk, trajectory_fields=fields)
        full_selected = run_rollout(**kwargs, trajectory_fields=fields)
        assert actual.trajectories is not None and reference.trajectories is not None
        expected_fields = tuple(name for name in reference.trajectories if fields is None or name in fields)
        assert tuple(actual.trajectories) == expected_fields
        saved = {name: value.clone() for name, value in actual.trajectories.items()}
        # Additional rollout and buffer reuse cannot alter returned CPU tensors.
        run_rollout(**kwargs, trajectory_chunk_size=1)
        assert reference.trajectories["actions"].abs().sum() > 0
        assert reference.trajectories["costs"].abs().sum() > 0
        for name, value in actual.trajectories.items():
            assert value.device.type == "cpu" and value.dtype == torch.float32
            torch.testing.assert_close(value, reference.trajectories[name], rtol=0, atol=0)
            torch.testing.assert_close(value, full_selected.trajectories[name], rtol=0, atol=0)
            torch.testing.assert_close(value, saved[name], rtol=0, atol=0)
        for expected, observed in zip(reference.episode_kpis, actual.episode_kpis, strict=True):
            for name in expected:
                torch.testing.assert_close(observed[name], expected[name], rtol=0, atol=0)
        assert actual.episode_seeds == reference.episode_seeds
        assert actual.metadata["random_stream_seeds"] == reference.metadata["random_stream_seeds"]
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


@pytest.mark.parametrize("fields,chunk,store", [
    ((), None, True), (("inventory", "inventory"), None, True),
    (("unknown",), None, True), (("inventory",), None, False),
    (None, 2, False), (None, 0, True), (None, -1, True),
    (None, True, True), (None, 1.5, True), ("inventory", None, True),
])
def test_trajectory_options_reject_invalid_inputs_before_allocation(fields, chunk, store):
    with pytest.raises(ValueError, match="trajectory"):
        run_rollout(num_envs=1, num_episodes=1, episode_horizon=1, device="cpu",
                    graph=None, policy=None, cost_module=None, demand_sampler=None, lead_time_module=None,
                    store_trajectories=store, trajectory_fields=fields, trajectory_chunk_size=chunk)


def test_recorder_storage_is_bounded_and_float32(device):
    from inventory_lab.sim._trajectory import TrajectoryRecorder

    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        records = [TrajectoryRecorder({"inventory": (3, 2)}, 2, horizon, episodes,
                                      torch.device(device), 3)
                   for horizon, episodes in ((7, 5), (70, 50))]
        assert records[0].device_storage_bytes == records[1].device_storage_bytes
        assert records[0].pinned_storage_bytes == records[1].pinned_storage_bytes
        for recorder in records:
            assert recorder.outputs["inventory"].dtype == torch.float32
            assert recorder.outputs["inventory"].device.type == "cpu"
            assert recorder.buffers["inventory"].dtype == torch.float32
            for period in range(7):
                recorder.record("inventory", period, torch.full((2, 3, 2), period, device=device))
                recorder.boundary(period, 0, 2)
            # First two full chunks have been completed; read CPU without a sync.
            for period in range(6):
                torch.testing.assert_close(recorder.outputs["inventory"][:2, period],
                                           torch.full((2, 3, 2), period, dtype=torch.float32), rtol=0, atol=0)
    finally:
        torch.set_default_dtype(old)


def test_chunked_recorder_does_not_retain_action_autograd_graph():
    from inventory_lab.sim._trajectory import TrajectoryRecorder

    recorder = TrajectoryRecorder({"actions": (2,)}, 1, 2, 1, torch.device("cpu"), 1)
    actions = torch.ones(1, 2, requires_grad=True) * 2
    for period in range(2):
        recorder.record("actions", period, actions)
        recorder.boundary(period, 0, 1)
    output = recorder.finish()["actions"]
    assert output.grad_fn is None
    torch.testing.assert_close(output, torch.full((1, 2, 2), 2.0))
