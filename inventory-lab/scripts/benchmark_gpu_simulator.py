# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded CUDA benchmark; raw timings/profiles belong outside the repository."""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import subprocess
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

from inventory_lab.config import load_scenario_components
from inventory_lab.config.lead_time import ActualLeadTimeConfig
from inventory_lab.config.policy import ObservationConstructionConfig
from inventory_lab.envs.observations import build_obs
from inventory_lab.policies.baseline_ss import BaselineSSPolicy
from inventory_lab.sim import transition
from inventory_lab.sim.buffers import StepBuffers
from inventory_lab.sim.kpi import compute_episode_kpis
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.rollout import RolloutResult, run_rollout
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step


@dataclass(frozen=True)
class Workload:
    scenario: str
    batch: int
    episodes: int
    horizon: int
    stochastic: bool = False
    depth: int | None = None
    trajectories: bool = False
    trajectory_chunk_size: int | None = None
    trajectory_fields: tuple[str, ...] | None = None


def workloads(suite: str) -> list[Workload]:
    if suite == "execution":
        return [
            w
            for scenario in ("constrained_economic_sku_classes",)
            for w in (
                *[Workload(scenario, b, 32 if b <= 32 else 512, 8) for b in (1, 8, 32, 128, 512)],
                Workload(scenario, 32, 32, 64),
                Workload(scenario, 32, 32, 8, True),
                Workload(scenario, 32, 32, 64, True),
            )
        ]
    if suite == "pipeline":
        return [
            Workload("constrained_economic_sku_classes", b, b, 8, depth=d) for b in (32, 128, 512) for d in (1, 8, 32)
        ]
    if suite == "trajectories":
        return [
            Workload(
                "constrained_economic_sku_classes",
                32,
                e,
                h,
                trajectories=t,
                trajectory_chunk_size=c,
                trajectory_fields=f,
            )
            for e in (32, 128)
            for h in (8, 64)
            for t, c, f in (
                (False, None, None),
                (True, None, None),
                (True, 4, None),
                (True, 4, ("inventory", "actions")),
            )
        ]
    raise ValueError(f"Unknown suite: {suite}")


def summarize(samples: list[dict[str, float | int]], steps: int) -> dict[str, Any]:
    walls = [float(s["wall_seconds"]) for s in samples]
    median = statistics.median(walls)
    return {
        "samples": samples,
        "median_wall_seconds": median,
        "relative_spread": (max(walls) - min(walls)) / median,
        "median_environment_steps_per_second": steps / median,
        "median_device_seconds": statistics.median(float(s["device_seconds"]) for s in samples),
        "peak_allocated_bytes": max(s["peak_allocated_bytes"] for s in samples),
        "peak_reserved_bytes": max(s["peak_reserved_bytes"] for s in samples),
    }


def measure(fn: Any) -> dict[str, float | int]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    t0 = time.perf_counter()
    start.record()
    result = fn()
    end.record()
    end.synchronize()
    wall = time.perf_counter() - t0
    record = {
        "wall_seconds": wall,
        "device_seconds": start.elapsed_time(end) / 1000,
        "allocated_before_bytes": allocated,
        "reserved_before_bytes": reserved,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    if isinstance(result, RolloutResult):
        record.update(trajectory_accounting(result))
    # Keep outputs alive through event completion and memory accounting.
    del result
    return record


def trajectory_accounting(result: RolloutResult) -> dict[str, int]:
    """Logical CUDA capacities, independently of measured allocator peaks.

    Default results preserve legacy metadata. Reconstruct their full-batch
    buffer from returned field dimensions, even when fewer episodes than the
    allocated batch are collected. Retained clones contain only collected rows.
    """
    tensors = result.trajectories or {}
    host = sum(t.numel() * t.element_size() for t in tensors.values())
    cuda = torch.device(result.metadata["device"]).type == "cuda"
    chunked = result.metadata.get("trajectory_chunk_size") is not None
    buffer = pinned = clones = concat = 0
    if tensors and cuda:
        if chunked:
            buffer = int(result.metadata["trajectory_device_buffer_bytes"])
            pinned = int(result.metadata["trajectory_pinned_staging_bytes"])
        else:
            buffer = int(result.metadata["num_envs"]) * sum(
                math.prod(t.shape[1:]) * t.element_size() for t in tensors.values()
            )
            clones = host
            concat = max(t.numel() * t.element_size() for t in tensors.values())
    return {
        "host_result_bytes": host,
        "trajectory_device_buffer_bytes": buffer,
        "trajectory_pinned_staging_bytes": pinned,
        "trajectory_retained_clone_bytes": clones,
        "trajectory_concatenation_bytes": concat,
        "trajectory_logical_peak_bytes": buffer + clones + concat,
    }


class Runner:
    def __init__(self, workload: Workload):
        self.w = workload
        self.c = load_scenario_components(workload.scenario, device="cuda:0")
        self.lt = self.c.lead_time_module
        # Benchmark-only fixed/Normal variants preserve each resolved lane mean.
        # Construct a fresh law so categorical PMF fields cannot leak into it.
        std = 1.0 if workload.stochastic else 0.0
        means = self.lt.mu_e.detach().cpu().tolist()
        raw = dict(
            mode="stochastic" if workload.stochastic else "fixed",
            family="normal" if workload.stochastic else "deterministic",
            bucket_semantics="discrete_arrival_buckets",
            integer_projection=self.lt._config.integer_projection,
            sampling_scope=self.lt._config.sampling_scope,
            clamp_min=self.lt.clamp_min,
            clamp_max=self.lt.clamp_max,
            edge_groups={group: {"mean": 1.0, "std": std}
                         for group in self.lt._config.edge_groups},
            edge_overrides={edge_id: {"mean": means[index], "std": std}
                            for edge_id, index in self.c.graph.edge_id_to_idx.items()},
        )
        if workload.depth is not None:
            raw.update(clamp_max=workload.depth, clamp_min=1)
            for group in raw["edge_groups"].values():
                group["mean"] = float(workload.depth)
            raw["edge_overrides"] = {}
        self.lt = LeadTimeModule(ActualLeadTimeConfig.model_validate(raw), self.c.graph, "cuda:0")
        self.policy = BaselineSSPolicy(self.c.graph)
        self.state = SimState.zeros(
            workload.batch, self.c.graph, self.lt.L_max, "cuda:0", self.c.initial_inventory_template
        )
        self.buffers = StepBuffers.create(workload.batch, self.c.graph, self.lt.L_max, "cuda:0")
        self.mask = torch.ones(workload.batch, dtype=torch.bool, device="cuda:0")
        self.pipe = torch.zeros_like(self.state.inventory)
        self.obs_config = ObservationConstructionConfig(time_scale_steps=workload.horizon)
        self.actions = torch.ones(workload.batch, self.c.graph.num_actions, device="cuda:0")
        self.generator = torch.Generator(device="cuda:0")
        self.observer = build_obs
        self.matched_demand: torch.Tensor | None = None
        self.matched_lead_times: torch.Tensor | None = None

    def prepare_matched_inputs(self) -> None:
        """Allocate paired overrides outside timing, only for pipeline comparisons."""
        workload = self.w
        self.matched_demand = torch.arange(
            self.state.demand.numel(), device="cuda:0", dtype=torch.float32
        ).reshape_as(self.state.demand).remainder(7)
        self.matched_lead_times = torch.arange(
            workload.batch * self.c.graph.num_edges * self.c.graph.num_skus,
            device="cuda:0",
        ).reshape(workload.batch, self.c.graph.num_edges, self.c.graph.num_skus).remainder(self.lt.L_max) + 1

    def reset_state(self) -> None:
        self.state.reset(self.mask)
        # step exposes demand_override as state.demand; reset clears that alias.
        # Recreate the fixture values after each reset, before any timed step.
        if self.matched_demand is not None:
            self.matched_demand.copy_(torch.arange(
                self.matched_demand.numel(), device="cuda:0", dtype=torch.float32
            ).reshape_as(self.matched_demand).remainder(7))

    def prepare(self) -> None:
        self.reset_state()
        self.generator.manual_seed(42)
        resolve_policy_inputs(self.state, self.c.graph, self.c.demand_sampler, self.lt, self.c.cost_module)

    def cycle(self, complete: bool, profile: bool = False, matched_inputs: bool = False) -> Any:
        def scope(name: str) -> Any:
            return torch.profiler.record_function("benchmark." + name) if profile else nullcontext()

        result = None
        for cycle in range(self.w.episodes // self.w.batch):
            if cycle:
                with scope("reset"):
                    self.reset_state()
                    resolve_policy_inputs(self.state, self.c.graph, self.c.demand_sampler, self.lt, self.c.cost_module)
            for _ in range(self.w.horizon):
                actions = self.actions
                if complete:
                    with scope("policy"):
                        resolve_policy_inputs(
                            self.state, self.c.graph, self.c.demand_sampler, self.lt, self.c.cost_module
                        )
                        actions = self.policy(self.state)
                with scope("transition"):
                    step(
                        self.state,
                        actions,
                        self.c.graph,
                        self.c.demand_sampler,
                        self.lt,
                        self.w.horizon,
                        self.c.cost_module,
                        generator=self.generator,
                        buffers=self.buffers,
                        demand_override=self.matched_demand if matched_inputs else None,
                        lead_time_override=self.matched_lead_times if matched_inputs else None,
                    )
                if complete:
                    with scope("observation"):
                        result = self.observer(self.state, self.c.graph, self.obs_config, pipe_buffer=self.pipe)
            if complete:
                with scope("kpi"):
                    kpis = compute_episode_kpis(self.state, self.c.graph)
                with scope("materialization"):
                    # Explicit host result boundary, including transfer completion.
                    result = {key: value.cpu() for key, value in kpis.items()}
        return result

    def rollout(self) -> Any:
        return run_rollout(
            num_envs=self.w.batch,
            episode_horizon=self.w.horizon,
            device="cuda:0",
            graph=self.c.graph,
            policy=self.policy,
            cost_module=self.c.cost_module,
            demand_sampler=self.c.demand_sampler,
            lead_time_module=self.lt,
            num_episodes=self.w.episodes,
            seeds=list(range(self.w.episodes)),
            initial_inventory_template=self.c.initial_inventory_template,
            store_trajectories=self.w.trajectories,
            trajectory_chunk_size=self.w.trajectory_chunk_size,
            trajectory_fields=self.w.trajectory_fields,
        )


def benchmark(w: Workload, repeats: int, suite: str) -> dict[str, Any]:
    torch.cuda.empty_cache()
    t0 = time.perf_counter()
    runner = Runner(w)
    torch.cuda.synchronize()
    result: dict[str, Any] = {
        "workload": asdict(w),
        "construction_seconds": time.perf_counter() - t0,
        "resolved_depth": runner.lt.L_max,
        "resolved_lead_time_config": runner.lt._config.model_dump(),
        "modes": {},
    }
    modes = ("rollout",) if suite == "trajectories" else ("simulator_only", "complete", "rollout")
    for mode in modes:
        fn = runner.rollout if mode == "rollout" else lambda complete=mode == "complete": runner.cycle(complete)
        runner.prepare()
        cold = measure(fn)
        samples = []
        for _ in range(repeats):
            runner.prepare()
            samples.append(measure(fn))
        result["modes"][mode] = {"cold": cold, **summarize(samples, w.episodes * w.horizon)}
    return result


def reference_advance_pipeline(
    pipeline: torch.Tensor, shipments: torch.Tensor, bucket_idx: torch.Tensor, scratch: torch.Tensor
) -> None:
    """Previous dense buffered algorithm, solely a benchmark comparison oracle."""
    scratch.zero_()
    scratch[..., :-1].copy_(pipeline[..., 1:])
    scratch.scatter_add_(3, bucket_idx, shipments.unsqueeze(-1))
    scratch.clamp_(min=0.0)
    pipeline.copy_(scratch)


def benchmark_pipeline(w: Workload, repeats: int) -> dict[str, Any]:
    """Compare dense algorithms on identical overrides, including whole cycles."""
    result = benchmark(w, repeats, "pipeline")
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        # Identical kernels in both variants; avoids atomic reduction variability
        # at request/acceptance diagnostic thresholds. Ordinary modes above keep
        # the caller's setting and are not directly comparable to these timings.
        torch.use_deterministic_algorithms(True)
        return _paired_pipeline(w, repeats, result)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def _paired_pipeline(w: Workload, repeats: int, result: dict[str, Any]) -> dict[str, Any]:
    runner = Runner(w)
    runner.prepare_matched_inputs()
    result["paired_deterministic_algorithms"] = True
    implementations = {"whole_zero_reference": reference_advance_pipeline, "tail_zero": transition._advance_pipeline}
    paired: dict[str, Any] = {}
    for mode in ("simulator_only", "complete", "rollout"):
        fn = (runner.rollout if mode == "rollout"
              else lambda complete=mode == "complete": runner.cycle(complete, matched_inputs=True))
        samples: dict[str, list[dict[str, float | int]]] = {name: [] for name in implementations}
        cold = {}
        snapshots = {}
        for name, implementation in implementations.items():
            with patch.object(transition, "_advance_pipeline", implementation):
                runner.prepare()
                cold[name] = measure(fn)
                # Synthetic modes expose state for exact matched-input parity.
                if mode != "rollout":
                    snapshots[name] = {
                        key: value.cpu().clone() for key, value in vars(runner.state).items()
                        if isinstance(value, torch.Tensor)
                    }
        if mode != "rollout":
            for key in snapshots["tail_zero"]:
                torch.testing.assert_close(
                    snapshots["tail_zero"][key], snapshots["whole_zero_reference"][key],
                    rtol=1e-5 if snapshots["tail_zero"][key].is_floating_point() else 0,
                    atol=1e-4 if snapshots["tail_zero"][key].is_floating_point() else 0
                )
        del snapshots
        for repeat in range(repeats):
            # Alternate order to limit drift bias; each variant resets identically.
            for name in list(implementations)[::1 if repeat % 2 == 0 else -1]:
                with patch.object(transition, "_advance_pipeline", implementations[name]):
                    runner.prepare()
                    samples[name].append(measure(fn))
        paired[mode] = {
            name: {"cold": cold[name], **summarize(values, w.episodes * w.horizon)} for name, values in samples.items()
        }
    result["paired_algorithms"] = paired
    result["paired_input_contract"] = (
        "synthetic modes: explicit arange%7 demand and arange%depth+1 lead-time tensors; "
        "rollout: identical production episode seeds and fixed lead-time configuration"
    )
    pipeline, scratch = runner.state.pipeline, runner.buffers.new_pipeline
    operations = {
        "whole_zero": lambda: scratch.zero_(),
        "tail_zero": lambda: scratch[..., -1].zero_(),
        "shift_prefix": lambda: scratch[..., :-1].copy_(pipeline[..., 1:]),
        "copy_back": lambda: pipeline.copy_(scratch),
        "reduce_depth": lambda: pipeline.sum(dim=-1),
    }
    stages = {}
    iterations = 64
    for name, operation in operations.items():
        def repeated(operation: Any = operation) -> Any:
            output = None
            for _ in range(iterations):
                output = operation()
            return output
        measure(repeated)
        stages[name] = {
            "operations_per_sample": iterations, **summarize([measure(repeated) for _ in range(repeats)], iterations)
        }
    result["pipeline_operations"] = stages
    result["zero_requested_bytes_per_step"] = {
        "whole_zero_reference": pipeline.numel() * pipeline.element_size(),
        "tail_zero": pipeline[..., -1].numel() * pipeline.element_size(),
        "note": "logical stores only; strided tail clearing does not imply equal DRAM traffic savings",
    }
    return result


def profile_workload(w: Workload, output: Path) -> list[dict[str, Any]]:
    runner = Runner(w)
    runner.prepare()
    runner.cycle(True)
    runner.prepare()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as profiler:
        runner.cycle(True, profile=True)
    profiler.export_chrome_trace(str(output))
    return [
        {
            "name": event.key,
            "device_type": str(event.device_type),
            "calls": event.count,
            "cpu_total_us": event.cpu_time_total,
            "self_cpu_us": event.self_cpu_time_total,
            "device_total_us": event.device_time_total,
            "self_device_us": event.self_device_time_total,
        }
        for event in profiler.key_averages()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("execution", "pipeline", "trajectories"), required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 5:
        parser.error("--repeats must be at least 5")
    if not torch.cuda.is_available():
        parser.error("CUDA is required; a CPU run is not performance evidence")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    properties = torch.cuda.get_device_properties(0)
    report: dict[str, Any] = {
        "suite": args.suite,
        "repeats": args.repeats,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": properties.name,
        "gpu_uuid": str(properties.uuid),
        "synthetic_cycle_seed": 42,
        "rollout_episode_seeds": "range(episodes); production named streams",
        "timing_contract": ("CUDA event span includes host submission gaps; profiler kernel attribution is separate"),
        "cycle_contract": (
            "shared generator; simulator_only uses unit requests; "
            "complete uses baseline SS, observations, CPU KPIs; "
            "not matched across modes"
        ),
        "source_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "workloads": [],
        "profiles": {},
    }
    for w in workloads(args.suite):
        try:
            row = (benchmark_pipeline(w, args.repeats) if args.suite == "pipeline"
                   else benchmark(w, args.repeats, args.suite))
        except torch.cuda.OutOfMemoryError as exc:
            row = {"workload": asdict(w), "status": "out_of_memory", "error": str(exc)}
            torch.cuda.empty_cache()
        report["workloads"].append(row)
        (args.output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(row), flush=True)
    for scenario in ("constrained_economic_sku_classes",):
        report["profiles"][scenario] = profile_workload(
            Workload(scenario, 32, 64, 8), args.output_dir / f"{scenario}-trace.json"
        )
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
