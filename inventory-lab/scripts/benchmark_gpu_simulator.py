"""Bounded CUDA benchmark; raw timings/profiles belong outside the repository."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from inventory_lab.config import load_scenario_components
from inventory_lab.config.lead_time import ActualLeadTimeConfig
from inventory_lab.config.policy import ObservationConstructionConfig
from inventory_lab.envs.observations import build_obs
from inventory_lab.policies.dynamic_ss import DynamicSSPolicy
from inventory_lab.sim.buffers import StepBuffers
from inventory_lab.sim.kpi import compute_episode_kpis
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.rollout import run_rollout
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


def workloads(suite: str) -> list[Workload]:
    if suite == "execution":
        return [
            w
            for scenario in ("baseline", "ts1")
            for w in (
                *[Workload(scenario, b, 32 if b <= 32 else 512, 8) for b in (1, 8, 32, 128, 512)],
                Workload(scenario, 32, 32, 64),
                Workload(scenario, 32, 32, 8, True),
                Workload(scenario, 32, 32, 64, True),
            )
        ]
    if suite == "pipeline":
        return [Workload("ts1", b, b, 8, depth=d) for b in (32, 128, 512) for d in (1, 8, 32)]
    if suite == "trajectories":
        return [Workload("ts1", 32, e, h, trajectories=t) for e in (32, 128) for h in (8, 64) for t in (False, True)]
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
    # Keep outputs alive through event completion and memory accounting.
    del result
    return record


class Runner:
    def __init__(self, workload: Workload):
        self.w = workload
        self.c = load_scenario_components(workload.scenario, device="cuda:0")
        self.lt = self.c.lead_time_module
        raw = self.lt._config.model_dump()
        raw.update(
            mode="stochastic" if workload.stochastic else "fixed",
            family="normal" if workload.stochastic else "deterministic",
        )
        for group in raw["edge_groups"].values():
            group["std"] = 1.0 if workload.stochastic else 0.0
        for override in raw["edge_overrides"].values():
            override["std"] = 1.0 if workload.stochastic else 0.0
        if workload.depth is not None:
            raw.update(clamp_max=workload.depth, clamp_min=1)
            for group in raw["edge_groups"].values():
                group["mean"] = float(workload.depth)
            raw["edge_overrides"] = {}
        self.lt = LeadTimeModule(ActualLeadTimeConfig.model_validate(raw), self.c.graph, "cuda:0")
        self.policy = DynamicSSPolicy(self.c.graph)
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

    def prepare(self) -> None:
        self.state.reset(self.mask)
        self.generator.manual_seed(42)
        resolve_policy_inputs(self.state, self.c.graph, self.c.demand_sampler, self.lt, self.c.cost_module)

    def cycle(self, complete: bool, profile: bool = False) -> Any:
        def scope(name: str) -> Any:
            return torch.profiler.record_function("benchmark." + name) if profile else nullcontext()

        result = None
        for cycle in range(self.w.episodes // self.w.batch):
            if cycle:
                with scope("reset"):
                    self.state.reset(self.mask)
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
            "complete uses DynamicSS, observations, CPU KPIs; "
            "not matched across modes"
        ),
        "source_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "workloads": [],
        "profiles": {},
    }
    for w in workloads(args.suite):
        try:
            row = benchmark(w, args.repeats, args.suite)
        except torch.cuda.OutOfMemoryError as exc:
            row = {"workload": asdict(w), "status": "out_of_memory", "error": str(exc)}
            torch.cuda.empty_cache()
        report["workloads"].append(row)
        (args.output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(row), flush=True)
    for scenario in ("baseline", "ts1"):
        report["profiles"][scenario] = profile_workload(
            Workload(scenario, 32, 64, 8), args.output_dir / f"{scenario}-trace.json"
        )
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
