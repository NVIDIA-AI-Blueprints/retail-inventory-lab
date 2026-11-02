# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native transition adapter with explicit finite terminals and bounded evidence."""

from __future__ import annotations

import hashlib
import json
import math
import resource
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from inventory_lab.config.scenario import ScenarioComponents
from inventory_lab.sim.buffers import StepBuffers
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.kpi import compute_episode_kpis
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.randomness import derive_rollout_group_seed, make_named_generator
from inventory_lab.sim.state import SimState
from inventory_lab.sim.transition import step
from policy import initial_state


def write_json(path: Path, value: object) -> None:
    """Write finite JSON evidence, creating its parent directory if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class Collector:
    """Native simulator steps; the learner alone decides when to reset."""

    def __init__(
        self,
        components: ScenarioComponents,
        labels: Sequence[int],
        *,
        hash_streams: bool = False,
    ) -> None:
        """Start one ordered group using native named exogenous generators."""
        self.c = components
        self.labels = list(labels)
        self.state = initial_state(components, len(labels))
        self.buffers = StepBuffers.create(
            len(labels),
            components.graph,
            components.lead_time_module.L_max,
            components.graph.device,
        )
        self.day = 0
        self.seed = derive_rollout_group_seed(self.labels, len(labels))
        self.demand_rng = make_named_generator(
            self.seed, "demand", components.graph.device
        )
        self.lead_rng = make_named_generator(
            self.seed, "actual_lead_time", components.graph.device
        )
        self.streams = (
            {k: hashlib.sha256() for k in ("demand", "lead_time")}
            if hash_streams
            else {}
        )
        self.max_cost_error = 0.0

    @torch.no_grad()
    def advance(
        self, action: torch.Tensor, *, detailed: bool = True
    ) -> torch.Tensor | None:
        """Apply native transition and return negative all-node per-SKU cost /100."""
        if self.day >= 425:
            raise ValueError("Finite episode ended; explicit reset required")
        if not torch.isfinite(action).all() or (action < 0).any():
            raise FloatingPointError("Invalid request before native transition")
        c = self.c
        batch = len(self.labels)
        demand = c.demand_sampler.sample(
            batch, generator=self.demand_rng, out=self.buffers.demand_noise
        )
        lead = c.lead_time_module.sample(
            batch, generator=self.lead_rng, out=self.buffers.lead_time_noise
        )
        if self.streams:
            self.streams["demand"].update(demand.cpu().numpy().tobytes())
            self.streams["lead_time"].update(lead.cpu().numpy().tobytes())
        reward = step(
            self.state,
            action,
            c.graph,
            c.demand_sampler,
            c.lead_time_module,
            425,
            c.cost_module,
            demand_override=demand,
            lead_time_override=lead,
            buffers=self.buffers,
        )
        if not all(
            torch.isfinite(v).all()
            for v in (
                reward,
                self.state.inventory,
                self.state.pipeline,
                self.state.costs,
                self.state.realized_shipments,
            )
        ):
            raise FloatingPointError("Nonfinite native reward, state, shipment or cost")
        self.day += 1
        resolve_policy_inputs(
            self.state, c.graph, c.demand_sampler, c.lead_time_module, c.cost_module
        )
        if not detailed:
            return None
        detail = CostModule.compute_detailed(
            self.state.inventory,
            self.state.lost_sales,
            self.state.realized_shipments,
            c.graph,
            c.cost_module.actual_parameters,
        )
        sku = detail.sum((1, 3))
        torch.testing.assert_close(sku.sum(1), -reward, rtol=2e-6, atol=0.01)
        torch.testing.assert_close(
            detail.sum((1, 2)), self.state.costs, rtol=2e-6, atol=0.01
        )
        return -sku / 100 if self.day > 60 else torch.zeros_like(sku)

    def hashes(self) -> dict[str, str]:
        """Return actual exogenous hashes in step, row, edge/retailer, SKU order."""
        return {key: value.hexdigest() for key, value in self.streams.items()}


@torch.no_grad()
def evaluate(
    c: ScenarioComponents,
    policy: Callable[[SimState], torch.Tensor],
    labels: list[int],
    output: Path,
    *,
    days: int = 425,
    warmup: int = 60,
    diagnostics: bool = False,
) -> dict[str, float]:
    """Evaluate ordered pairs with native KPI counters and compact stream evidence.

    Scalars use native episode tensors. The canonical final evaluator independently
    checks all aggregate fields against run_scenario_evaluation before publication.
    """
    output.mkdir(parents=True, exist_ok=False)
    if len(labels) % 2 or days <= warmup or days > 425:
        raise ValueError("Require complete ordered pairs and a valid finite window")
    started = time.monotonic()
    rows = []
    groups = []
    for start in range(0, len(labels), 2):
        col = Collector(c, labels[start : start + 2], hash_streams=True)
        route_sum = torch.zeros(
            2, c.graph.num_actions, device=c.graph.device, dtype=torch.float64
        )
        route_square = torch.zeros_like(route_sum)
        late_start = max(warmup, days - 125)
        snapshots = {}
        startup = {}
        for day in range(days):
            if day == warmup:
                if diagnostics:
                    startup = {
                        key: value.cpu().clone()
                        for key, value in compute_episode_kpis(
                            col.state, c.graph
                        ).items()
                    }
                col.state.reset_metrics()
            if diagnostics and day == late_start:
                snapshots = {
                    key: value.clone()
                    for key, value in compute_episode_kpis(col.state, c.graph).items()
                    if key
                    in (
                        "total_cost",
                        "cost_by_component",
                        "cumulative_demand_by_node_sku",
                        "cumulative_lost_sales_by_node_sku",
                        "measured_step_count",
                    )
                }
                snapshots["stockout_steps"] = col.state.stockout_steps.clone()
            request = policy(col.state)
            if not torch.isfinite(request).all() or (request < 0).any():
                raise ValueError("Invalid requested actions")
            col.advance(request, detailed=False)
            if diagnostics and day >= warmup:
                route_sum += request
                route_square += request.double().square()
        kpis = compute_episode_kpis(col.state, c.graph)
        if not (kpis["measured_step_count"] == days - warmup).all():
            raise ValueError("Incomplete native measured windows")
        scalars = {
            key: value.cpu()
            for key, value in kpis.items()
            if value.ndim == 1 and value.numel() == 2
        }
        for row in range(2):
            rows.append(
                {
                    "label": labels[start + row],
                    **{key: float(value[row]) for key, value in scalars.items()},
                }
            )
        group = {
            "labels": col.labels,
            "group_seed": col.seed,
            "stream_hashes": col.hashes(),
        }
        groups.append(group)
        if diagnostics:
            torch.save(
                {
                    "native_kpis": {key: value.cpu() for key, value in kpis.items()},
                    "startup_kpis": startup,
                    "late_start_counters": {
                        key: value.cpu() for key, value in snapshots.items()
                    },
                    "final_stockout_steps": col.state.stockout_steps.cpu(),
                    "request_sum": route_sum.cpu(),
                    "request_sum_squares": route_square.cpu(),
                },
                output / f"group-{start // 2:04d}.pt",
            )
        write_json(
            output / "progress.json",
            {"episodes": len(rows), "seconds": time.monotonic() - started},
        )
    costs = torch.tensor([row["total_cost"] for row in rows], dtype=torch.float64)
    threshold = costs.sort().values[math.ceil(0.95 * len(costs)) - 1]
    metrics = {
        "mean_total_cost": float(costs.mean()),
        "mean_fill_rate_percentage": sum(row["fill_rate"] for row in rows)
        / len(rows)
        * 100,
        "mean_service_level_percentage": sum(row["service_level"] for row in rows)
        / len(rows)
        * 100,
        "total_cost_std": float(costs.std()),
        "cvar_95_total_cost": float(
            threshold + (costs - threshold).clamp_min(0).mean() / 0.05
        ),
    }
    write_json(output / "metrics.json", metrics)
    write_json(output / "episodes.json", rows)
    write_json(output / "groups.json", groups)
    write_json(
        output / "completion.json",
        {
            "episodes": len(rows),
            "days": days,
            "warmup": warmup,
            "device": str(c.graph.device),
            "seconds": time.monotonic() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_gpu_bytes": torch.cuda.max_memory_allocated()
            if c.graph.device.type == "cuda"
            else 0,
        },
    )
    return metrics
