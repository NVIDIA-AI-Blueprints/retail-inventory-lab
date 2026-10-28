# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native 180-day warmup and 365-day matched trajectory evaluation."""

from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from inventory_lab.config.scenario import ScenarioComponents
from inventory_lab.sim.kpi import compute_episode_kpis
from inventory_lab.sim.randomness import RANDOMNESS_CONTRACT_VERSION
from inventory_lab.sim.state import SimState

from .artifacts import write_json
from .collector import NativeCollector
from .features import Projection

METRIC_FIELDS = (
    "cumulative_cost",
    "cumulative_costs_by_component",
    "cumulative_lost_sales",
    "cumulative_demand",
    "stockout_steps",
    "cumulative_inventory",
    "measured_step_count",
    "cumulative_on_hand_units",
    "cumulative_pipeline_units",
    "cumulative_requested_quantity",
    "cumulative_accepted_quantity",
    "positive_requested_action_lines",
    "positive_accepted_action_lines",
    "constraint_binding_action_lines",
)


@torch.no_grad()
def evaluate(
    components: ScenarioComponents,
    projection: Projection,
    policy: Callable[[SimState], torch.Tensor],
    seeds: Sequence[int],
    output: Path,
    *,
    warmup: int = 180,
    measurement: int = 365,
) -> dict[str, object]:
    """Preserve ordered groups of 32, physical warmup state, and native KPI truth.

    Every native demand and actual lead draw is hashed in call order. Detailed
    native costs and retailer/SKU KPI tensors support paired and slow-SKU audits.
    Smaller day counts are execution smoke only and must be explicitly recorded.
    """
    if warmup + measurement > 545 or measurement <= 0:
        raise ValueError("Evaluation must fit the original 545-day episode")
    output.mkdir(parents=True, exist_ok=False)
    device = components.graph.device
    streams = {name: hashlib.sha256() for name in ["demand", "lead_time"]}
    rows = []
    audits = []
    all_kpis = []
    late_kpis = []
    startup_kpis = []
    attributions = []
    route_stats = []
    stock = []
    for begin in range(0, len(seeds), 32):
        group = list(seeds[begin : begin + 32])
        collector = NativeCollector(components, projection, group)
        count = len(group)
        attribution = torch.zeros(
            count,
            components.graph.num_nodes,
            2000,
            5,
            device=device,
            dtype=torch.float64,
        )
        routes = torch.zeros(count, 2000, 12, 4, device=device, dtype=torch.float64)
        pipeline = torch.zeros(count, 2000, device=device, dtype=torch.float64)
        measured_native = torch.zeros(count, 5, device=device, dtype=torch.float64)
        measured_total = torch.zeros(count, device=device, dtype=torch.float64)
        late_start = None
        for day in range(warmup + measurement):
            if day == warmup:
                startup_kpis.append(
                    {
                        key: value.cpu()
                        for key, value in compute_episode_kpis(
                            collector.state, components.graph
                        ).items()
                        if value.ndim >= 1
                    }
                )
                physical = {
                    key: getattr(collector.state, key).clone()
                    for key in ["inventory", "pipeline", "time_step"]
                }
                collector.state.reset_metrics()
                for key, value in physical.items():
                    if not torch.equal(value, getattr(collector.state, key)):
                        raise RuntimeError(
                            f"Metric reset changed physical state: {key}"
                        )
            if measurement >= 125 and day == warmup + measurement - 125:
                late_start = {
                    key: getattr(collector.state, key).clone() for key in METRIC_FIELDS
                }
            request = policy(collector.state)
            if not torch.isfinite(request).all() or not (request >= 0).all():
                raise RuntimeError("Policy produced invalid shipment requests")
            _, detail, _, _ = collector.advance(request, stream=streams)
            if day >= warmup:
                attribution += detail.double()
                measured_native += collector.state.costs.double()
                measured_total += collector.state.costs.sum(1).double()
                canonical = projection.canonical(request)
                realized = projection.canonical(
                    collector.state.realized_shipments[
                        :, components.graph.action_edge, components.graph.action_sku
                    ]
                )
                routes += torch.stack(
                    [
                        canonical.double(),
                        realized.double(),
                        (canonical > 0).double(),
                        ((canonical - realized) > 1e-6).double(),
                    ],
                    -1,
                )
                pipeline += collector.state.pipeline.double().sum((1, 3))
        audit = collector.audit()
        audit["native_cumulative_vs_float64_sum_max"] = None
        torch.testing.assert_close(
            attribution.sum((1, 2)), measured_native, rtol=2e-6, atol=0.001
        )
        torch.testing.assert_close(
            attribution.sum((1, 2, 3)), measured_total, rtol=2e-6, atol=0.001
        )
        kpis = compute_episode_kpis(collector.state, components.graph)
        if late_start is not None:
            late_state = copy.copy(collector.state)
            for key, before in late_start.items():
                setattr(late_state, key, getattr(collector.state, key) - before)
            late_kpis.append(
                {
                    key: value.cpu()
                    for key, value in compute_episode_kpis(
                        late_state, components.graph
                    ).items()
                    if value.ndim >= 1
                }
            )
        if not (kpis["measured_step_count"] == measurement).all():
            raise RuntimeError("Incomplete evaluation episode")
        torch.testing.assert_close(
            attribution.sum((1, 2)),
            kpis["cost_by_component"].double(),
            rtol=2e-6,
            atol=0.001,
        )
        torch.testing.assert_close(
            attribution.sum((1, 2, 3)),
            kpis["total_cost"].double(),
            rtol=2e-6,
            atol=0.001,
        )
        audit["measured_native_total_max_absolute_error"] = float(
            (attribution.sum((1, 2, 3)) - kpis["total_cost"].double()).abs().max()
        )
        audits.append(audit)
        all_kpis.append(
            {key: value.cpu() for key, value in kpis.items() if value.ndim >= 1}
        )
        attributions.append(attribution.cpu())
        route_stats.append(routes.cpu())
        stock.append(
            torch.stack(
                [
                    collector.state.cumulative_inventory[
                        :, ~components.graph.supplier_mask
                    ]
                    .double()
                    .sum(1)
                    / measurement,
                    pipeline / measurement,
                ],
                -1,
            ).cpu()
        )
        for index, seed in enumerate(group):
            row = {
                "seed": seed,
                "group": begin // 32,
                "row": index,
                "group_size": count,
                "group_seed": collector.group_seed,
            }
            for key, value in kpis.items():
                if value.ndim == 1 and len(value) == count:
                    row[key] = float(value[index])
            rows.append(row)
        write_json(output / "episodes.partial.json", rows)
        print(
            f"evaluation {output.name}: {begin + count}/{len(seeds)} trajectories",
            flush=True,
        )
    combined = {
        key: torch.cat([group[key] for group in all_kpis]) for key in all_kpis[0]
    }
    costs = combined["total_cost"].double()
    demand = combined["cumulative_demand_by_node_sku"].double().sum((1, 2))
    lost = combined["cumulative_lost_sales_by_node_sku"].double().sum((1, 2))
    summary = {
        "count": len(rows),
        "mean_total_cost": float(costs.mean()),
        "mean_fill_rate_percentage": float(combined["fill_rate"].double().mean() * 100),
        "mean_service_level_percentage": float(
            combined["service_level"].double().mean() * 100
        ),
        "total_cost_std": float(costs.std(correction=1)),
        "cvar_95_total_cost": float(
            costs.topk(max(1, math.ceil(0.05 * len(costs)))).values.mean()
        ),
        "var_95_total_cost": float(
            costs.sort().values[math.ceil(0.95 * len(costs)) - 1]
        ),
        "component_means": combined["cost_by_component"].double().mean(0).tolist(),
        "pooled_fill_rate_percentage": float(100 * (1 - lost.sum() / demand.sum())),
        "mean_lost_units": float(lost.mean()),
        "mean_demand_units": float(demand.mean()),
        "mean_stockout_node_sku_days": float(
            combined["stockout_node_sku_days"].double().mean()
        ),
    }
    for key in [
        "average_on_hand_units",
        "average_pipeline_units",
        "total_requested_quantity",
        "total_accepted_quantity",
        "constraint_binding_frequency",
    ]:
        if key in combined:
            summary[key] = float(combined[key].double().mean())
    torch.save(
        {
            "kpis": combined,
            "late_kpis": {
                key: torch.cat([group[key] for group in late_kpis])
                for key in late_kpis[0]
            }
            if late_kpis
            else {},
            "startup_kpis": {
                key: torch.cat([group[key] for group in startup_kpis])
                for key in startup_kpis[0]
            }
            if startup_kpis
            else {},
            "costs_by_node_sku": torch.cat(attributions),
            "route_stats": torch.cat(route_stats),
            "average_sku_onhand_pipeline": torch.cat(stock),
            "seeds": list(seeds),
        },
        output / "details.pt",
    )
    write_json(output / "episodes.json", rows)
    write_json(output / "summary.json", summary)
    write_json(output / "accounting.json", audits)
    write_json(
        output / "streams.json",
        {key: value.hexdigest() for key, value in streams.items()},
    )
    write_json(
        output / "protocol.json",
        {
            "seeds": list(seeds),
            "groups": [
                list(seeds[index : index + 32]) for index in range(0, len(seeds), 32)
            ],
            "world_size": 1,
            "warmup": warmup,
            "measurement": measurement,
            "randomness_version": RANDOMNESS_CONTRACT_VERSION,
            "device": str(device),
        },
    )
    return summary
