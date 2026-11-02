# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native transitions and explicit pre-reset bootstrap observations.

Inventory Lab remains authoritative for dynamics, randomness, and costs.
The collector exposes detailed per-SKU rewards without an implicit reset.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import torch
from inventory_lab.config.scenario import ScenarioComponents
from inventory_lab.sim.buffers import StepBuffers
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.policy_inputs import resolve_policy_inputs
from inventory_lab.sim.randomness import derive_rollout_group_seed, make_named_generator
from inventory_lab.sim.transition import step

from .features import Projection, state_for


class NativeCollector:
    """Direct supported step, explicit group resets AFTER successor/cost capture."""

    def __init__(
        self,
        c: ScenarioComponents,
        p: Projection,
        seeds: Sequence[int],
        horizon: int = 545,
    ) -> None:
        """Create a native trajectory group with independent named exogenous RNGs."""
        self.horizon = horizon
        self.c = c
        self.p = p
        self.reset(seeds)

    def reset(self, seeds: Sequence[int]) -> None:
        """Reset physical state only at a complete administrative episode boundary."""
        self.seeds = list(seeds)
        self.day = 0
        self.b = len(seeds)
        self.state = state_for(self.c, self.b)
        self.buffers = StepBuffers.create(
            self.b, self.c.graph, self.c.lead_time_module.L_max, self.c.graph.device
        )
        self.group_seed = derive_rollout_group_seed(self.seeds, self.b)
        self.demand_rng = make_named_generator(
            self.group_seed, "demand", self.c.graph.device
        )
        self.lead_rng = make_named_generator(
            self.group_seed, "actual_lead_time", self.c.graph.device
        )
        self.audit_component = torch.zeros(
            self.b, 5, device=self.c.graph.device, dtype=torch.float64
        )
        self.audit_native = torch.zeros_like(self.audit_component)
        self.audit_native_total = torch.zeros(
            self.b, device=self.c.graph.device, dtype=torch.float64
        )
        self.max_error = torch.zeros(6, device=self.c.graph.device, dtype=torch.float64)

    @torch.no_grad()
    def advance(
        self, request: torch.Tensor, strict: bool = True, stream=None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """Apply one native transition; return reward, costs, final features, and cutoff."""
        if not self.day < self.horizon:
            raise RuntimeError("Invariant failed: self.day < self.horizon")
        c = self.c
        s = self.state
        g = c.graph
        resolve_policy_inputs(s, g, c.demand_sampler, c.lead_time_module, c.cost_module)
        lt = c.lead_time_module.sample(
            self.b, generator=self.lead_rng, out=self.buffers.lead_time_noise
        )
        demand = c.demand_sampler.sample(
            self.b, generator=self.demand_rng, out=self.buffers.demand_noise
        )
        if stream is not None:
            if not (lt == lt[..., :1]).all():
                raise RuntimeError("Invariant failed: (lt == lt[..., :1]).all()")
            stream["lead_time"].update(lt[..., 0].contiguous().cpu().numpy().tobytes())
            stream["demand"].update(demand.cpu().numpy().tobytes())
        reward = step(
            s,
            request,
            g,
            c.demand_sampler,
            c.lead_time_module,
            self.horizon,
            c.cost_module,
            demand_override=demand,
            lead_time_override=lt,
            buffers=self.buffers,
        )
        detail = CostModule.compute_detailed(
            s.inventory,
            s.lost_sales,
            s.realized_shipments,
            g,
            c.cost_module.actual_parameters,
        )
        comp = detail.double().sum((1, 2))
        sku = detail.double().sum((1, 3))
        total = sku.sum(1)
        diff = torch.cat(
            [(comp - s.costs.double()).abs(), (total + reward.double()).abs()[:, None]],
            1,
        )
        tol = (
            torch.cat([s.costs.double().abs(), reward.double().abs()[:, None]], 1)
            * 2e-06
            + 0.001
        )
        self.max_error = torch.maximum(self.max_error, diff.max(0).values)
        if strict:
            if not (diff <= tol).all():
                raise RuntimeError(
                    {
                        "accounting_max_error": diff.max(0).values.tolist(),
                        "tolerance_max": tol.max(0).values.tolist(),
                        "day": self.day,
                    }
                )
        self.audit_component += comp
        self.audit_native += s.costs.double()
        self.audit_native_total += -reward.double()
        self.day += 1
        return (
            (-sku / 100).float(),
            detail,
            self.p.dynamic(s).clone(),
            self.day == self.horizon,
        )

    def audit(self) -> dict[str, object]:
        """Reconcile detailed native costs against aggregate transition accounting."""
        torch.testing.assert_close(
            self.audit_component, self.audit_native, rtol=2e-06, atol=0.001
        )
        torch.testing.assert_close(
            self.audit_component.sum(1), self.audit_native_total, rtol=2e-06, atol=0.001
        )
        return {
            "per_step_max_absolute_error_components_then_total": self.max_error.tolist(),
            "rtol": 2e-06,
            "atol_CU": 0.001,
            "native_cumulative_vs_float64_sum_max": float(
                (self.state.cumulative_cost.double() - self.audit_native_total)
                .abs()
                .max()
            ),
            "steps": self.day,
        }

    def snapshot(self) -> dict[str, object]:
        """Capture native physical state, RNGs, and accounting for a boundary checkpoint."""
        return {
            "seeds": self.seeds,
            "day": self.day,
            "state": {
                f.name: getattr(self.state, f.name).clone()
                for f in dataclasses.fields(self.state)
                if isinstance(getattr(self.state, f.name), torch.Tensor)
            },
            "demand_rng": self.demand_rng.get_state(),
            "lead_rng": self.lead_rng.get_state(),
            "audit_component": self.audit_component.clone(),
            "audit_native": self.audit_native.clone(),
            "audit_native_total": self.audit_native_total.clone(),
            "max_error": self.max_error.clone(),
        }

    def restore(self, data: dict[str, object]) -> None:
        """Restore a saved native group without resampling exogenous streams."""
        self.reset(data["seeds"])
        self.day = data["day"]
        for k, v in data["state"].items():
            setattr(self.state, k, v.clone())
        self.demand_rng.set_state(data["demand_rng"].cpu())
        self.lead_rng.set_state(data["lead_rng"].cpu())
        for k in ["audit_component", "audit_native", "audit_native_total", "max_error"]:
            setattr(self, k, data[k].clone())
