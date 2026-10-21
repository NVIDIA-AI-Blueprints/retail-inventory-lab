# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Atomic construction and validation of policy-visible simulator inputs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import torch
from torch import Tensor

from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.costs import CostModule, CostParameters
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.forecast import ForecastMoments
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.state import SimState


@dataclass(frozen=True)
class PolicyInputs:
    """One complete decision-time snapshot."""

    demand_forecast: ForecastMoments
    lead_time_forecast: ForecastMoments
    costs: CostParameters


class _PolicyInputOrigin(Enum):
    """Resolver-owned trust classification for the current snapshot."""

    CONFIGURED_TRUSTED = "configured_trusted"
    EXTERNAL_VALIDATED = "external_validated"


_ConfiguredPolicyInputSource = tuple[DemandSampler, LeadTimeModule, CostModule]


class PolicyInputProvider(Protocol):
    """Trusted-local extension point for decision-time policy inputs."""

    def resolve(self, state: SimState) -> PolicyInputs: ...


def configured_policy_inputs(
    state: SimState,
    demand_sampler: DemandSampler,
    lead_time_module: LeadTimeModule,
    cost_module: CostModule,
) -> PolicyInputs:
    """Build configured moments and shared costs.

    Normal families expose their pre-projection parameters for compatibility.
    Negative-binomial demand and categorical lead times expose actual moments.
    """
    batch_size = state.inventory.shape[0]
    demand_shape = (batch_size, *demand_sampler.mu.shape)
    lead_time_shape = (batch_size, lead_time_module.mu_e.shape[0])
    return PolicyInputs(
        demand_forecast=ForecastMoments(
            mu=demand_sampler.mu.unsqueeze(0).expand(demand_shape),
            sigma=demand_sampler.sigma.unsqueeze(0).expand(demand_shape),
        ),
        lead_time_forecast=ForecastMoments(
            mu=lead_time_module.mu_e.unsqueeze(0).expand(lead_time_shape),
            sigma=lead_time_module.sigma_e.unsqueeze(0).expand(lead_time_shape),
        ),
        costs=cost_module.default_parameters,
    )


def resolve_policy_inputs(
    state: SimState,
    graph: CompiledGraph,
    demand_sampler: DemandSampler,
    lead_time_module: LeadTimeModule,
    cost_module: CostModule,
    provider: PolicyInputProvider | None = None,
) -> PolicyInputs:
    """Resolve and atomically publish one resolver-classified snapshot.

    Configured values are outputs of already-validated scenario modules and do
    not repeat numeric validation in the decision hot path. External provider
    values cross a trust boundary and are completely validated before either
    the snapshot or its origin is published.
    """
    if provider is None:
        candidate = configured_policy_inputs(
            state,
            demand_sampler,
            lead_time_module,
            cost_module,
        )
        origin = _PolicyInputOrigin.CONFIGURED_TRUSTED
        configured_source = (demand_sampler, lead_time_module, cost_module)
    else:
        if state.time_step.numel() and not bool(
            torch.eq(state.time_step, state.time_step[0]).all()
        ):
            raise ValueError("policy inputs require synchronized state.time_step values")
        candidate = provider.resolve(state)
        validate_policy_inputs(candidate, state, graph)
        origin = _PolicyInputOrigin.EXTERNAL_VALIDATED
        configured_source = None
    state.policy_inputs = candidate
    state._policy_inputs_origin = origin
    state._policy_inputs_origin_snapshot = candidate
    state._policy_inputs_configured_source = configured_source
    return candidate


def _is_configured_trusted(state: SimState) -> bool:
    """Return whether the current snapshot was published from configuration."""
    return (
        state._policy_inputs_origin is _PolicyInputOrigin.CONFIGURED_TRUSTED
        and state.policy_inputs is state._policy_inputs_origin_snapshot
    )


def _configured_trusted_source(
    state: SimState,
) -> _ConfiguredPolicyInputSource | None:
    """Return the configured modules only while resolver trust is current."""
    if not _is_configured_trusted(state):
        return None
    return state._policy_inputs_configured_source


def validate_policy_inputs(
    inputs: PolicyInputs,
    state: SimState,
    graph: CompiledGraph,
) -> None:
    """Validate the complete snapshot without mutating simulator state."""
    if not isinstance(inputs, PolicyInputs):
        raise TypeError(f"policy input provider must return PolicyInputs, got {type(inputs).__name__}")
    batch_size = state.inventory.shape[0]
    num_retailers = int(graph.retailer_mask.sum().item())
    device = state.inventory.device
    _validate_moments(
        inputs.demand_forecast,
        "demand_forecast",
        (batch_size, num_retailers, graph.num_skus),
        device,
        strictly_positive_mean=False,
    )
    zero_demand = inputs.demand_forecast.mu == 0
    if not bool((inputs.demand_forecast.sigma[zero_demand] == 0).all()):
        raise ValueError("demand_forecast sigma must be zero wherever mu is zero")
    _validate_moments(
        inputs.lead_time_forecast,
        "lead_time_forecast",
        (batch_size, graph.num_edges),
        device,
        strictly_positive_mean=True,
    )
    expected_cost_shapes = {
        "holding": (graph.num_nodes, graph.num_skus),
        "lost_sales_penalty": (num_retailers, graph.num_skus),
        "fixed_order": (graph.num_edges,),
        "variable_order": (graph.num_edges, graph.num_skus),
        "shipping": (graph.num_edges, graph.num_skus),
    }
    if not isinstance(inputs.costs, CostParameters):
        raise TypeError(f"policy inputs costs must be CostParameters, got {type(inputs.costs).__name__}")
    for name, shape in expected_cost_shapes.items():
        _validate_tensor(
            getattr(inputs.costs, name),
            f"costs.{name}",
            shape,
            device,
            strictly_positive=False,
        )


def _validate_moments(
    moments: ForecastMoments,
    name: str,
    shape: tuple[int, ...],
    device: torch.device,
    *,
    strictly_positive_mean: bool,
) -> None:
    if not isinstance(moments, ForecastMoments):
        raise TypeError(f"{name} must be ForecastMoments")
    _validate_tensor(
        moments.mu,
        f"{name}.mu",
        shape,
        device,
        strictly_positive=strictly_positive_mean,
    )
    _validate_tensor(
        moments.sigma,
        f"{name}.sigma",
        shape,
        device,
        strictly_positive=False,
    )


def _validate_tensor(
    value: Tensor,
    name: str,
    shape: tuple[int, ...],
    device: torch.device,
    *,
    strictly_positive: bool,
) -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a Tensor")
    if value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(value.shape)}")
    if value.dtype != torch.float32:
        raise ValueError(f"{name} must have dtype torch.float32, got {value.dtype}")
    if value.device != device:
        raise ValueError(f"{name} must be on simulator device {device}, got {value.device}")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values")
    if strictly_positive:
        if not bool((value > 0).all()):
            raise ValueError(f"{name} must contain only positive values")
    elif not bool((value >= 0).all()):
        raise ValueError(f"{name} must contain only nonnegative values")


__all__ = [
    "PolicyInputProvider",
    "PolicyInputs",
    "configured_policy_inputs",
    "resolve_policy_inputs",
    "validate_policy_inputs",
]
