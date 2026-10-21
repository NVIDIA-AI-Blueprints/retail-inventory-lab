# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transition kernel for the multi-echelon inventory MDP.

Implements the 10-step transition function from docs/lab/mathematics.md A.5 as a
single batched GPU function operating on (B, ...) tensors.

The ten steps in order:
  1. Receive arrivals     -- pipeline[:,:,:,0] scatter-added to inventory by edge_dst
  2. Realize inventory    -- add arrivals; supplier nodes are treated as infinite stock
  3. Controller action    -- provided externally (parameter)
  4. Constraint enforcement -- proportional rationing + edge bounds + capacity pools
  5. Deduct shipments     -- subtract a_bar from source inventory (skip suppliers)
  6. Pipeline shift       -- roll pipeline, insert new shipments at lead-time bucket
  7. Sample demand        -- call DemandSampler
  8. Fulfillment/lost sales -- min(inv, demand); deduct sales; record lost
  9. Compute costs        -- actual parameters owned by CostModule
 10. Advance time         -- increment time_step, set done flags

All hot-path operations are vectorised over the batch dimension B.
No Python loops over environments or nodes.

MDP element: transition function.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.lead_time import LeadTimeModule
from inventory_lab.sim.rationing import proportional_rationing
from inventory_lab.sim.state import SimState

if TYPE_CHECKING:
    from inventory_lab.sim.buffers import StepBuffers


def _advance_pipeline(
    pipeline: Tensor,
    shipments: Tensor,
    bucket_idx: Tensor,
    scratch: Tensor,
) -> None:
    """Age logical buckets and insert shipments without replacing public storage.

    The shifted prefix overwrites every element, so only the final bucket
    needs clearing. Scratch is separate storage; overlapping in-place shifts
    are unsafe. Copy back preserves retained views and direct caller writes.
    """
    scratch[..., -1].zero_()
    scratch[..., :-1].copy_(pipeline[..., 1:])
    scratch.scatter_add_(3, bucket_idx, shipments.unsqueeze(-1))
    scratch.clamp_(min=0.0)
    pipeline.copy_(scratch)


def step(
    state: SimState,
    actions: Tensor,
    graph: CompiledGraph,
    demand_sampler: DemandSampler,
    lead_time_module: LeadTimeModule,
    episode_length: int,
    cost_module: CostModule | None = None,
    generator: torch.Generator | None = None,
    demand_override: Tensor | None = None,
    lead_time_override: Tensor | None = None,
    compute_detailed_costs: bool = False,
    buffers: StepBuffers | None = None,
    action_metric_mask: Tensor | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Execute one period of the inventory MDP transition in-place on *state*.

    Implements the 10-step contract from docs/lab/mathematics.md A.5.
    State tensors are updated in-place; the function also returns the scalar
    reward ``r_t = -total_cost_t``.

    Parameters
    ----------
    state:
        Current :class:`SimState`.  Modified in-place to hold the next state
        after all 10 steps.
    actions:
        Requested shipments, shape ``(B, |F|)`` float32.  Indexed by the
        ``graph.action_edge`` / ``graph.action_sku`` eligible-pair maps.
        The controller provides this for the current period before demand
        realization (Step 3 in the contract).
    graph:
        Compiled graph (read-only).  Provides topology, eligibility, bounds,
        and capacity tensors.
    demand_sampler:
        :class:`DemandSampler` instance for Step 7.
    lead_time_module:
        :class:`LeadTimeModule` instance for Step 6.
    episode_length:
        Total number of periods T.  ``done`` is set when
        ``time_step >= episode_length``.
    cost_module:
        :class:`~inventory_lab.sim.costs.CostModule` calculator. Cost values
        come from its configured parameters, never from policy-visible cost
        forecasts. When omitted, the transition retains the existing explicit
        zero-cost behavior used by simulator-only callers.
    generator:
        Optional :class:`torch.Generator` for reproducible stochastic samples.
        Used only when *demand_override* and *lead_time_override* are both
        ``None``.
    demand_override:
        Optional pre-sampled demand tensor, shape ``(B, N_ret, K)`` float32.
        When provided, Step 7 uses this instead of calling ``demand_sampler``.
    lead_time_override:
        Optional pre-sampled lead-time tensor, shape ``(B, E, K)`` or
        ``(E, K)`` int64.  When provided, Step 6 uses this instead of
        calling ``lead_time_module``.
    buffers:
        Optional :class:`~inventory_lab.sim.buffers.StepBuffers` holding
        pre-allocated scratch tensors.  When provided, per-step
        ``torch.zeros`` calls are replaced by in-place ``.zero_()`` on
        these buffers, reducing GPU allocator pressure.  When ``None``,
        fresh tensors are allocated each step (backwards compatible).
    action_metric_mask:
        Optional Boolean tensor of shape ``(|F|,)`` selecting the flat action
        lines included in request, acceptance, and binding metrics. ``None``
        includes every eligible action line.

    Returns
    -------
    Tensor | tuple[Tensor, Tensor]
        Scalar reward ``r_t = -total_cost_t``, shape ``(B,)`` float32.
        When *compute_detailed_costs* is True,
        returns ``(reward, detailed_costs)`` where ``detailed_costs`` has
        shape ``(B, N, K, 5)``.
    """
    B = state.inventory.shape[0]
    dev = state.inventory.device
    if state.policy_inputs is None:
        raise ValueError("transition.step requires populated state.policy_inputs")

    N = graph.num_nodes
    E = graph.num_edges
    K = graph.num_skus
    L_max = state.pipeline.shape[3]

    if action_metric_mask is not None:
        if action_metric_mask.dtype != torch.bool or action_metric_mask.shape != (graph.num_actions,):
            raise ValueError(
                "action_metric_mask must be Boolean with shape "
                f"({graph.num_actions},), got dtype={action_metric_mask.dtype}, "
                f"shape={tuple(action_metric_mask.shape)}"
            )
        if action_metric_mask.device != dev:
            raise ValueError(
                f"action_metric_mask must be on the simulator device {dev}, got {action_metric_mask.device}"
            )

    retailer_idxs = graph.retailer_indices  # (N_ret,) — pre-computed at compile time

    # ------------------------------------------------------------------
    # Step 1. Receive arrivals.
    # R[b, n, k] = sum_{e: edge_dst[e]==n} pipeline[b, e, k, 0]
    # ------------------------------------------------------------------
    arrivals_ek = state.pipeline[:, :, :, 0]  # (B, E, K)
    edge_dst_exp = graph.edge_dst.view(1, E, 1).expand(B, E, K)  # (B, E, K)
    if buffers is not None:
        arrivals = buffers.arrivals.zero_()
    else:
        arrivals = torch.zeros(B, N, K, dtype=torch.float32, device=dev)
    arrivals.scatter_add_(1, edge_dst_exp, arrivals_ek)

    # ------------------------------------------------------------------
    # Step 2. Realize available inventory.
    # I_tilde = I_{t-1} + arrivals.
    # (Supplier exogenous production Y = 0 stub; supplier is handled
    #  by skipping inventory deduction in Step 5.)
    # ------------------------------------------------------------------
    inv_avail = state.inventory + arrivals  # (B, N, K)
    state.inventory_after_arrivals = inv_avail

    # ------------------------------------------------------------------
    # Step 3. Controller action.
    # Already provided as the `actions` parameter.
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Step 4. Constraint enforcement.
    # Returns (B, E, K) float32 realized shipments.
    # ------------------------------------------------------------------
    a_bar = proportional_rationing(
        actions,
        inv_avail,
        graph,
        time_step=state.time_step,
        buffers=buffers,
    )  # (B, E, K)

    state.realized_shipments = a_bar

    # Retain flat action identity for request/acceptance metrics. Requests are
    # observed before feasibility; accepted values are gathered from the same
    # eligible edge/SKU slots after rationing.
    requested_actions = actions.clamp_min(0.0)
    accepted_actions = a_bar[:, graph.action_edge, graph.action_sku]
    if action_metric_mask is not None:
        metric_mask = action_metric_mask.unsqueeze(0)
        requested_actions = torch.where(metric_mask, requested_actions, 0.0)
        accepted_actions = torch.where(metric_mask, accepted_actions, 0.0)
    positive_requested = requested_actions > 0.0
    positive_accepted = accepted_actions > 0.0
    state.cumulative_requested_quantity += requested_actions.sum(dim=1)
    state.cumulative_accepted_quantity += accepted_actions.sum(dim=1)
    state.positive_requested_action_lines += positive_requested.sum(dim=1)
    state.positive_accepted_action_lines += positive_accepted.sum(dim=1)
    state.constraint_binding_action_lines += (positive_requested & ((requested_actions - accepted_actions) > 1e-6)).sum(
        dim=1
    )

    # ------------------------------------------------------------------
    # Step 5. Deduct shipments from source inventory.
    # I'_{n,k,t} = I_tilde_{n,k,t} - sum_{e: src(e)=n} a_bar[e,k]
    # Skip supplier-sourced edges (infinite stock).
    # ------------------------------------------------------------------
    edge_src_exp = graph.edge_src.view(1, E, 1).expand(B, E, K)  # (B, E, K)
    if buffers is not None:
        deductions = buffers.deductions.zero_()
    else:
        deductions = torch.zeros(B, N, K, dtype=torch.float32, device=dev)
    deductions.scatter_add_(1, edge_src_exp, a_bar)

    # Zero out deductions for supplier nodes (do not decrement supplier stock).
    deductions[:, graph.supplier_mask, :] = 0.0

    state.inventory = inv_avail - deductions

    # ------------------------------------------------------------------
    # Step 6. Pipeline shift + new entries (T8).
    # Age all in-transit orders by one period, then insert new shipments
    # at the realized lead-time bucket.
    # ------------------------------------------------------------------
    # Shift: new slot i = old slot i+1; slot L_max-1 becomes 0.
    if buffers is not None:
        new_pipeline = buffers.new_pipeline
    else:
        new_pipeline = torch.empty(B, E, K, L_max, dtype=torch.float32, device=dev)

    # Insert new shipments at the lead-time bucket.
    # Fixed mode: lead_times_ek (E, K) -- same for all environments.
    # Stochastic mode: lead_times_bek (B, E, K) -- environment-dependent.
    if lead_time_override is not None:
        lead_times = lead_time_override
    else:
        lt_out = buffers.lead_time_noise if (buffers is not None and lead_time_module._config.mode != "fixed") else None
        lead_times = lead_time_module.sample(B, generator=generator, out=lt_out)
    # lead_times is (E, K) for fixed or (B, E, K) for stochastic.
    if lead_times.dim() == 2:
        # Fixed: broadcast across batch; bucket index = lead_time - 1.
        bucket_idx = (lead_times - 1).view(1, E, K, 1).expand(B, E, K, 1)  # (B, E, K, 1)
    else:
        # Stochastic: (B, E, K) already, unsqueeze last dim.
        bucket_idx = (lead_times - 1).unsqueeze(-1)  # (B, E, K, 1)

    # Clamp bucket index to valid range [0, L_max-1] for safety.
    bucket_idx = bucket_idx.clamp(min=0, max=L_max - 1)
    _advance_pipeline(state.pipeline, a_bar, bucket_idx, new_pipeline)

    # ------------------------------------------------------------------
    # Step 7. Sample demand.
    # demand: (B, N_ret, K) float32, non-negative integers.
    # ------------------------------------------------------------------
    if demand_override is not None:
        demand = demand_override
    else:
        d_out = buffers.demand_noise if buffers is not None else None
        demand = demand_sampler.sample(B, generator=generator, out=d_out)  # (B, N_ret, K)

    # ------------------------------------------------------------------
    # Step 8. Fulfillment and lost sales (T4a-T4c).
    # Demand is satisfied from post-shipment on-hand inventory.
    # ------------------------------------------------------------------
    inv_ret = state.inventory[:, retailer_idxs, :]  # (B, N_ret, K)
    sales = torch.minimum(inv_ret, demand)  # (B, N_ret, K)
    lost = demand - sales  # (B, N_ret, K)

    # Apply sales deduction to retailer slots.
    state.inventory[:, retailer_idxs, :] -= sales

    # Record per-step demand and lost sales in state.
    state.demand = demand
    state.lost_sales = lost

    # Update KPI accumulators.
    state.cumulative_demand += demand
    state.cumulative_lost_sales += lost

    # ------------------------------------------------------------------
    # Step 9. Compute decomposed costs.
    # CostModule owns actual charged-cost parameters. Policy-visible cost
    # forecasts may affect actions, but never transition charging.
    # ------------------------------------------------------------------
    detailed_costs_out: Tensor | None = None
    if cost_module is None:
        state.costs = torch.zeros(B, 5, dtype=torch.float32, device=dev)
        if compute_detailed_costs:
            detailed_costs_out = torch.zeros(
                B,
                N,
                graph.num_skus,
                5,
                dtype=torch.float32,
                device=dev,
            )
    elif compute_detailed_costs:
        state.costs, detailed_costs_out = CostModule.compute_with_detailed(
            state.inventory,
            state.lost_sales,
            a_bar,
            graph,
            cost_module._actual_parameters,
        )
    else:
        state.costs = CostModule.compute(
            state.inventory,
            state.lost_sales,
            a_bar,
            cost_module._actual_parameters,
        )

    total_cost = state.costs.sum(dim=1)  # (B,)
    state.cumulative_cost += total_cost
    state.cumulative_costs_by_component += state.costs
    reward = -total_cost

    # Update stockout and cumulative-inventory accumulators.
    state.stockout_steps += (state.lost_sales > 0).long()
    state.cumulative_inventory += state.inventory
    state.measured_step_count += 1
    # Fixed-shape masking avoids CUDA nonzero/index-size synchronization.
    # Fill rather than multiply so infinite supplier stock cannot produce NaN.
    state.cumulative_on_hand_units += state.inventory.masked_fill(
        graph.supplier_mask.view(1, N, 1), 0.0,
    ).sum(dim=(1, 2))
    state.cumulative_pipeline_units += state.pipeline.sum(dim=(1, 2, 3))

    # ------------------------------------------------------------------
    # Step 10. Advance time, set done flags.
    # ------------------------------------------------------------------
    state.time_step += 1
    state.done = state.time_step >= episode_length

    if compute_detailed_costs and detailed_costs_out is not None:
        return reward, detailed_costs_out
    return reward


__all__ = ["step"]
