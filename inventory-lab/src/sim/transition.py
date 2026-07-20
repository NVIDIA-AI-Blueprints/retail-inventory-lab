"""Transition kernel for the multi-echelon inventory MDP.

Implements the 10-step transition function from docs/math_appendix.md A.5 as a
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
  9. Compute costs        -- CostModule if provided, else zeros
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


# Module-level flag for the one-time RuntimeWarning emitted when
# transition.step() is called without a CostModule.
_ZERO_REWARD_WARNED: bool = False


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
    allow_zero_reward: bool = False,
    action_metric_mask: Tensor | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Execute one period of the inventory MDP transition in-place on *state*.

    Implements the 10-step contract from docs/math_appendix.md A.5.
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
        Optional :class:`~inventory_lab.sim.costs.CostModule` instance.
        When provided, Step 9 computes real decomposed costs and updates
        accumulators.  When ``None``, costs remain zero (backwards-compatible
        with tests that do not require cost computation).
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
        Returns zeros when *cost_module* is ``None``.
        When *compute_detailed_costs* is True and *cost_module* is provided,
        returns ``(reward, detailed_costs)`` where ``detailed_costs`` has
        shape ``(B, N, K, 5)``.
    """
    B = state.inventory.shape[0]
    dev = state.inventory.device

    N = graph.num_nodes
    E = graph.num_edges
    K = graph.num_skus
    L_max = state.pipeline.shape[3]

    if action_metric_mask is not None:
        if action_metric_mask.dtype != torch.bool or action_metric_mask.shape != (
            graph.num_actions,
        ):
            raise ValueError(
                "action_metric_mask must be Boolean with shape "
                f"({graph.num_actions},), got dtype={action_metric_mask.dtype}, "
                f"shape={tuple(action_metric_mask.shape)}"
            )
        if action_metric_mask.device != dev:
            raise ValueError(
                "action_metric_mask must be on the simulator device "
                f"{dev}, got {action_metric_mask.device}"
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
    state.constraint_binding_action_lines += (
        positive_requested & ((requested_actions - accepted_actions) > 1e-6)
    ).sum(dim=1)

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
        new_pipeline = buffers.new_pipeline.zero_()
    else:
        new_pipeline = torch.zeros(B, E, K, L_max, dtype=torch.float32, device=dev)
    new_pipeline[:, :, :, :-1] = state.pipeline[:, :, :, 1:]

    # Insert new shipments at the lead-time bucket.
    # Fixed mode: lead_times_ek (E, K) -- same for all environments.
    # Stochastic mode: lead_times_bek (B, E, K) -- environment-dependent.
    if lead_time_override is not None:
        lead_times = lead_time_override
    else:
        lt_out = (
            buffers.lead_time_noise
            if (buffers is not None and lead_time_module._config.mode != "fixed")
            else None
        )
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
    new_pipeline.scatter_add_(3, bucket_idx, a_bar.unsqueeze(-1))

    # Guard against float32 drift: pipeline is non-negative by construction,
    # but GPU scatter_add_ accumulation can produce values like -1e-5.
    new_pipeline.clamp_(min=0.0)

    if buffers is not None:
        state.pipeline.copy_(new_pipeline)
    else:
        state.pipeline = new_pipeline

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
    # CostModule computes all 5 components and updates accumulators.
    # Falls back to zeros when cost_module is None (backwards compatible).
    # ------------------------------------------------------------------
    detailed_costs_out: Tensor | None = None
    if cost_module is None and not allow_zero_reward:
        # Loud, one-time-per-process warning so RL / training paths that
        # accidentally drop the CostModule do not silently optimize r=0.
        # Tests and other zero-cost callers should pass allow_zero_reward=True
        # to opt in explicitly. See docs/math_appendix.md A.6 for the
        # objective contract (r = -c).
        global _ZERO_REWARD_WARNED
        if not _ZERO_REWARD_WARNED:
            import warnings as _warnings

            _warnings.warn(
                "transition.step() called without a CostModule. The reward "
                "will be zero, which is almost never what RL / training code "
                "wants. Pass cost_module=... or allow_zero_reward=True "
                "(see docs/math_appendix.md A.6).",
                RuntimeWarning,
                stacklevel=2,
            )
            _ZERO_REWARD_WARNED = True
    if cost_module is not None:
        if compute_detailed_costs:
            state.costs, detailed_costs_out = cost_module.compute_with_detailed(
                state.inventory,
                state.lost_sales,
                a_bar,
                graph,
            )
        else:
            state.costs = cost_module.compute(state.inventory, state.lost_sales, a_bar)
    else:
        state.costs = torch.zeros(B, 5, dtype=torch.float32, device=dev)

    total_cost = state.costs.sum(dim=1)  # (B,)
    state.cumulative_cost += total_cost
    state.cumulative_costs_by_component += state.costs
    reward = -total_cost

    # Update stockout and cumulative-inventory accumulators.
    state.stockout_steps += (state.lost_sales > 0).long()
    state.cumulative_inventory += state.inventory
    state.measured_step_count += 1
    state.cumulative_on_hand_units += state.inventory[:, ~graph.supplier_mask, :].sum(
        dim=(1, 2)
    )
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
