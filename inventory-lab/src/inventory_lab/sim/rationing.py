"""Proportional rationing module.

Implements Step 4 of the 10-step transition (equation T6a in
docs/math_appendix.md A.5).

For each source node n and SKU k, if total outbound requests exceed available
on-hand inventory, each request is scaled proportionally so that the total
equals exactly the available stock.  Supplier nodes are exempt from inventory
rationing but subject to outbound capacity limits (X2).

After rationing, edge shipment bounds (T6b), capacity pool limits (X4),
supplier outbound capacity (X2), and destination storage capacity (X1) are
enforced to produce the final realized shipment tensor a_bar.

MDP element: constraint enforcement (part of transition function).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from inventory_lab.graph.types import CompiledGraph

if TYPE_CHECKING:
    from inventory_lab.sim.buffers import StepBuffers


def proportional_rationing(
    actions_flat: Tensor,
    inventory: Tensor,
    graph: CompiledGraph,
    time_step: Tensor | None = None,
    buffers: StepBuffers | None = None,
) -> Tensor:
    """Apply proportional rationing then edge-bound and capacity-pool enforcement.

    Implements equations (T6a) and (T6b) from docs/math_appendix.md A.5.

    Parameters
    ----------
    actions_flat:
        Requested shipments, shape ``(B, |F|)`` float32.  Each position
        corresponds to the eligible ``(edge, SKU)`` pair identified by
        ``graph.action_edge`` and ``graph.action_sku``.
    inventory:
        Pre-demand on-hand inventory after arrivals, shape ``(B, N, K)``
        float32.
        Only source-node slots are consumed; supplier slots are ignored.
    graph:
        Compiled graph providing adjacency and constraint tensors.
    time_step:
        Optional current simulation step per environment, shape ``(B,)``
        int64.  When provided and time-bucketed capacity data exists,
        the capacity limit for each pool is looked up from the bucket
        matching the current step.  When ``None``, the averaged daily
        cap is used (backwards-compatible fallback).

    Returns
    -------
    Tensor
        Realized shipments in ``(B, E, K)`` float32 format (not flat ``|F|``).
        Non-eligible ``(e, k)`` slots are always zero.
        Guaranteed: for every non-supplier source node n and SKU k,
        ``sum_e a_bar[b, e, k] * (edge_src[e]==n) <= inventory[b, n, k]``.
    """
    expected_shape = (inventory.shape[0], graph.num_actions)
    if tuple(actions_flat.shape) != expected_shape:
        raise ValueError(
            f"Expected actions_flat shape {expected_shape}, got {tuple(actions_flat.shape)}"
        )

    B = actions_flat.shape[0]
    E = graph.num_edges
    K = graph.num_skus
    N = graph.num_nodes
    dev = actions_flat.device

    # ------------------------------------------------------------------
    # Expand flat (B, F) actions to dense (B, E, K) space.
    # Non-eligible (e,k) slots remain zero.
    # ------------------------------------------------------------------
    if buffers is not None:
        a_ek = buffers.a_ek.zero_()
    else:
        a_ek = torch.zeros(B, E, K, dtype=torch.float32, device=dev)
    # action_edge: (F,), action_sku: (F,)
    a_ek[:, graph.action_edge, graph.action_sku] = actions_flat

    # Clamp to non-negative (policy may produce small negatives due to floating
    # point; they are meaningless and would violate inventory nonnegativity).
    a_ek.clamp_(min=0.0)

    # Apply edge_sku_mask to zero out any residual on ineligible (e,k) slots.
    # Use the precomputed float32 cast cached on the graph at compile time
    # to avoid per-step (E, K) tensor allocation in the hot path.
    a_ek.mul_(graph.edge_sku_mask_f32.unsqueeze(0))  # (1, E, K) cached

    # ------------------------------------------------------------------
    # Stage 1: Proportional rationing (T6a).
    # ------------------------------------------------------------------
    # Total outbound requests per source node per SKU.
    # total_out[b, n, k] = sum_{e: edge_src[e]==n} a_ek[b, e, k]
    edge_src_exp = graph.edge_src.view(1, E, 1).expand(B, E, K)  # (B, E, K)
    if buffers is not None:
        total_out = buffers.total_out.zero_()
    else:
        total_out = torch.zeros(B, N, K, dtype=torch.float32, device=dev)
    total_out.scatter_add_(1, edge_src_exp, a_ek)

    # Scale factor: min(1, inventory / total_out) where total_out > 0, else 1.
    # Supplier nodes get ratio = 1.0 because the current supplier model is infinite stock.
    if buffers is not None:
        ratio = buffers.ratio.fill_(1.0)
    else:
        ratio = torch.ones(B, N, K, dtype=torch.float32, device=dev)
    needs_scaling = total_out > 0.0
    ratio = torch.where(
        needs_scaling,
        (inventory / total_out.clamp(min=1e-8)).clamp_(max=1.0),
        ratio,
    )
    # Restore supplier-node ratios to 1.0 (infinite stock; never ration by inventory).
    ratio[:, graph.supplier_mask, :] = 1.0

    # Broadcast ratio back to each edge via its source node.
    src_ratio = ratio[:, graph.edge_src, :]  # (B, E, K)
    a_bar = a_ek * src_ratio  # (B, E, K)

    # ------------------------------------------------------------------
    # Stage 1b: Supplier outbound capacity (X2).
    # sum_{e in out(n), k} a_bar[b,e,k] <= supplier_out_cap[n]
    # For each supplier, scale all outbound shipments proportionally
    # if total outbound exceeds the per-period capacity.
    # ------------------------------------------------------------------
    sup_cap = graph.supplier_out_cap  # (N,) float32
    if graph.has_finite_supplier_cap:
        # Compute total outbound per source node (across edges and SKUs).
        # total_out is (B, N, K) — sum across SKUs for the across-SKU constraint.
        out_by_node = total_out.sum(dim=2)  # (B, N)
        sup_scale = (sup_cap.unsqueeze(0) / out_by_node.clamp(min=1e-8)).clamp(max=1.0)
        # Only apply to supplier nodes.
        sup_scale = torch.where(
            graph.supplier_mask.unsqueeze(0),
            sup_scale,
            torch.ones_like(sup_scale),
        )  # (B, N)
        # Broadcast to edges via source node.
        edge_sup_scale = sup_scale[:, graph.edge_src]  # (B, E)
        a_bar = a_bar * edge_sup_scale.unsqueeze(2)  # (B, E, K)

    # ------------------------------------------------------------------
    # Stage 2a: Per-edge shipment bounds (T6b).
    # edge_ship_bounds[:, 0] = min_qty, edge_ship_bounds[:, 1] = max_qty
    # Rule: a_bar in {0} union [min, max]
    # ------------------------------------------------------------------
    min_q = graph.edge_ship_bounds[:, 0]  # (E,) float32
    max_q = graph.edge_ship_bounds[:, 1]  # (E,) float32

    # Cap at max shipment per edge.
    a_bar = a_bar.clamp(max=max_q.view(1, E, 1))

    # Cancel shipments below the per-edge minimum (T6b: either 0 or >= min).
    below_min = (a_bar > 0.0) & (a_bar < min_q.view(1, E, 1))
    a_bar = a_bar.masked_fill(below_min, 0.0)

    # ------------------------------------------------------------------
    # Stage 2b: Capacity pool limits (X4).
    # For each pool p: sum_{e in pool} coeff_e * sum_k a_bar[b,e,k] <= cap_p
    # If violated, scale all member-edge shipments down proportionally.
    # ------------------------------------------------------------------
    num_pools = graph.capacity_pools.pool_daily_cap.shape[0]
    if num_pools > 0:
        edge_pool_idx = graph.capacity_pools.edge_pool_idx  # (E,) int64, -1=none
        pool_edge_coeff = graph.capacity_pools.pool_edge_coeff  # (E,) float32

        # Resolve time-bucketed capacity or fall back to averaged cap.
        caps = graph.capacity_pools
        if (
            time_step is not None
            and caps.pool_bucket_daily_caps.numel() > 0
            and caps.bucket_day_boundaries.numel() > 1
        ):
            # Map each env's time_step to a bucket index via the
            # day boundaries.  Wrap around for multi-cycle episodes.
            cycle_len = caps.cycle_length
            day_in_cycle = time_step % cycle_len  # (B,) int64
            # searchsorted returns the insertion point; subtract 1 to get bucket idx.
            bucket_idx = (
                torch.searchsorted(caps.bucket_day_boundaries, day_in_cycle, right=True) - 1
            ).clamp(min=0, max=caps.pool_bucket_daily_caps.shape[1] - 1)  # (B,)
            # Gather per-pool cap for each env's bucket: (B, P)
            pool_daily_cap = caps.pool_bucket_daily_caps[:, bucket_idx].T  # (B, P)
        else:
            pool_daily_cap = caps.pool_daily_cap.unsqueeze(0)  # (1, P) broadcasts to (B, P)

        # Weighted edge flow: (B, E)
        edge_flow = a_bar.sum(dim=2)  # (B, E)
        weighted_flow = edge_flow * pool_edge_coeff.unsqueeze(0)  # (B, E)

        # Pool consumption via scatter_add.
        # Clamp index so -1 goes to slot 0 (its contribution is 0 because
        # pool_edge_coeff==0 for non-member edges, so no effect on pool 0).
        pool_idx_safe = edge_pool_idx.clamp(min=0)  # (E,) int64
        pool_idx_exp = pool_idx_safe.view(1, E).expand(B, E)  # (B, E)
        if buffers is not None and buffers.pool_consumption.shape[1] == num_pools:
            pool_consumption = buffers.pool_consumption.zero_()
        else:
            pool_consumption = torch.zeros(B, num_pools, dtype=torch.float32, device=dev)
        pool_consumption.scatter_add_(1, pool_idx_exp, weighted_flow)

        # Scale factor per pool: min(1, cap / consumption).
        # pool_daily_cap is (B, P) or (1, P) — broadcasts correctly.
        pool_scale = pool_daily_cap / pool_consumption.clamp(min=1e-8)
        pool_scale = pool_scale.clamp_(max=1.0)  # (B, P)

        # Map pool scale back to each edge.
        edge_scale = pool_scale[:, pool_idx_safe]  # (B, E)
        # Edges not in any pool (edge_pool_idx == -1) get scale = 1.0.
        not_in_pool = (edge_pool_idx < 0).unsqueeze(0).expand(B, E)  # (B, E)
        edge_scale = edge_scale.masked_fill(not_in_pool, 1.0)

        a_bar = a_bar * edge_scale.unsqueeze(2)  # (B, E, K)

    # ------------------------------------------------------------------
    # Stage 3: Re-apply T6b after capacity pool scaling.
    # Pool scaling can push shipments below min_q, violating
    # the zero-or-above-minimum rule.
    # ------------------------------------------------------------------
    below_min = (a_bar > 0.0) & (a_bar < min_q.view(1, E, 1))
    a_bar = a_bar.masked_fill(below_min, 0.0)

    # ------------------------------------------------------------------
    # Stage 4: Storage capacity (X1).
    # sum_k I_{n,k} + sum_{e: dst(e)=n} sum_k a_bar[b,e,k] should not
    # push the destination node above its storage capacity.  Scale
    # down inbound shipments proportionally if it would.
    # NOTE: This is a proactive constraint on dispatched shipments.
    # Items already in the pipeline are not affected.
    # ------------------------------------------------------------------
    stor_cap = graph.node_storage_cap  # (N,) float32
    if graph.has_finite_storage_cap:
        # Current inventory summed across SKUs: (B, N)
        inv_sum = inventory.sum(dim=2)  # (B, N)

        # Total inbound flow per destination node across SKUs: (B, N)
        edge_dst_exp_x1 = graph.edge_dst.view(1, E, 1).expand(B, E, K)
        if buffers is not None:
            inbound_nk = buffers.total_out.zero_()  # reuse buffer (same shape B,N,K)
        else:
            inbound_nk = torch.zeros(B, N, K, dtype=torch.float32, device=dev)
        inbound_nk.scatter_add_(1, edge_dst_exp_x1, a_bar)
        inbound_sum = inbound_nk.sum(dim=2)  # (B, N)

        # Remaining storage capacity.
        remaining = (stor_cap.unsqueeze(0) - inv_sum).clamp(min=0.0)  # (B, N)

        # Scale factor: min(1, remaining / inbound_sum).
        needs_scale = inbound_sum > 0.0
        dst_scale = torch.where(
            needs_scale,
            (remaining / inbound_sum.clamp(min=1e-8)).clamp(max=1.0),
            torch.ones_like(inbound_sum),
        )  # (B, N)

        # Broadcast to edges via destination node.
        edge_dst_scale = dst_scale[:, graph.edge_dst]  # (B, E)
        a_bar = a_bar * edge_dst_scale.unsqueeze(2)  # (B, E, K)

        # Re-apply T6b: scaling can push below min_q.
        below_min = (a_bar > 0.0) & (a_bar < min_q.view(1, E, 1))
        a_bar = a_bar.masked_fill(below_min, 0.0)

    return a_bar


__all__ = ["proportional_rationing"]
