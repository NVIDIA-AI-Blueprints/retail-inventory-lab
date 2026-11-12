# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cost module: 5-component decomposed cost per docs/lab/mathematics.md A.6.

One-period cost equation (C):

    c_t = c_hold + c_lost + c_fixed + c_var + c_ship

where:
  c_hold  = sum_{n,k}  h[n,k]  * I[n,k,t]           (holding, all nodes)
  c_lost  = sum_{n,k}  p[n,k]  * lost[n,k,t]         (lost-sales penalty, retailers only)
  c_fixed = sum_{e,k}  K_e      * 1[a_bar[e,k] > 0]   (fixed ordering, per-SKU activation)
  c_var   = sum_{e,k}  c_v[e,k] * a_bar[e,k,t]       (variable ordering, per unit)
  c_ship  = sum_{e,k}  c_s[e,k] * a_bar[e,k,t]       (shipping, per unit)

Cost parameter resolution:
  h[n,k]   -- config.holding_cost[node_name], default with per_sku overrides
  p[n,k]   -- config.lost_sales_penalty[node_name], default with per_sku overrides, retailer-indexed
  K_e      -- graph.edge_fixed_costs[e] (compiled, physical fixed/setup cost)
               + config.fixed_order_cost[dst_node_name] (config, business ordering overhead)
  c_v[e,k] -- config.variable_order_cost.default_per_unit (uniform default)
  c_s[e,k] -- graph.edge_costs[e,k] (compiled transport cost)
               + config.shipping_cost.default_per_unit (flat surcharge)

state.costs column order: [holding, lost_sales_penalty, fixed_ordering, variable_ordering, shipping]

MDP element: objective function.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import torch
from torch import Tensor

from inventory_lab.config.cost import ObjectiveConfig
from inventory_lab.graph.types import CompiledGraph

# Column indices in the (B, 5) cost tensor.
COL_HOLDING = 0
COL_LOST = 1
COL_FIXED = 2
COL_VAR = 3
COL_SHIP = 4


@dataclass(frozen=True)
class CostParameters:
    """Unbatched cost tensors shared by every row in a simulator batch."""

    holding: Tensor
    lost_sales_penalty: Tensor
    fixed_order: Tensor
    variable_order: Tensor
    shipping: Tensor


class CostModule:
    """Resolves cost parameters at init and computes per-step costs on GPU.

    Parameters
    ----------
    config:
        Validated scenario-owned :class:`ObjectiveConfig`.
    graph:
        Compiled graph.  Provides node names, edge endpoints, compiled
        transport costs (``edge_costs``), and compiled fixed costs
        (``edge_fixed_costs``).
    device:
        PyTorch device for all pre-computed tensors.
    """

    def __init__(
        self,
        config: ObjectiveConfig,
        graph: CompiledGraph,
        device: torch.device | str,
    ) -> None:
        self._device = torch.device(device)
        N = graph.num_nodes
        E = graph.num_edges
        K = graph.num_skus

        retailer_node_idxs = torch.where(graph.retailer_mask)[0].tolist()
        N_ret = len(retailer_node_idxs)
        sku_ids = sorted(graph.sku_id_to_idx, key=graph.sku_id_to_idx.__getitem__)

        # ------------------------------------------------------------------
        # h[n,k]: (N, K) float32 -- holding cost per unit per node per SKU.
        # Authored SKU IDs are resolved in compiled tensor order.
        # Nodes not listed in config default to 0.
        # ------------------------------------------------------------------
        h = torch.zeros(N, K, dtype=torch.float32, device=self._device)
        for n_idx in range(N):
            name = graph.node_idx_to_name[n_idx]
            if name in config.holding_cost:
                rates = config.holding_cost[name]
                if graph.supplier_mask[n_idx] and (rates.default != 0 or any(rates.per_sku.values())):
                    warnings.warn(
                        f"Holding cost for supplier node '{name}' is nonzero but supplier has "
                        f"uncapacitated infinite stock — holding cost is "
                        f"meaningless and will be ignored.",
                        stacklevel=2,
                    )
                    continue
                h[n_idx, :] = torch.tensor(
                    [rates.per_sku.get(sku_id, rates.default) for sku_id in sku_ids],
                    dtype=h.dtype, device=self._device,
                )

        # ------------------------------------------------------------------
        # p[n,k]: (N_ret, K) float32 -- lost-sales penalty per retailer SKU.
        # Indexed in the same order as graph.retailer_mask.
        # Retailers not listed in config default to 0.
        # ------------------------------------------------------------------
        p = torch.zeros(N_ret, K, dtype=torch.float32, device=self._device)
        for ret_pos, n_idx in enumerate(retailer_node_idxs):
            name = graph.node_idx_to_name[n_idx]
            if name in config.lost_sales_penalty:
                rates = config.lost_sales_penalty[name]
                p[ret_pos, :] = torch.tensor(
                    [rates.per_sku.get(sku_id, rates.default) for sku_id in sku_ids],
                    dtype=p.dtype, device=self._device,
                )

        # ------------------------------------------------------------------
        # K_e: (E,) float32 -- fixed cost per SKU activation on each edge.
        # Charged once per SKU that has positive flow on edge e.
        # = graph.edge_fixed_costs[e]  (compiled, per-shipment setup)
        #   + config.fixed_order_cost at dst(e) (config, ordering overhead)
        # Edges whose dst is not in config.fixed_order_cost contribute only
        # the compiled component.
        # ------------------------------------------------------------------
        k_e = graph.edge_fixed_costs.clone().to(self._device)  # (E,) float32
        for e_idx in range(E):
            dst_name = graph.node_idx_to_name[int(graph.edge_dst[e_idx].item())]
            if dst_name in config.fixed_order_cost:
                k_e[e_idx] = k_e[e_idx] + config.fixed_order_cost[dst_name]

        # ------------------------------------------------------------------
        # c_v[e,k]: (E, K) float32 -- variable ordering cost per unit.
        # Applied only to eligible (e,k) pairs via edge_sku_mask.
        # Uses config.variable_order_cost.default_per_unit as a flat default.
        # ------------------------------------------------------------------
        c_v = torch.ones(E, K, dtype=torch.float32, device=self._device) * config.variable_order_cost.default_per_unit
        c_v = c_v * graph.edge_sku_mask.float()  # zero out ineligible pairs

        # ------------------------------------------------------------------
        # c_s[e,k]: (E, K) float32 -- shipping cost per unit.
        # = graph.edge_costs[e,k] (compiled transport)
        #   + config.shipping_cost.default_per_unit (flat surcharge)
        # Applied only to eligible (e,k) pairs.
        # ------------------------------------------------------------------
        c_s = graph.edge_costs.clone().to(self._device) + config.shipping_cost.default_per_unit
        c_s = c_s * graph.edge_sku_mask.float()
        # These sums cross the graph/config boundary, so validate their
        # combined float32 results after allocation. Config-only values were
        # already validated by ObjectiveConfig.
        for name, value in (
            ("fixed_order", k_e),
            ("shipping", c_s),
        ):
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"configured costs.{name} must contain only finite float32 values")
            if not bool((value >= 0).all()):
                raise ValueError(f"configured costs.{name} must contain only nonnegative values")
        self._actual_parameters = CostParameters(
            holding=h,
            lost_sales_penalty=p,
            fixed_order=k_e,
            variable_order=c_v,
            shipping=c_s,
        )
        # Policy inputs are intentionally independent of the tensors used for
        # charging. Trusted local providers may mutate their forecast snapshot;
        # that must not rewrite simulator truth.
        self._default_parameters = CostParameters(
            holding=h.clone(),
            lost_sales_penalty=p.clone(),
            fixed_order=k_e.clone(),
            variable_order=c_v.clone(),
            shipping=c_s.clone(),
        )

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    @property
    def default_parameters(self) -> CostParameters:
        """Configured policy-visible cost forecast."""
        return self._default_parameters

    @property
    def actual_parameters(self) -> CostParameters:
        """Resolved scenario-owned tensors used to charge simulator costs."""
        return self._actual_parameters

    @property
    def holding_costs(self) -> Tensor:
        """(N, K) float32 holding cost per node per SKU."""
        return self.default_parameters.holding

    @property
    def lost_sales_penalties(self) -> Tensor:
        """(N_ret, K) float32 lost-sales penalty per retailer per SKU."""
        return self.default_parameters.lost_sales_penalty

    @property
    def fixed_costs_per_edge(self) -> Tensor:
        """(E,) float32 fixed cost per SKU activation on each edge."""
        return self.default_parameters.fixed_order

    @property
    def variable_costs(self) -> Tensor:
        """(E, K) float32 variable ordering cost per unit."""
        return self.default_parameters.variable_order

    @property
    def shipping_costs(self) -> Tensor:
        """(E, K) float32 shipping cost per unit."""
        return self.default_parameters.shipping

    # ------------------------------------------------------------------
    # Core compute
    # ------------------------------------------------------------------

    @staticmethod
    def compute(
        inventory: Tensor,
        lost_sales: Tensor,
        a_bar_ek: Tensor,
        parameters: CostParameters,
    ) -> Tensor:
        """Compute the 5-component cost tensor for one period.

        Implements equation (C) from docs/lab/mathematics.md A.6.
        All operations are batched over B environments with no Python loops.

        Parameters
        ----------
        inventory:
            Post-step on-hand inventory, shape ``(B, N, K)`` float32.
            This is the end-of-period stock after shipment deductions,
            used for holding cost computation.
        lost_sales:
            Lost-sales quantities realized this period, shape
            ``(B, N_ret, K)`` float32.
        a_bar_ek:
            Realized (post-rationing) shipments, shape ``(B, E, K)``
            float32.

        Returns
        -------
        Tensor
            Shape ``(B, 5)`` float32, with columns:
            [holding, lost_sales_penalty, fixed_ordering,
             variable_ordering, shipping].
        """
        # Component 0: holding cost -- sum_{n,k} h[n,k] * I[b,n,k]
        c_hold = (inventory * parameters.holding.unsqueeze(0)).sum(dim=(1, 2))  # (B,)

        # Component 1: lost-sales penalty -- sum_{n,k} p[n,k] * lost[b,n,k]
        c_lost = (lost_sales * parameters.lost_sales_penalty.unsqueeze(0)).sum(dim=(1, 2))  # (B,)

        # Component 2: fixed ordering -- sum_{e,k} K_e * 1[a_bar[b,e,k] > 0]
        sku_activated = (a_bar_ek > 0).float()  # (B, E, K)
        c_fixed = (sku_activated * parameters.fixed_order.view(1, -1, 1)).sum(dim=(1, 2))  # (B,)

        # Component 3: variable ordering -- sum_{e,k} c_v[e,k] * a_bar[b,e,k]
        c_var = (a_bar_ek * parameters.variable_order.unsqueeze(0)).sum(dim=(1, 2))  # (B,)

        # Component 4: shipping -- sum_{e,k} c_s[e,k] * a_bar[b,e,k]
        c_ship = (a_bar_ek * parameters.shipping.unsqueeze(0)).sum(dim=(1, 2))  # (B,)

        return torch.stack([c_hold, c_lost, c_fixed, c_var, c_ship], dim=1)  # (B, 5)

    @staticmethod
    def compute_with_detailed(
        inventory: Tensor,
        lost_sales: Tensor,
        a_bar_ek: Tensor,
        graph: CompiledGraph,
        parameters: CostParameters,
    ) -> tuple[Tensor, Tensor]:
        """Compute both aggregate ``(B, 5)`` and detailed ``(B, N, K, 5)`` costs in one pass.

        Returns
        -------
        tuple[Tensor, Tensor]
            ``(costs_agg, costs_detailed)`` where ``costs_agg`` has shape ``(B, 5)``
            and ``costs_detailed`` has shape ``(B, N, K, 5)``.
        """
        detailed = CostModule.compute_detailed(inventory, lost_sales, a_bar_ek, graph, parameters)
        # Aggregate from detailed: sum over (N, K) for each component
        agg = detailed.sum(dim=(1, 2))  # (B, 5)
        return agg, detailed

    @staticmethod
    def compute_detailed(
        inventory: Tensor,
        lost_sales: Tensor,
        a_bar_ek: Tensor,
        graph: CompiledGraph,
        parameters: CostParameters,
    ) -> Tensor:
        """Per-node x SKU cost breakdown for trajectory recording.

        Not called in the hot simulation path; only used when
        ``store_trajectories=True`` to produce a finer-grained cost
        tensor alongside the aggregated ``(B, 5)`` output of :meth:`compute`.

        Attribution rules (destination-node basis):

        * **Holding** ``h[n,k] * I[b,n,k]`` — direct per (n, k).
        * **Lost sales** ``p[r,k] * lost[b,r,k]`` — retailer only, zero elsewhere.
        * **Variable** ``c_v[e,k] * a_bar[b,e,k]`` scattered to ``dst(e)``.
        * **Shipping** ``c_s[e,k] * a_bar[b,e,k]`` scattered to ``dst(e)``.
        * **Fixed** ``K_e * 1[a_bar_{e,k} > 0]`` scattered to ``dst(e)``
          per SKU — only SKUs with positive flow incur the charge.

        Parameters
        ----------
        inventory:
            Post-step on-hand inventory, shape ``(B, N, K)`` float32.
        lost_sales:
            Lost-sales quantities, shape ``(B, N_ret, K)`` float32.
        a_bar_ek:
            Realized shipments, shape ``(B, E, K)`` float32.
        graph:
            Compiled graph (provides ``edge_dst``, ``retailer_indices``).

        Returns
        -------
        Tensor
            Shape ``(B, N, K, 5)`` float32.  Last-dim column order matches
            :meth:`compute`: [holding, lost_sales, fixed, variable, shipping].
        """
        B, N, K = inventory.shape
        E = a_bar_ek.shape[1]
        dev = inventory.device

        result = torch.zeros(B, N, K, 5, dtype=torch.float32, device=dev)

        # Col 0 — holding: h[n,k] * I[b,n,k]
        result[:, :, :, COL_HOLDING] = inventory * parameters.holding.unsqueeze(0)

        # Col 1 — lost-sales penalty: scatter retailer costs to full node dim
        retailer_idxs = graph.retailer_indices  # (N_ret,)
        result[:, retailer_idxs, :, COL_LOST] = lost_sales * parameters.lost_sales_penalty.unsqueeze(0)

        # Shared edge-dst expansion for scatter_add_
        edge_dst_exp = graph.edge_dst.view(1, E, 1).expand(B, E, K)

        # Col 3 — variable ordering: c_v[e,k] * a_bar scattered to dst
        var_per_ek = a_bar_ek * parameters.variable_order.unsqueeze(0)  # (B, E, K)
        result[:, :, :, COL_VAR].scatter_add_(1, edge_dst_exp, var_per_ek)

        # Col 4 — shipping: c_s[e,k] * a_bar scattered to dst
        ship_per_ek = a_bar_ek * parameters.shipping.unsqueeze(0)  # (B, E, K)
        result[:, :, :, COL_SHIP].scatter_add_(1, edge_dst_exp, ship_per_ek)

        # Col 2 — fixed ordering: K_e * 1[a_bar[b,e,k] > 0] scattered to dst per SKU
        sku_activated = (a_bar_ek > 0).float()  # (B, E, K)
        fixed_per_ek = sku_activated * parameters.fixed_order.view(1, -1, 1)  # (B, E, K)
        result[:, :, :, COL_FIXED].scatter_add_(1, edge_dst_exp, fixed_per_ek)

        return result


__all__ = [
    "COL_FIXED",
    "COL_HOLDING",
    "COL_LOST",
    "COL_SHIP",
    "COL_VAR",
    "CostModule",
    "CostParameters",
]
