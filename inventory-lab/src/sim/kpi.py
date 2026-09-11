"""KPI accounting module.

Computes end-of-episode Key Performance Indicators from SimState accumulators.

KPIs produced:
  fill_rate              (B,)         fraction of demand fulfilled = sales/demand
  fill_rate_by_node_sku  (B, N_ret, K) per-retailer per-SKU fill rate
  service_level          (B,)         fraction of demand-periods without a stockout
  total_cost             (B,)         cumulative episode cost
  cost_by_component      (B, 5)       cumulative decomposed costs
  holding_cost           (B,)         cumulative holding cost component
  lost_sales_cost        (B,)         cumulative lost-sales penalty component
  fixed_cost             (B,)         cumulative fixed ordering cost component
  variable_cost          (B,)         cumulative variable ordering cost component
  shipping_cost          (B,)         cumulative shipping cost component
  inventory_turns        (B,)         cumulative demand / average on-hand (proxy)
  var_95                 scalar       95th-pct episode cost over the B-env batch
  cvar_95                scalar       conditional VaR: mean of top-5% episode costs

All computations are on-device.  Calling this function does not modify state.

MDP element: objective function (evaluation/reporting side).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.costs import (
    COL_FIXED,
    COL_HOLDING,
    COL_LOST,
    COL_SHIP,
    COL_VAR,
)
from inventory_lab.sim.state import SimState


def compute_episode_kpis(
    state: SimState,
    graph: CompiledGraph,
    *,
    action_metric_count: Tensor | None = None,
    row_count: int | None = None,
) -> dict[str, Tensor]:
    """Compute end-of-episode KPIs from *state* accumulators.

    Should be called after the final step of an episode (when
    ``state.done`` is True for all environments, or when the caller
    wishes to summarise the episode so far).

    Parameters
    ----------
    state:
        Current :class:`SimState` with up-to-date accumulators.
    graph:
        Compiled graph (read-only; used for retailer mask and node info).
    action_metric_count:
        Scalar count of flat action slots selected by the rollout-owned
        action-metric mask. ``None`` uses all compiled action slots.
    row_count:
        Number of contiguous leading batch rows to summarize. ``None`` uses
        the complete allocated batch.

    Returns
    -------
    dict[str, Tensor]
        Dictionary of KPI tensors.  Shapes and dtypes are documented in
        the module docstring above.
    """
    batch_size = state.cumulative_cost.shape[0]
    if row_count is None:
        row_count = batch_size
    if not isinstance(row_count, int) or isinstance(row_count, bool):
        raise ValueError(f"row_count must be an integer or None, got {row_count!r}")
    if not 1 <= row_count <= batch_size:
        raise ValueError(
            f"row_count must satisfy 1 <= row_count <= {batch_size}, got {row_count}"
        )

    rows = slice(0, row_count)
    dev = state.cumulative_cost.device

    cumulative_demand = state.cumulative_demand[rows]
    cumulative_lost_sales = state.cumulative_lost_sales[rows]
    measured_step_count = state.measured_step_count[rows]
    stockout_steps = state.stockout_steps[rows]
    cumulative_inventory = state.cumulative_inventory[rows]
    cumulative_on_hand_units = state.cumulative_on_hand_units[rows]
    cumulative_pipeline_units = state.cumulative_pipeline_units[rows]
    cumulative_requested_quantity = state.cumulative_requested_quantity[rows]
    cumulative_accepted_quantity = state.cumulative_accepted_quantity[rows]
    positive_requested_action_lines = state.positive_requested_action_lines[rows]
    positive_accepted_action_lines = state.positive_accepted_action_lines[rows]
    constraint_binding_action_lines = state.constraint_binding_action_lines[rows]

    # ------------------------------------------------------------------
    # Fill rate
    # ------------------------------------------------------------------
    # cumulative_sales = cumulative_demand - cumulative_lost_sales
    cum_sales = cumulative_demand - cumulative_lost_sales  # (B, N_ret, K)

    # Per-retailer-SKU fill rate: sales / demand, 0 when demand = 0.
    denom = cumulative_demand.clamp(min=1e-8)
    fill_rate_by_node_sku = (cum_sales / denom).clamp(min=0.0, max=1.0)  # (B, N_ret, K)

    # Scalar fill rate per environment: aggregate across retailers and SKUs.
    total_sales = cum_sales.sum(dim=(1, 2))  # (B,)
    total_demand = cumulative_demand.sum(dim=(1, 2))  # (B,)
    fill_rate = torch.where(
        total_demand > 0,
        (total_sales / total_demand.clamp(min=1e-8)).clamp(min=0.0, max=1.0),
        torch.ones_like(total_demand),  # no demand → 100% fill rate by convention
    )  # (B,)

    # ------------------------------------------------------------------
    # Service level
    # ------------------------------------------------------------------
    # Fraction of step-retailer-SKU demand events that were fully served.
    # A "stockout event" is any period where lost_sales > 0.
    # state.stockout_steps: (B, N_ret, K) int64 accumulated in transition.
    # Physical time may include warm-up; only the measured-step counter is a
    # valid metric denominator.
    measured_steps = measured_step_count.float()
    T = measured_steps.unsqueeze(1).unsqueeze(2).clamp(min=1.0)  # (B, 1, 1)
    stockout_rate = (stockout_steps.float() / T).clamp(max=1.0)  # (B, N_ret, K)
    # Scalar service level per env: mean across all retailer-SKU combos.
    service_level = 1.0 - stockout_rate.mean(dim=(1, 2))  # (B,)

    # ------------------------------------------------------------------
    # Cost breakdown
    # ------------------------------------------------------------------
    # Snapshot state-backed accumulators before returning. InventoryVecEnv
    # may auto-reset completed rows immediately after building info, and these
    # KPI tensors must remain stable for downstream trainer/evaluator logging.
    total_cost = state.cumulative_cost[rows].clone()  # (B,)
    cost_by_component = state.cumulative_costs_by_component[rows].clone()  # (B, 5)

    # ------------------------------------------------------------------
    # Inventory turns
    # ------------------------------------------------------------------
    # Require cumulative_inventory (B, N, K) tracked in transition.
    T_scalar = measured_steps.unsqueeze(1).unsqueeze(2).clamp(min=1.0)
    avg_inventory = cumulative_inventory / T_scalar  # (B, N, K)

    # Exclude supplier nodes whose infinite stock would dominate the denominator.
    non_supplier = ~graph.supplier_mask  # (N,)
    avg_total_inv = avg_inventory[:, non_supplier, :].sum(dim=(1, 2))
    total_demand_units = cumulative_demand.sum(dim=(1, 2))
    inventory_turns = torch.where(
        avg_total_inv > 0,
        total_demand_units / avg_total_inv.clamp(min=1e-8),
        torch.zeros_like(total_demand_units),
    )

    # ------------------------------------------------------------------
    # VaR and CVaR (across the B-environment batch)
    # ------------------------------------------------------------------
    # Both are tail-risk measures over the empirical distribution of
    # total episode costs represented by the B parallel environments.
    var_95, cvar_95 = _var_cvar(total_cost, quantile=0.95)

    # ------------------------------------------------------------------
    # Stable measured-window scalar metrics
    # ------------------------------------------------------------------
    measured_denom = measured_steps.clamp(min=1.0)
    daily_costs = cost_by_component / measured_denom.unsqueeze(1)
    average_daily_total_cost = total_cost / measured_denom
    total_lost_units = cumulative_lost_sales.sum(dim=(1, 2))
    stockout_node_sku_days = stockout_steps.sum(dim=(1, 2)).to(dtype=torch.float32)
    average_on_hand_units = cumulative_on_hand_units / measured_denom
    average_pipeline_units = cumulative_pipeline_units / measured_denom

    if action_metric_count is None:
        action_count = torch.tensor(float(graph.num_actions), dtype=torch.float32, device=dev)
    else:
        if action_metric_count.numel() != 1 or action_metric_count.device != dev:
            raise ValueError(
                "action_metric_count must be a scalar on the simulator device "
                f"{dev}, got shape={tuple(action_metric_count.shape)}, "
                f"device={action_metric_count.device}"
            )
        action_count = action_metric_count.to(dtype=torch.float32).reshape(())
    request_frequency_denom = action_count * measured_steps
    requested_order_frequency = torch.where(
        request_frequency_denom > 0,
        positive_requested_action_lines.float() / request_frequency_denom.clamp(min=1.0),
        torch.zeros_like(measured_steps),
    )
    positive_accepted = positive_accepted_action_lines.float()
    average_accepted_order_size = torch.where(
        positive_accepted > 0,
        cumulative_accepted_quantity / positive_accepted.clamp(min=1.0),
        torch.zeros_like(positive_accepted),
    )
    positive_requested = positive_requested_action_lines.float()
    constraint_binding_frequency = torch.where(
        positive_requested > 0,
        constraint_binding_action_lines.float() / positive_requested.clamp(min=1.0),
        torch.zeros_like(positive_requested),
    )

    return {
        "fill_rate": fill_rate,  # (B,)
        "fill_rate_by_node_sku": fill_rate_by_node_sku,  # (B, N_ret, K)
        "stockout_rate_by_node_sku": stockout_rate,  # (B, N_ret, K)
        "cumulative_lost_sales_by_node_sku": cumulative_lost_sales.clone(),  # (B, N_ret, K)
        "cumulative_demand_by_node_sku": cumulative_demand.clone(),  # (B, N_ret, K)
        "service_level": service_level,  # (B,)
        "total_cost": total_cost,  # (B,)
        "cost_by_component": cost_by_component,  # (B, 5)
        "holding_cost": cost_by_component[:, COL_HOLDING],
        "lost_sales_cost": cost_by_component[:, COL_LOST],
        "fixed_cost": cost_by_component[:, COL_FIXED],
        "variable_cost": cost_by_component[:, COL_VAR],
        "shipping_cost": cost_by_component[:, COL_SHIP],
        "average_daily_total_cost": average_daily_total_cost,
        "average_daily_holding_cost": daily_costs[:, COL_HOLDING],
        "average_daily_lost_sales_cost": daily_costs[:, COL_LOST],
        "average_daily_fixed_order_cost": daily_costs[:, COL_FIXED],
        "average_daily_variable_order_cost": daily_costs[:, COL_VAR],
        "average_daily_shipping_cost": daily_costs[:, COL_SHIP],
        "total_lost_units": total_lost_units,
        "stockout_node_sku_days": stockout_node_sku_days,
        "average_on_hand_units": average_on_hand_units,
        "average_pipeline_units": average_pipeline_units,
        "requested_order_frequency": requested_order_frequency,
        "average_accepted_order_size": average_accepted_order_size,
        "total_requested_quantity": cumulative_requested_quantity.clone(),
        "total_accepted_quantity": cumulative_accepted_quantity.clone(),
        "constraint_binding_frequency": constraint_binding_frequency,
        "measured_step_count": measured_step_count.clone(),
        "positive_requested_action_lines": positive_requested_action_lines.clone(),
        "positive_accepted_action_lines": positive_accepted_action_lines.clone(),
        "constraint_binding_action_lines": constraint_binding_action_lines.clone(),
        "inventory_turns": inventory_turns,  # (B,)
        "var_95": var_95,  # scalar
        "cvar_95": cvar_95,  # scalar
    }


def _var_cvar(costs: Tensor, quantile: float = 0.95) -> tuple[Tensor, Tensor]:
    """Compute empirical VaR and CVaR at *quantile* over a cost vector.

    Parameters
    ----------
    costs:
        Shape ``(B,)`` floating point.  Each element is the total episode cost
        for one environment.
    quantile:
        Confidence level in ``(0, 1)`` (e.g. 0.95 for 95th percentile).

    Returns
    -------
    var : Tensor (scalar)
        Value-at-Risk at *quantile*.
    cvar : Tensor (scalar)
        Expected shortfall over exactly the upper ``1 - quantile`` probability
        mass, including fractional mass at the boundary. This differs from
        the conditional mean of all costs >= VaR for discrete samples.
    """
    if costs.numel() == 0:
        zero = torch.tensor(0.0, device=costs.device)
        return zero, zero

    sorted_costs, _ = torch.sort(costs)
    # Standard percentile: ceil(q * B) - 1, clamped to valid range.
    idx = min(math.ceil(quantile * costs.numel()) - 1, costs.numel() - 1)
    var = sorted_costs[idx]
    # The excess-loss expression weights the boundary atom fractionally,
    # without boolean selection or device-to-host branching.
    cvar = var + (costs - var).clamp(min=0).mean() / (1.0 - quantile)
    return var, cvar


__all__ = ["compute_episode_kpis"]
