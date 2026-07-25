"""SimState: flat dataclass of tensors representing batched simulator state.

All tensors are placed on the device specified at construction time.
Shapes follow docs/math_appendix.md A.2 and A.9.

Dimensions:
    B       -- number of parallel environments (batch size)
    N       -- number of nodes
    E       -- number of edges
    K       -- number of SKUs
    N_ret   -- number of retailer (demand-bearing) nodes
    L_max   -- maximum lead time in periods

Tensor shapes:
    inventory         (B, N, K)          float32  on-hand inventory
    pipeline          (B, E, K, L_max)   float32  in-transit inventory
    time_step         (B,)               int64    current period within episode
    done              (B,)               bool     terminal environment flags
    lost_sales        (B, N_ret, K)      float32  per-step lost sales
    demand            (B, N_ret, K)      float32  per-step realized demand
    costs             (B, 5)             float32  decomposed cost components
    realized_shipments (B, E, K)         float32  post-rationing shipments (set by step)
    cumulative_cost   (B,)               float32  episode-level total cost
    cumulative_costs_by_component (B, 5) float32  episode-level per-component costs
    cumulative_lost_sales (B, N_ret, K)  float32  episode-level cumulative lost sales
    cumulative_demand (B, N_ret, K)      float32  episode-level cumulative demand
    stockout_steps    (B, N_ret, K)      int64    count of steps with lost_sales > 0
    cumulative_inventory (B, N, K)       float32  sum of end-of-period on-hand (for turns)
    measured_step_count (B,)             int64    transitions in the measurement window
    cumulative_on_hand_units (B,)        float32  measured non-supplier on-hand sum
    cumulative_pipeline_units (B,)       float32  measured pipeline-inventory sum
    cumulative_requested_quantity (B,)   float32  masked requested shipment sum
    cumulative_accepted_quantity (B,)    float32  masked accepted shipment sum
    positive_requested_action_lines (B,) int64    masked positive request count
    positive_accepted_action_lines (B,)  int64    masked positive acceptance count
    constraint_binding_action_lines (B,) int64    masked request/acceptance gaps
    inventory_after_arrivals (B, N, K)   float32  step-2 on-hand (I_{t-1} + arrivals)
    policy_inputs      PolicyInputs or None       current atomic policy snapshot
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from inventory_lab.config.simulator import SimulatorConfig
from inventory_lab.graph.types import CompiledGraph

if TYPE_CHECKING:
    from inventory_lab.config.policy import SSPolicyConfig
    from inventory_lab.sim.policy_inputs import PolicyInputs

INFINITE_SUPPLIER_INVENTORY = 1e9


def build_initial_inventory_tensor(
    sim_config: SimulatorConfig,
    graph: CompiledGraph,
    device: torch.device | str,
    policy_config: SSPolicyConfig | None = None,
) -> Tensor:
    """Build the (N, K) initial inventory tensor.

    Parameters
    ----------
    sim_config:
        Simulator config with ``initial_inventory``, ``initial_inventory_source``,
        and ``supplier_model`` sections.
    graph:
        Compiled graph providing node/SKU index mappings.
    device:
        Target device for the tensor.
    policy_config:
        Required when ``sim_config.initial_inventory_source == "policy_S"``.
        The S values are read from ``policy_config.parameters``.

    Returns
    -------
    Tensor, shape (N, K), float32
        Per-node per-SKU initial on-hand inventory levels.
    """
    N = graph.num_nodes
    K = graph.num_skus
    dev = torch.device(device)

    init_inv = torch.zeros(N, K, dtype=torch.float32, device=dev)

    source = getattr(sim_config, "initial_inventory_source", "explicit")

    if source == "policy_S":
        if policy_config is None:
            raise ValueError(
                "initial_inventory_source='policy_S' requires a policy_config "
                "with (s, S) parameters, but None was provided."
            )
        for node_name, params in policy_config.parameters.items():
            idx = graph.node_name_to_idx.get(node_name)
            if idx is None:
                raise ValueError(
                    f"Policy node '{node_name}' not found in compiled graph. "
                    f"Known nodes: {sorted(graph.node_idx_to_name.values())}"
                )
            if params.per_sku is not None:
                for sku_id, sku_params in params.per_sku.items():
                    k_idx = graph.sku_id_to_idx.get(int(sku_id))
                    if k_idx is None:
                        raise ValueError(
                            f"Policy SKU '{sku_id}' for node '{node_name}' "
                            f"not found in compiled graph. "
                            f"Valid SKU IDs: {sorted(graph.sku_id_to_idx)}"
                        )
                    init_inv[idx, k_idx] = sku_params.S
            elif params.S is not None:
                init_inv[idx, :] = params.S
    else:
        if sim_config.initial_inventory is not None:
            extra = sim_config.initial_inventory.model_extra or {}
            for node_name, value in extra.items():
                idx = graph.node_name_to_idx.get(node_name)
                if idx is None:
                    raise ValueError(
                        f"Initial inventory node '{node_name}' not found in "
                        f"compiled graph. Known nodes: "
                        f"{sorted(graph.node_idx_to_name.values())}"
                    )
                if isinstance(value, dict):
                    for sku_id, qty in value.items():
                        k_idx = graph.sku_id_to_idx.get(int(sku_id))
                        if k_idx is None:
                            raise ValueError(
                                f"Initial inventory SKU '{sku_id}' for node "
                                f"'{node_name}' not found in compiled graph. "
                                f"Valid SKU IDs: {sorted(graph.sku_id_to_idx)}"
                            )
                        init_inv[idx, k_idx] = float(qty)
                else:
                    init_inv[idx, :] = float(value)

    supplier_cfg = sim_config.supplier_model
    if supplier_cfg is not None and supplier_cfg.infinite_stock:
        init_inv[graph.supplier_mask] = INFINITE_SUPPLIER_INVENTORY

    return init_inv


def build_initial_inventory_fn(
    sim_cfg: SimulatorConfig,
    graph: CompiledGraph,
    device: str,
    policy_config: SSPolicyConfig | None = None,
) -> Any | None:
    """Build a callable that sets initial inventory on a SimState.

    Returns ``None`` when neither initial inventory, supplier infinite-stock,
    nor ``policy_S`` source is configured.  Otherwise returns a callable
    matching the signature ``(SimState, Tensor | None) -> None`` used by
    :class:`~inventory_lab.envs.vec_env.InventoryVecEnv` and
    :func:`~inventory_lab.sim.rollout.run_rollout`.
    """
    source = getattr(sim_cfg, "initial_inventory_source", "explicit")
    has_inv = sim_cfg.initial_inventory is not None
    has_supplier = sim_cfg.supplier_model is not None and sim_cfg.supplier_model.infinite_stock
    has_policy_s = source == "policy_S"
    if not has_inv and not has_supplier and not has_policy_s:
        return None

    def _set_initial_inventory(state: SimState, mask: torch.Tensor | None = None) -> None:
        if mask is None:
            inv_tensor = build_initial_inventory_tensor(
                sim_cfg,
                graph,
                device,
                policy_config=policy_config,
            )
            state._initial_inventory = inv_tensor
            B = state.inventory.shape[0]
            state.inventory[:] = inv_tensor.unsqueeze(0).expand(B, -1, -1)

    return _set_initial_inventory


@dataclass
class SimState:
    """Flat dataclass holding all per-environment simulator state tensors.

    Do not construct directly; use :meth:`zeros` to create an initial state.

    Attributes
    ----------
    inventory : Tensor, shape (B, N, K), float32
        On-hand inventory at every node after all period events.
    pipeline : Tensor, shape (B, E, K, L_max), float32
        In-transit inventory indexed by (edge, SKU, remaining-periods-to-arrival).
        Slot 0 (index 0 along the last axis) holds orders arriving next period.
    time_step : Tensor, shape (B,), int64
        Current period index within the episode for each environment.
    done : Tensor, shape (B,), bool
        True for environments that have reached their terminal step.
    lost_sales : Tensor, shape (B, N_ret, K), float32
        Lost-sales quantities realized in the most recent step.
    demand : Tensor, shape (B, N_ret, K), float32
        Demand realizations from the most recent step.
    costs : Tensor, shape (B, 5), float32
        Decomposed cost components for the most recent step.
        Column order: [holding, lost_sales_penalty, fixed_ordering,
                       variable_ordering, shipping].
    realized_shipments : Tensor, shape (B, E, K), float32
        Post-rationing realized shipments from the most recent step.
        Set by :func:`transition.step` after constraint enforcement.
    cumulative_cost : Tensor, shape (B,), float32
        Episode-accumulated total cost across all completed steps.
    cumulative_costs_by_component : Tensor, shape (B, 5), float32
        Episode-accumulated per-component costs.  Column order matches
        ``costs``: [holding, lost_sales_penalty, fixed_ordering,
                    variable_ordering, shipping].
    cumulative_lost_sales : Tensor, shape (B, N_ret, K), float32
        Episode-accumulated lost-sales quantities.
    cumulative_demand : Tensor, shape (B, N_ret, K), float32
        Episode-accumulated demand quantities.
    stockout_steps : Tensor, shape (B, N_ret, K), int64
        Per-retailer per-SKU count of steps where lost_sales > 0.
        Used for service-level computation.
    cumulative_inventory : Tensor, shape (B, N, K), float32
        Sum of end-of-period on-hand inventory across all steps.
        Dividing by ``measured_step_count`` gives the time-average inventory,
        used for inventory-turns and working-capital KPIs.
    measured_step_count : Tensor, shape (B,), int64
        Number of transitions represented by the metric accumulators. This is
        independent of physical ``time_step`` so a warm-up reset can preserve
        the evolved simulator state.
    inventory_after_arrivals : Tensor, shape (B, N, K), float32
        Start-of-period on-hand inventory after arrivals (step 2 value).
        Equal to I_{t-1} + R_t before shipment deductions and demand.
        Set by :func:`transition.step` during step 2.
    """

    # Core state (S)
    inventory: Tensor  # (B, N, K)        float32
    pipeline: Tensor  # (B, E, K, L_max)  float32
    time_step: Tensor  # (B,)              int64
    done: Tensor  # (B,)              bool

    # Per-step exogenous / derived quantities
    lost_sales: Tensor  # (B, N_ret, K)     float32
    demand: Tensor  # (B, N_ret, K)     float32
    costs: Tensor  # (B, 5)            float32
    realized_shipments: Tensor  # (B, E, K)         float32

    # KPI accumulators (reset with the environment)
    cumulative_cost: Tensor  # (B,)              float32
    cumulative_costs_by_component: Tensor  # (B, 5)            float32
    cumulative_lost_sales: Tensor  # (B, N_ret, K)     float32
    cumulative_demand: Tensor  # (B, N_ret, K)     float32
    stockout_steps: Tensor  # (B, N_ret, K)     int64
    cumulative_inventory: Tensor  # (B, N, K)         float32
    measured_step_count: Tensor  # (B,)               int64
    cumulative_on_hand_units: Tensor  # (B,)          float32
    cumulative_pipeline_units: Tensor  # (B,)         float32
    cumulative_requested_quantity: Tensor  # (B,)     float32
    cumulative_accepted_quantity: Tensor  # (B,)      float32
    positive_requested_action_lines: Tensor  # (B,)   int64
    positive_accepted_action_lines: Tensor  # (B,)    int64
    constraint_binding_action_lines: Tensor  # (B,)   int64

    # Step-2 intermediate (set each step by transition.step)
    inventory_after_arrivals: Tensor  # (B, N, K)         float32

    # Current policy-visible atomic snapshot. Resolvers assign it only after
    # complete validation.
    policy_inputs: PolicyInputs | None = None

    # Legacy point lead-time forecast retained until the policy replacement phase.
    lead_time_forecast: Tensor | None = None

    # Initial inventory template (N, K); applied on reset when set.
    _initial_inventory: Tensor | None = None

    # -----------------------------------------------------------------------
    # Subset extraction
    # -----------------------------------------------------------------------

    def subset(self, indices: Tensor) -> SimState:
        """Return a new SimState containing only the environments at *indices*.

        Parameters
        ----------
        indices:
            1-D int64 tensor of environment indices to extract.
        """
        return SimState(
            inventory=self.inventory[indices],
            pipeline=self.pipeline[indices],
            time_step=self.time_step[indices],
            done=self.done[indices],
            lost_sales=self.lost_sales[indices],
            demand=self.demand[indices],
            costs=self.costs[indices],
            realized_shipments=self.realized_shipments[indices],
            cumulative_cost=self.cumulative_cost[indices],
            cumulative_costs_by_component=self.cumulative_costs_by_component[indices],
            cumulative_lost_sales=self.cumulative_lost_sales[indices],
            cumulative_demand=self.cumulative_demand[indices],
            stockout_steps=self.stockout_steps[indices],
            cumulative_inventory=self.cumulative_inventory[indices],
            measured_step_count=self.measured_step_count[indices],
            cumulative_on_hand_units=self.cumulative_on_hand_units[indices],
            cumulative_pipeline_units=self.cumulative_pipeline_units[indices],
            cumulative_requested_quantity=self.cumulative_requested_quantity[indices],
            cumulative_accepted_quantity=self.cumulative_accepted_quantity[indices],
            positive_requested_action_lines=self.positive_requested_action_lines[indices],
            positive_accepted_action_lines=self.positive_accepted_action_lines[indices],
            constraint_binding_action_lines=self.constraint_binding_action_lines[indices],
            inventory_after_arrivals=self.inventory_after_arrivals[indices],
            policy_inputs=(None if self.policy_inputs is None else _subset_policy_inputs(self.policy_inputs, indices)),
            lead_time_forecast=(None if self.lead_time_forecast is None else self.lead_time_forecast[indices]),
        )

    # -----------------------------------------------------------------------
    # Factory
    # -----------------------------------------------------------------------

    @classmethod
    def zeros(
        cls,
        batch_size: int,
        graph: CompiledGraph,
        L_max: int,
        device: torch.device | str,
    ) -> SimState:
        """Create a zero-initialised SimState on *device*.

        Parameters
        ----------
        batch_size:
            Number of parallel environments (B).
        graph:
            Compiled graph produced by Phase 1B.  Provides N, E, K, N_ret.
        L_max:
            Maximum lead time in periods. Determined by the lead-time config,
            not by the graph compiler.
        device:
            PyTorch device string or object (e.g. ``"cpu"``, ``"cuda:0"``).
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if L_max <= 0:
            raise ValueError(f"L_max must be positive, got {L_max}")

        dev = torch.device(device)
        B = batch_size
        N = graph.num_nodes
        E = graph.num_edges
        K = graph.num_skus
        N_ret = int(graph.retailer_mask.sum().item())

        def _f(*shape: int) -> Tensor:
            return torch.zeros(list(shape), dtype=torch.float32, device=dev)

        def _i(*shape: int) -> Tensor:
            return torch.zeros(list(shape), dtype=torch.int64, device=dev)

        def _b(*shape: int) -> Tensor:
            return torch.zeros(list(shape), dtype=torch.bool, device=dev)

        return cls(
            inventory=_f(B, N, K),
            pipeline=_f(B, E, K, L_max),
            time_step=_i(B),
            done=_b(B),
            lost_sales=_f(B, N_ret, K),
            demand=_f(B, N_ret, K),
            costs=_f(B, 5),
            realized_shipments=_f(B, E, K),
            cumulative_cost=_f(B),
            cumulative_costs_by_component=_f(B, 5),
            cumulative_lost_sales=_f(B, N_ret, K),
            cumulative_demand=_f(B, N_ret, K),
            stockout_steps=_i(B, N_ret, K),
            cumulative_inventory=_f(B, N, K),
            measured_step_count=_i(B),
            cumulative_on_hand_units=_f(B),
            cumulative_pipeline_units=_f(B),
            cumulative_requested_quantity=_f(B),
            cumulative_accepted_quantity=_f(B),
            positive_requested_action_lines=_i(B),
            positive_accepted_action_lines=_i(B),
            constraint_binding_action_lines=_i(B),
            inventory_after_arrivals=_f(B, N, K),
            policy_inputs=None,
            lead_time_forecast=None,
        )

    # -----------------------------------------------------------------------
    # Initial inventory
    # -----------------------------------------------------------------------

    def apply_initial_inventory(
        self,
        sim_config: SimulatorConfig,
        graph: CompiledGraph,
        policy_config: SSPolicyConfig | None = None,
    ) -> None:
        """Build and store initial inventory from config, then apply it.

        After this call, ``reset(mask)`` will restore the initial inventory
        values for flagged environments instead of zeroing them.

        Handles explicit per-node values, ``policy_S`` derivation, and
        supplier-model infinite-stock sentinels.

        Parameters
        ----------
        sim_config:
            Simulator config with ``initial_inventory``,
            ``initial_inventory_source``, and ``supplier_model`` sections.
        graph:
            Compiled graph providing node name → index mapping.
        policy_config:
            Required when ``initial_inventory_source == "policy_S"``.
        """
        init_inv = build_initial_inventory_tensor(
            sim_config,
            graph,
            self.inventory.device,
            policy_config=policy_config,
        )
        self._initial_inventory = init_inv
        B = self.inventory.shape[0]
        self.inventory[:] = init_inv.unsqueeze(0).expand(B, -1, -1)

    # -----------------------------------------------------------------------
    # Reset
    # -----------------------------------------------------------------------

    def reset_metrics(self, mask: Tensor | None = None) -> None:
        """Zero metric accumulators while preserving physical state and time.

        ``inventory``, ``pipeline``, ``time_step``, ``done``, and per-step
        values are deliberately untouched. With ``mask=None`` all batch rows
        are reset; otherwise only selected rows are changed.
        """
        batch_size = self.inventory.shape[0]
        if mask is None:
            mask = torch.ones(batch_size, dtype=torch.bool, device=self.inventory.device)
        if mask.dtype != torch.bool or mask.shape != (batch_size,):
            raise ValueError(
                "metric-reset mask must be Boolean with shape "
                f"({batch_size},), got dtype={mask.dtype}, shape={tuple(mask.shape)}"
            )
        if mask.device != self.inventory.device:
            raise ValueError(
                f"metric-reset mask must be on the simulator device {self.inventory.device}, got {mask.device}"
            )

        def _zero(tensor: Tensor) -> None:
            expanded_mask = mask.reshape((batch_size,) + (1,) * (tensor.ndim - 1))
            tensor.copy_(torch.where(expanded_mask, 0, tensor))

        for tensor in (
            self.cumulative_cost,
            self.cumulative_costs_by_component,
            self.cumulative_lost_sales,
            self.cumulative_demand,
            self.stockout_steps,
            self.cumulative_inventory,
            self.measured_step_count,
            self.cumulative_on_hand_units,
            self.cumulative_pipeline_units,
            self.cumulative_requested_quantity,
            self.cumulative_accepted_quantity,
            self.positive_requested_action_lines,
            self.positive_accepted_action_lines,
            self.constraint_binding_action_lines,
        ):
            _zero(tensor)

    def reset(self, mask: Tensor) -> None:
        """Zero all state tensors for environments flagged by *mask*.

        Parameters
        ----------
        mask:
            Boolean tensor of shape ``(B,)``.  Environments where
            ``mask[b] == True`` are reset to their zero-initialised values.
            Environments where ``mask[b] == False`` are left unchanged.
        """
        if mask.shape != (self.inventory.shape[0],):
            raise ValueError(f"mask shape {tuple(mask.shape)} does not match batch size {self.inventory.shape[0]}")

        def _mask_for(tensor: Tensor) -> Tensor:
            return mask.reshape((mask.shape[0],) + (1,) * (tensor.ndim - 1))

        def _reset_with_mask(tensor: Tensor, reset_value: Tensor | float | int) -> None:
            tensor.copy_(torch.where(_mask_for(tensor), reset_value, tensor))

        if self._initial_inventory is not None:
            initial_inventory = self._initial_inventory.unsqueeze(0).expand_as(self.inventory)
            _reset_with_mask(self.inventory, initial_inventory)
        else:
            _reset_with_mask(self.inventory, 0.0)
        _reset_with_mask(self.pipeline, 0.0)
        _reset_with_mask(self.time_step, 0)
        _reset_with_mask(self.done, False)
        _reset_with_mask(self.lost_sales, 0.0)
        _reset_with_mask(self.demand, 0.0)
        _reset_with_mask(self.costs, 0.0)
        _reset_with_mask(self.realized_shipments, 0.0)
        self.reset_metrics(mask)
        _reset_with_mask(self.inventory_after_arrivals, 0.0)
        self.policy_inputs = None
        if self.lead_time_forecast is not None:
            _reset_with_mask(self.lead_time_forecast, 0.0)


def _subset_policy_inputs(inputs: PolicyInputs, indices: Tensor) -> PolicyInputs:
    """Slice batched forecasts while retaining the shared costs object."""
    from inventory_lab.sim.forecast import ForecastMoments
    from inventory_lab.sim.policy_inputs import PolicyInputs

    return PolicyInputs(
        demand_forecast=ForecastMoments(
            mu=inputs.demand_forecast.mu[indices],
            sigma=inputs.demand_forecast.sigma[indices],
        ),
        lead_time_forecast=ForecastMoments(
            mu=inputs.lead_time_forecast.mu[indices],
            sigma=inputs.lead_time_forecast.sigma[indices],
        ),
        costs=inputs.costs,
    )
