"""Forecast-aware dynamic safety-stock policy.

The policy resolves the primary-supply tree once, rolls retail demand moments
up that tree, and precomputes the forecast-independent terms of the daily
``(s, S)`` calculation. Each call recomputes the thresholds from the current
policy-visible edge lead-time forecast.
"""

from __future__ import annotations

import torch
from torch import Tensor

from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.costs import CostModule
from inventory_lab.sim.demand import DemandSampler
from inventory_lab.sim.state import SimState


class ForecastSSPolicy:
    """Dynamic ``(s, S)`` policy driven by an edge lead-time forecast.

    The returned tensor contains unconstrained requests. Shipment bounds,
    inventory rationing, and capacity constraints remain the responsibility of
    the simulator transition.
    """

    def __init__(
        self,
        graph: CompiledGraph,
        demand_sampler: DemandSampler,
        cost_module: CostModule,
    ) -> None:
        self.graph = graph
        _validate_inputs(graph, demand_sampler, cost_module)

        primary_action_idx = _build_all_primary_actions(graph)
        valid_primary = primary_action_idx >= 0
        primary_edge_idx = torch.full_like(primary_action_idx, -1)
        primary_edge_idx[valid_primary] = graph.action_edge[primary_action_idx[valid_primary]]

        demand_mean, demand_std, reachable_penalty = _roll_up_demand_moments(
            graph,
            demand_sampler,
            cost_module,
            primary_action_idx,
            primary_edge_idx,
        )
        active_pairs = valid_primary & (demand_mean > 0)
        active_node_idx, active_sku_idx = torch.where(active_pairs)
        active_action_idx = primary_action_idx[active_node_idx, active_sku_idx]
        active_edge_idx = primary_edge_idx[active_node_idx, active_sku_idx]

        fixed_order_cost = cost_module.fixed_costs_per_edge[active_edge_idx]
        holding_cost = cost_module.holding_costs[active_node_idx, active_sku_idx]
        lost_sales_penalty = reachable_penalty[active_node_idx, active_sku_idx]
        active_demand_mean = demand_mean[active_node_idx, active_sku_idx]
        active_demand_std = demand_std[active_node_idx, active_sku_idx]

        _require_strictly_positive("K", fixed_order_cost)
        _require_strictly_positive("h", holding_cost)
        _require_strictly_positive("p", lost_sales_penalty)
        _require_strictly_positive("demand mean", active_demand_mean)
        if bool((~torch.isfinite(active_demand_std) | (active_demand_std < 0)).any()):
            raise ValueError("active demand standard deviations must be finite and non-negative")

        q0 = torch.sqrt(2.0 * fixed_order_cost * active_demand_mean / holding_cost)
        service_level = (lost_sales_penalty * active_demand_mean) / (
            lost_sales_penalty * active_demand_mean + holding_cost * q0
        )
        if bool((~torch.isfinite(service_level) | (service_level <= 0) | (service_level >= 1)).any()):
            raise ValueError("active service levels must lie strictly between zero and one")
        order_quantity = torch.ceil(q0).clamp_min(1.0)
        normal_quantile: Tensor = torch.special.ndtri(service_level)

        active_action_mask = torch.zeros(
            graph.num_actions,
            dtype=torch.bool,
            device=graph.device,
        )
        active_action_mask[active_action_idx] = True
        active_action_count = active_action_idx.numel()
        primary_action_count = int(valid_primary.sum().item())

        self._primary_action_idx = primary_action_idx
        self._primary_edge_idx = primary_edge_idx
        self._demand_mean = demand_mean
        self._demand_std = demand_std
        self._active_node_idx = active_node_idx
        self._active_sku_idx = active_sku_idx
        self._active_action_idx = active_action_idx
        self._active_edge_idx = active_edge_idx
        self._active_demand_mean = active_demand_mean
        self._active_demand_std = active_demand_std
        self._fixed_order_cost = fixed_order_cost
        self._holding_cost = holding_cost
        self._lost_sales_penalty = lost_sales_penalty
        self._order_quantity = order_quantity
        self._service_level = service_level
        self._normal_quantile = normal_quantile
        self._active_action_mask = active_action_mask
        self._active_action_count = active_action_count
        self._inactive_primary_count = primary_action_count - active_action_count
        self._has_active_actions = active_action_count > 0
        self._ip_buffer: Tensor | None = None

    @property
    def primary_action_idx(self) -> Tensor:
        """Primary flat-action index for every node/SKU, or ``-1``."""
        return self._primary_action_idx

    @property
    def primary_edge_idx(self) -> Tensor:
        """Primary inbound edge index for every node/SKU, or ``-1``."""
        return self._primary_edge_idx

    @property
    def demand_mean(self) -> Tensor:
        """Primary-tree downstream demand mean for every node/SKU."""
        return self._demand_mean

    @property
    def demand_std(self) -> Tensor:
        """Primary-tree downstream demand standard deviation per node/SKU."""
        return self._demand_std

    @property
    def active_node_idx(self) -> Tensor:
        """Destination node indices for active policy lines."""
        return self._active_node_idx

    @property
    def active_sku_idx(self) -> Tensor:
        """SKU indices for active policy lines."""
        return self._active_sku_idx

    @property
    def active_action_idx(self) -> Tensor:
        """Flat action indices for active policy lines."""
        return self._active_action_idx

    @property
    def active_edge_idx(self) -> Tensor:
        """Primary inbound edge indices for active policy lines."""
        return self._active_edge_idx

    @property
    def fixed_order_cost(self) -> Tensor:
        """Resolved ``K`` values for active policy lines."""
        return self._fixed_order_cost

    @property
    def holding_cost(self) -> Tensor:
        """Resolved ``h`` values for active policy lines."""
        return self._holding_cost

    @property
    def lost_sales_penalty(self) -> Tensor:
        """Resolved reachable ``p`` values for active policy lines."""
        return self._lost_sales_penalty

    @property
    def order_quantity(self) -> Tensor:
        """Precomputed integral economic order quantities ``Q``."""
        return self._order_quantity

    @property
    def service_level(self) -> Tensor:
        """Precomputed critical ratios for active policy lines."""
        return self._service_level

    @property
    def normal_quantile(self) -> Tensor:
        """Precomputed standard-Normal quantiles for active policy lines."""
        return self._normal_quantile

    @property
    def active_action_mask(self) -> Tensor:
        """Boolean mask of active flat action identities."""
        return self._active_action_mask.clone()

    @property
    def active_action_count(self) -> int:
        """Number of strictly-positive-demand primary action lines."""
        return self._active_action_count

    @property
    def inactive_primary_count(self) -> int:
        """Number of primary lines suppressed by zero downstream demand."""
        return self._inactive_primary_count

    def compute_reorder_levels(self, lead_time_forecast: Tensor) -> tuple[Tensor, Tensor]:
        """Compute integral active-line ``s`` and ``S`` from edge forecasts."""
        _validate_forecast(
            lead_time_forecast,
            batch_size=lead_time_forecast.shape[0] if lead_time_forecast.ndim > 0 else 0,
            graph=self.graph,
        )
        forecast = lead_time_forecast[:, self._active_edge_idx]
        reorder_point = torch.ceil(
            self._active_demand_mean.unsqueeze(0) * forecast
            + self._normal_quantile.unsqueeze(0) * self._active_demand_std.unsqueeze(0) * torch.sqrt(forecast)
        )
        order_up_to = reorder_point + self._order_quantity.unsqueeze(0)
        return reorder_point, order_up_to

    def __call__(self, state: SimState) -> Tensor:
        """Return dense, nonnegative, unconstrained requests for ``state``."""
        _validate_state(state, self.graph)
        forecast = state.lead_time_forecast
        if forecast is None:
            raise ValueError("ForecastSSPolicy requires state.lead_time_forecast")

        batch_size = state.inventory.shape[0]
        _validate_forecast(forecast, batch_size=batch_size, graph=self.graph)
        actions = torch.zeros(
            batch_size,
            self.graph.num_actions,
            dtype=torch.float32,
            device=state.inventory.device,
        )
        if not self._has_active_actions:
            return actions

        if (
            self._ip_buffer is None
            or self._ip_buffer.shape[0] != batch_size
            or self._ip_buffer.device != state.inventory.device
        ):
            self._ip_buffer = torch.zeros(
                batch_size,
                self.graph.num_nodes,
                self.graph.num_skus,
                dtype=torch.float32,
                device=state.inventory.device,
            )
        inventory_position = _compute_inventory_position(
            state,
            self.graph,
            self._ip_buffer,
        )
        active_ip = inventory_position[:, self._active_node_idx, self._active_sku_idx]
        reorder_point, order_up_to = self.compute_reorder_levels(forecast)
        requests = torch.where(
            active_ip <= reorder_point,
            (order_up_to - active_ip).clamp_min(0.0),
            0.0,
        )
        actions.scatter_(
            1,
            self._active_action_idx.unsqueeze(0).expand(batch_size, -1),
            requests,
        )
        return actions


def _build_all_primary_actions(graph: CompiledGraph) -> Tensor:
    """Map every serviceable node/SKU to its primary inbound action."""
    primary_map = torch.full(
        (graph.num_nodes, graph.num_skus),
        -1,
        dtype=torch.int64,
        device=graph.device,
    )
    action_lookup = {
        (int(edge_idx), int(sku_idx)): action_idx
        for action_idx, (edge_idx, sku_idx) in enumerate(
            zip(
                graph.action_edge.detach().cpu().tolist(),
                graph.action_sku.detach().cpu().tolist(),
                strict=True,
            )
        )
    }
    edge_sku_mask = graph.edge_sku_mask.detach().cpu().tolist()
    edge_priority = graph.edge_priority.detach().cpu().tolist()
    inbound_edges = graph.inbound_edges.detach().cpu().tolist()

    for node_idx, inbound_row in enumerate(inbound_edges):
        valid_inbound = [edge_idx for edge_idx in inbound_row if edge_idx >= 0]
        for sku_idx in range(graph.num_skus):
            candidates = [
                (edge_priority[edge_idx], edge_idx) for edge_idx in valid_inbound if edge_sku_mask[edge_idx][sku_idx]
            ]
            if not candidates:
                continue
            _, primary_edge = min(candidates)
            try:
                primary_map[node_idx, sku_idx] = action_lookup[(primary_edge, sku_idx)]
            except KeyError as exc:
                raise ValueError(
                    "eligible primary edge/SKU is missing from the flat action mapping: "
                    f"node={node_idx}, edge={primary_edge}, sku={sku_idx}"
                ) from exc

    return primary_map


def _roll_up_demand_moments(
    graph: CompiledGraph,
    demand_sampler: DemandSampler,
    cost_module: CostModule,
    primary_action_idx: Tensor,
    primary_edge_idx: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Aggregate each retail demand stream once along its primary path."""
    num_nodes = graph.num_nodes
    num_skus = graph.num_skus
    primary_action = primary_action_idx.detach().cpu().tolist()
    primary_edge = primary_edge_idx.detach().cpu().tolist()
    edge_src = graph.edge_src.detach().cpu().tolist()
    retailer_nodes = graph.retailer_indices.detach().cpu().tolist()
    retail_mean = demand_sampler.mu.detach().cpu().tolist()
    retail_std = demand_sampler.sigma.detach().cpu().tolist()
    retail_penalty = cost_module.lost_sales_penalties.detach().cpu().tolist()

    means = [[0.0] * num_skus for _ in range(num_nodes)]
    variances = [[0.0] * num_skus for _ in range(num_nodes)]
    penalties = [[0.0] * num_skus for _ in range(num_nodes)]

    for retailer_pos, retailer_node in enumerate(retailer_nodes):
        for sku_idx in range(num_skus):
            mean = float(retail_mean[retailer_pos][sku_idx])
            variance = float(retail_std[retailer_pos][sku_idx]) ** 2
            penalty = float(retail_penalty[retailer_pos][sku_idx])
            node_idx = retailer_node
            visited: set[int] = set()
            while primary_action[node_idx][sku_idx] >= 0:
                if node_idx in visited:
                    raise ValueError(f"cycle detected in primary-supply topology for node={node_idx}, sku={sku_idx}")
                visited.add(node_idx)
                means[node_idx][sku_idx] += mean
                variances[node_idx][sku_idx] += variance
                penalties[node_idx][sku_idx] = max(
                    penalties[node_idx][sku_idx],
                    penalty,
                )
                edge_idx = primary_edge[node_idx][sku_idx]
                if edge_idx < 0 or edge_idx >= graph.num_edges:
                    raise ValueError(
                        "primary action resolved to an invalid edge index: "
                        f"node={node_idx}, sku={sku_idx}, edge={edge_idx}"
                    )
                node_idx = edge_src[edge_idx]

    device = graph.device
    demand_mean = torch.tensor(means, dtype=torch.float32, device=device)
    demand_std = torch.sqrt(torch.tensor(variances, dtype=torch.float32, device=device))
    reachable_penalty = torch.tensor(penalties, dtype=torch.float32, device=device)
    return demand_mean, demand_std, reachable_penalty


def _compute_inventory_position(
    state: SimState,
    graph: CompiledGraph,
    buffer: Tensor | None = None,
) -> Tensor:
    """Compute on-hand plus all inbound pipeline inventory per node/SKU."""
    batch_size = state.inventory.shape[0]
    pipeline_total = state.pipeline.sum(dim=-1)
    destinations = graph.edge_dst.view(1, -1, 1).expand(
        batch_size,
        -1,
        graph.num_skus,
    )
    inbound_pipeline = torch.zeros_like(state.inventory) if buffer is None else buffer.zero_()
    inbound_pipeline.scatter_add_(1, destinations, pipeline_total)
    return state.inventory + inbound_pipeline


def _validate_inputs(
    graph: CompiledGraph,
    demand_sampler: DemandSampler,
    cost_module: CostModule,
) -> None:
    """Validate graph, demand, and cost tensor contracts used by the policy."""
    expected_graph_shapes = {
        "edge_src": (graph.num_edges,),
        "edge_dst": (graph.num_edges,),
        "edge_priority": (graph.num_edges,),
        "edge_sku_mask": (graph.num_edges, graph.num_skus),
        "action_edge": (graph.num_actions,),
        "action_sku": (graph.num_actions,),
    }
    for name, expected_shape in expected_graph_shapes.items():
        value = getattr(graph, name)
        if value.shape != expected_shape:
            raise ValueError(f"graph.{name} must have shape {expected_shape}, got {tuple(value.shape)}")
        if value.device != graph.device:
            raise ValueError(f"graph.{name} must be on graph device {graph.device}, got {value.device}")
    if graph.inbound_edges.ndim != 2 or graph.inbound_edges.shape[0] != graph.num_nodes:
        raise ValueError(
            f"graph.inbound_edges must have shape (N, max_in_degree), got {tuple(graph.inbound_edges.shape)}"
        )
    if graph.retailer_indices.ndim != 1:
        raise ValueError("graph.retailer_indices must be one-dimensional")

    num_retailers = graph.retailer_indices.numel()
    expected_demand_shape = (num_retailers, graph.num_skus)
    for name, value in (("mu", demand_sampler.mu), ("sigma", demand_sampler.sigma)):
        if value.shape != expected_demand_shape:
            raise ValueError(f"demand_sampler.{name} must have shape {expected_demand_shape}, got {tuple(value.shape)}")
        if value.device != graph.device:
            raise ValueError(f"demand_sampler.{name} must be on graph device {graph.device}, got {value.device}")
    expected_cost_shapes = {
        "holding_costs": (graph.num_nodes, graph.num_skus),
        "lost_sales_penalties": expected_demand_shape,
        "fixed_costs_per_edge": (graph.num_edges,),
    }
    for name, expected_shape in expected_cost_shapes.items():
        value = getattr(cost_module, name)
        if value.shape != expected_shape:
            raise ValueError(f"cost_module.{name} must have shape {expected_shape}, got {tuple(value.shape)}")
        if value.device != graph.device:
            raise ValueError(f"cost_module.{name} must be on graph device {graph.device}, got {value.device}")

    if bool(
        (
            (graph.action_edge < 0)
            | (graph.action_edge >= graph.num_edges)
            | (graph.action_sku < 0)
            | (graph.action_sku >= graph.num_skus)
        ).any()
    ):
        raise ValueError("flat action mapping contains an out-of-range edge or SKU index")
    if not bool(graph.edge_sku_mask[graph.action_edge, graph.action_sku].all()):
        raise ValueError("flat action mapping contains an ineligible edge/SKU pair")


def _validate_state(state: SimState, graph: CompiledGraph) -> None:
    """Validate state tensors read by the policy."""
    if state.inventory.ndim != 3 or state.inventory.shape[1:] != (
        graph.num_nodes,
        graph.num_skus,
    ):
        raise ValueError(f"state.inventory must have shape (B, N, K), got {tuple(state.inventory.shape)}")
    batch_size = state.inventory.shape[0]
    if state.pipeline.ndim != 4 or state.pipeline.shape[:3] != (
        batch_size,
        graph.num_edges,
        graph.num_skus,
    ):
        raise ValueError(f"state.pipeline must have shape (B, E, K, L_max), got {tuple(state.pipeline.shape)}")
    if state.inventory.dtype != torch.float32 or state.pipeline.dtype != torch.float32:
        raise ValueError("state inventory and pipeline tensors must have dtype torch.float32")
    if state.inventory.device != graph.device or state.pipeline.device != graph.device:
        raise ValueError(f"state inventory and pipeline tensors must be on {graph.device}")


def _validate_forecast(
    forecast: Tensor,
    *,
    batch_size: int,
    graph: CompiledGraph,
) -> None:
    """Validate the policy-visible forecast tensor contract."""
    expected_shape = (batch_size, graph.num_edges)
    if forecast.shape != expected_shape:
        raise ValueError(f"lead_time_forecast must have shape {expected_shape}, got {tuple(forecast.shape)}")
    if forecast.device != graph.device:
        raise ValueError(f"lead_time_forecast must be on graph device {graph.device}, got {forecast.device}")
    if forecast.dtype != torch.float32:
        raise ValueError(f"lead_time_forecast must have dtype torch.float32, got {forecast.dtype}")
    if not bool(torch.isfinite(forecast).all()):
        raise ValueError("lead_time_forecast must contain only finite values")
    if not bool((forecast > 0).all()):
        raise ValueError("lead_time_forecast must contain only positive values")


def _require_strictly_positive(name: str, values: Tensor) -> None:
    """Reject invalid inputs before safety-stock arithmetic is evaluated."""
    if values.numel() == 0:
        return
    if bool((~torch.isfinite(values) | (values <= 0)).any()):
        raise ValueError(f"active {name} values must be finite and strictly positive")


__all__ = ["ForecastSSPolicy"]
