# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sparse deterministic planning approximation, never a simulator.

Columns are q[day, action], I[day, non-supplier, SKU], u[day, retailer, SKU].
Optional v[day, non-supplier, SKU] columns penalize safety-target shortfalls.
Observed pipeline bucket zero arrives on planning day zero. New q[t] arrives
on day t + round(mean lead time), with half ties rounded upward, clipped to
[1, L_max]. Only policy-visible forecasts and current physical state are read.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.policy_inputs import validate_policy_inputs
from inventory_lab.sim.state import SimState
from parent_config import LPConfig
from scipy.sparse import coo_matrix, csr_matrix


@dataclass
class LinearProgram:
    matrix: csr_matrix
    objective: np.ndarray
    row_lower: np.ndarray
    row_upper: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    num_actions: int
    observation_roundoff: dict = field(default_factory=dict)

    @classmethod
    def from_npz(cls, path: Path) -> "LinearProgram":
        """Reload a retained numerical failure without native simulation state."""
        with np.load(path, allow_pickle=False) as data:
            return cls(
                matrix=csr_matrix(
                    (data["data"], data["indices"], data["indptr"]),
                    shape=tuple(data["shape"]),
                ),
                num_actions=int(data["num_actions"]),
                **{
                    name: data[name]
                    for name in (
                        "objective",
                        "row_lower",
                        "row_upper",
                        "lower",
                        "upper",
                    )
                },
            )

    def residuals(self, solution: np.ndarray) -> tuple[float, float]:
        """Maximum absolute and componentwise scaled primal violations."""
        if solution.shape != self.objective.shape or not np.isfinite(solution).all():
            raise ValueError("Solver returned an invalid/nonfinite primal vector")
        activity = self.matrix @ solution
        violation = np.concatenate(
            (
                np.maximum(self.row_lower - activity, 0),
                np.maximum(activity - self.row_upper, 0),
                np.maximum(self.lower - solution, 0),
                np.maximum(solution - self.upper, 0),
            )
        )
        bounds = np.concatenate(
            (self.row_lower, self.row_upper, self.lower, self.upper)
        )
        scale = 1 + np.where(np.isfinite(bounds), np.abs(bounds), 0)
        return float(violation.max(initial=0)), float(
            (violation / scale).max(initial=0)
        )


class Formulation:
    """Keep invariant topology on CPU; cache CSR matrices by rounded lead times."""

    def __init__(self, graph: CompiledGraph, config: LPConfig):
        self.graph = graph
        self.config = config
        self.nodes = np.flatnonzero(~graph.supplier_mask.cpu().numpy())
        self.retailers = graph.retailer_indices.cpu().numpy()
        self.edges = graph.action_edge.cpu().numpy()
        self.skus = graph.action_sku.cpu().numpy()
        self.action_position = np.full(
            (graph.num_edges, graph.num_skus), -1, dtype=np.int64
        )
        self.action_position[self.edges, self.skus] = np.arange(graph.num_actions)
        self.src = graph.edge_src.cpu().numpy()
        self.dst = graph.edge_dst.cpu().numpy()
        self.node_position = {int(n): i for i, n in enumerate(self.nodes)}
        self.retail_position = {int(n): i for i, n in enumerate(self.retailers)}
        self.horizon = config.horizon
        self.actions = graph.num_actions
        self.stock_count = len(self.nodes) * graph.num_skus
        self.loss_count = len(self.retailers) * graph.num_skus
        self.q_count = self.horizon * self.actions
        self.i_offset = self.q_count
        self.u_offset = self.i_offset + self.horizon * self.stock_count
        self.v_offset = self.u_offset + self.horizon * self.loss_count
        self.safety_enabled = (
            config.retailer_safety_z > 0 or config.upstream_safety_z > 0
        )
        self.variables = self.v_offset + (
            self.horizon * self.stock_count if self.safety_enabled else 0
        )
        self.pools = graph.capacity_pools
        self.pool_indices = self.pools.edge_pool_idx.cpu().numpy()[self.edges]
        self.pool_coefficients = self.pools.pool_edge_coeff.cpu().numpy()[self.edges]
        self.supplier_limits = [
            (n, float(graph.supplier_out_cap[n]))
            for n in range(graph.num_nodes)
            if bool(graph.supplier_mask[n])
            and np.isfinite(float(graph.supplier_out_cap[n]))
        ]
        self.pool_count = len(self.pools.pool_daily_cap)
        self.capacity_count = self.pool_count + len(self.supplier_limits)
        self.balance_rows = self.horizon * self.stock_count
        self.capacity_end = self.balance_rows + self.horizon * self.capacity_count
        # Reachability supplies causal throughput estimates for optional buffer/cost
        # surrogates. A retailer contributes once per node/SKU, even with two paths.
        self.reachable = np.zeros(
            (graph.num_nodes, len(self.retailers), graph.num_skus), dtype=bool
        )
        for retailer, node in enumerate(self.retailers):
            self.reachable[node, retailer, :] = True
        eligibility = graph.edge_sku_mask.cpu().numpy()
        for _ in range(graph.num_nodes):
            for edge, (source, destination) in enumerate(
                zip(self.src, self.dst, strict=True)
            ):
                self.reachable[source] |= (
                    self.reachable[destination] & eligibility[edge]
                )
        # Native route priority selects moments only for the safety approximation.
        # Every eligible route remains available to the joint shipment LP.
        self.buffer_edge = np.full((len(self.nodes), graph.num_skus), -1, dtype=int)
        priority = graph.edge_priority.cpu().numpy()
        for position, node in enumerate(self.nodes):
            for sku in range(graph.num_skus):
                incoming = np.flatnonzero((self.dst == node) & eligibility[:, sku])
                if len(incoming):
                    self.buffer_edge[position, sku] = min(
                        incoming, key=lambda edge: (priority[edge], edge)
                    )
        self.matrix_cache: dict[tuple[int, ...], csr_matrix] = {}

    def matrix(self, lead_times: np.ndarray) -> csr_matrix:
        key = tuple(int(v) for v in lead_times)
        if key in self.matrix_cache:
            return self.matrix_cache[key]
        rows, columns, values = [], [], []

        def add(row: int, column: int, value: float) -> None:
            rows.append(row)
            columns.append(column)
            values.append(value)

        k_count = self.graph.num_skus
        for day in range(self.horizon):
            for position, node in enumerate(self.nodes):
                for sku in range(k_count):
                    row = day * self.stock_count + position * k_count + sku
                    add(row, self.i_offset + row, 1)
                    if day:
                        add(row, self.i_offset + row - self.stock_count, -1)
                    if int(node) in self.retail_position:
                        loss = self.retail_position[int(node)] * k_count + sku
                        add(row, self.u_offset + day * self.loss_count + loss, -1)
                    if self.safety_enabled:
                        safety_row = self.capacity_end + row
                        add(safety_row, self.i_offset + row, 1)
                        add(safety_row, self.v_offset + row, 1)
            for action, (edge, sku) in enumerate(
                zip(self.edges, self.skus, strict=True)
            ):
                column = day * self.actions + action
                source, destination = int(self.src[edge]), int(self.dst[edge])
                if source in self.node_position:
                    row = (
                        day * self.stock_count
                        + self.node_position[source] * k_count
                        + sku
                    )
                    add(row, column, 1)
                arrival_day = day + int(lead_times[edge])
                if arrival_day < self.horizon and destination in self.node_position:
                    row = (
                        arrival_day * self.stock_count
                        + self.node_position[destination] * k_count
                        + sku
                    )
                    add(row, column, -1)
                capacity_start = self.balance_rows + day * self.capacity_count
                pool = self.pool_indices[action]
                if pool >= 0:
                    add(
                        capacity_start + int(pool),
                        column,
                        float(self.pool_coefficients[action]),
                    )
                for index, (supplier, _) in enumerate(self.supplier_limits):
                    if source == supplier:
                        add(capacity_start + self.pool_count + index, column, 1)
        matrix = coo_matrix(
            (values, (rows, columns)),
            shape=(
                self.capacity_end + (self.balance_rows if self.safety_enabled else 0),
                self.variables,
            ),
            dtype=np.float64,
        ).tocsr()
        # Bound cache growth for externally changing forecast providers.
        if len(self.matrix_cache) >= 16:
            self.matrix_cache.clear()
        self.matrix_cache[key] = matrix
        return matrix

    def build(self, state: SimState, environment: int) -> LinearProgram:
        inputs = state.policy_inputs
        if inputs is None:
            raise ValueError("Current native policy_inputs are required")
        mean = (
            inputs.demand_forecast.mu[environment]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        demand = np.maximum(mean, 0)
        lead_mean = inputs.lead_time_forecast.mu[environment].detach().cpu().numpy()
        lead_times = np.clip(
            np.floor(lead_mean + 0.5), 1, state.pipeline.shape[-1]
        ).astype(int)
        matrix = self.matrix(lead_times)
        rhs = np.zeros(
            (self.horizon, len(self.nodes), self.graph.num_skus), dtype=np.float64
        )
        for retailer, node in enumerate(self.retailers):
            rhs[:, self.node_position[int(node)], :] -= demand[retailer]
        # Native float32 stock arithmetic can leave a tiny negative balance.
        # It is not usable stock: imposing it in an exact nonnegative LP can
        # make conservation infeasible. Normalize only already-tolerated noise
        # in planning copies, retaining the original native state unchanged.
        observation_roundoff = {}
        observed = {}
        for name, value in (
            ("inventory", state.inventory[environment, self.nodes]),
            ("pipeline", state.pipeline[environment]),
        ):
            array = value.detach().cpu().numpy()
            if (
                not np.isfinite(array).all()
                or (array < -self.config.negative_tolerance).any()
            ):
                raise ValueError(f"Invalid physical {name}")
            negative = array < 0
            if negative.any():
                magnitudes = -array[negative].astype(np.float64)
                observation_roundoff[name] = {
                    "count": int(negative.sum()),
                    "units": float(magnitudes.sum()),
                    "maximum": float(magnitudes.max()),
                }
            observed[name] = np.maximum(array, 0)
        pipeline = observed["pipeline"]
        days = min(self.horizon, pipeline.shape[-1])
        for edge, destination in enumerate(self.dst):
            if int(destination) in self.node_position:
                rhs[:days, self.node_position[int(destination)], :] += pipeline[
                    edge, :, :days
                ].T
        rhs[0] += observed["inventory"]
        row_lower = np.full(matrix.shape[0], -np.inf, dtype=np.float64)
        row_upper = np.zeros(matrix.shape[0], dtype=np.float64)
        row_lower[: self.balance_rows] = rhs.ravel()
        row_upper[: self.balance_rows] = rhs.ravel()
        capacity = row_upper[self.balance_rows : self.capacity_end].reshape(
            self.horizon, self.capacity_count
        )
        if self.pool_count:
            if (
                self.pools.pool_bucket_daily_caps.numel()
                and self.pools.bucket_day_boundaries.numel() > 1
            ):
                day = (
                    int(state.time_step[environment]) + np.arange(self.horizon)
                ) % self.pools.cycle_length
                bucket = (
                    np.searchsorted(
                        self.pools.bucket_day_boundaries.cpu().numpy(),
                        day,
                        side="right",
                    )
                    - 1
                )
                capacity[:, : self.pool_count] = (
                    self.pools.pool_bucket_daily_caps.cpu().numpy()[:, bucket].T
                )
            else:
                capacity[:, : self.pool_count] = self.pools.pool_daily_cap.cpu().numpy()
        for index, (_, limit) in enumerate(self.supplier_limits):
            capacity[:, self.pool_count + index] = limit
        costs = inputs.costs
        shipment_cost = (
            (costs.variable_order + costs.shipping)
            .detach()
            .cpu()
            .numpy()[self.edges, self.skus]
        )
        objective = np.concatenate(
            (
                np.tile(shipment_cost, self.horizon),
                np.tile(
                    costs.holding.detach().cpu().numpy()[self.nodes].ravel(),
                    self.horizon,
                ),
                np.tile(
                    costs.lost_sales_penalty.detach().cpu().numpy().ravel(),
                    self.horizon,
                ),
            )
        ).astype(np.float64)
        rates = (self.reachable * demand[None, :, :]).sum(axis=1)
        periods = np.ones(self.actions, dtype=np.int64)
        if self.config.review_period > 1 and self.config.review_strength > 0:
            # A soft *linear* calendar price surrogate for omitted setup charges.
            # Urgent off-cycle orders remain available and requests are untouched.
            throughput = rates[self.dst[self.edges], self.skus]
            surcharge = (
                self.config.review_strength
                * costs.fixed_order.cpu().numpy()[self.edges]
                / np.maximum(throughput, self.config.review_throughput_floor)
            )
            periods = np.full(self.actions, self.config.review_period, dtype=np.int64)
            if self.config.review_rule == "eoq":
                holding = costs.holding.cpu().numpy()[self.dst[self.edges], self.skus]
                fixed = costs.fixed_order.cpu().numpy()[self.edges]
                # Minimize approximate holding h*mu*P/2 + activation F/P.
                # Periods depend only on current forecasts/costs, never LP variables.
                desired = self.config.eoq_scale * np.sqrt(
                    2 * fixed / np.maximum(holding * throughput, 1e-8)
                )
                periods = np.clip(
                    np.floor(desired + 0.5), 1, self.config.review_period
                ).astype(np.int64)
            phases = self.review_phases(lead_times, periods)
            off_cycle = (
                int(state.time_step[environment])
                + np.arange(self.horizon)[:, None]
                - phases[None, :]
            ) % periods[None, :] != 0
            objective[: self.q_count] += (off_cycle * surcharge[None, :]).ravel()
        if self.safety_enabled:
            sigma = (
                inputs.demand_forecast.sigma[environment]
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            variance = (self.reachable * (sigma * sigma)[None, :, :]).sum(axis=1)
            lead_sigma = inputs.lead_time_forecast.sigma[environment].cpu().numpy()
            targets = np.zeros((len(self.nodes), self.graph.num_skus), dtype=np.float64)
            for position, node in enumerate(self.nodes):
                z = (
                    self.config.retailer_safety_z
                    if int(node) in self.retail_position
                    else self.config.upstream_safety_z
                )
                for sku, edge in enumerate(self.buffer_edge[position]):
                    if edge >= 0:
                        review_days = (
                            periods[self.action_position[edge, sku]]
                            if self.config.safety_window == "review"
                            else 1
                        )
                        uncertainty = (lead_mean[edge] + review_days) * variance[
                            node, sku
                        ] + rates[node, sku] ** 2 * lead_sigma[edge] ** 2
                        targets[position, sku] = z * np.sqrt(uncertainty)
            row_lower[self.capacity_end :] = np.tile(targets.ravel(), self.horizon)
            row_upper[self.capacity_end :] = np.inf
            objective = np.concatenate(
                (objective, np.full(self.balance_rows, self.config.safety_penalty))
            )
        lower = np.zeros(self.variables, dtype=np.float64)
        upper = np.full(self.variables, np.inf, dtype=np.float64)
        upper[: self.q_count] = np.tile(
            self.graph.edge_ship_bounds.cpu().numpy()[self.edges, 1], self.horizon
        )
        upper[self.u_offset : self.v_offset] = np.tile(demand.ravel(), self.horizon)
        return LinearProgram(
            matrix,
            objective,
            row_lower,
            row_upper,
            lower,
            upper,
            self.actions,
            observation_roundoff,
        )

    def review_phases(
        self, lead_times: np.ndarray, periods: np.ndarray | None = None
    ) -> np.ndarray:
        """Optional DAG calendar aligns review phase origins by mean lead times.

        Distance is the longest eligible mean-lead path from a node/SKU to a
        retailer. An edge is cheap at phase -(its lead + destination distance),
        modulo the review period. This is a linear price, never an action gate.
        Different edge/SKU periods align phase origins, not every review date.
        """
        if self.config.review_alignment == "synchronous":
            return np.zeros(self.actions, dtype=np.int64)
        distance = np.full((self.graph.num_nodes, self.graph.num_skus), -np.inf)
        distance[self.retailers] = 0
        eligibility = self.graph.edge_sku_mask.cpu().numpy()
        for iteration in range(self.graph.num_nodes):
            updated = distance.copy()
            for edge, (source, destination) in enumerate(
                zip(self.src, self.dst, strict=True)
            ):
                updated[source] = np.maximum(
                    updated[source],
                    np.where(
                        eligibility[edge],
                        distance[destination] + lead_times[edge],
                        -np.inf,
                    ),
                )
            if np.array_equal(updated, distance):
                break
            if iteration == self.graph.num_nodes - 1:
                raise ValueError(
                    "Lead-aligned reviews require an acyclic retailer-reachable graph"
                )
            distance = updated
        remaining = distance[self.dst[self.edges], self.skus]
        remaining = np.where(np.isfinite(remaining), remaining, 0).astype(np.int64)
        if periods is None:
            periods = np.full(self.actions, self.config.review_period, dtype=np.int64)
        return -(lead_times[self.edges] + remaining) % periods

    def validate_state(self, state: SimState) -> None:
        if state.inventory.ndim != 3 or state.inventory.shape[1:] != (
            self.graph.num_nodes,
            self.graph.num_skus,
        ):
            raise ValueError("Malformed observable inventory")
        if state.policy_inputs is None:
            raise ValueError("Missing policy_inputs")
        validate_policy_inputs(state.policy_inputs, state, self.graph)
        expected = (state.inventory.shape[0], self.graph.num_edges, self.graph.num_skus)
        if (
            state.pipeline.ndim != 4
            or state.pipeline.shape[:3] != expected
            or state.pipeline.shape[-1] < 1
        ):
            raise ValueError("Malformed observable pipeline")
        if (
            state.time_step.shape != (expected[0],)
            or state.time_step.dtype != torch.int64
            or (state.time_step < 0).any()
        ):
            raise ValueError("Malformed observable time_step")
        for value in (state.inventory, state.pipeline):
            if value.dtype != torch.float32 or (
                not torch.isfinite(value).all()
                or (value < -self.config.negative_tolerance).any()
            ):
                raise ValueError("Invalid physical inventory or pipeline")
