# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Continuous shared-plan or optimistic two-stage stochastic inventory LP.

The frozen parent's mean-based economics are retained verbatim in its support
module. This module lifts its LP into joint sampled paths, sharing shipment
columns (all days for O, day zero for R), and adds pre-demand availability.
The native simulator alone owns realized transitions and greedy fulfillment.
"""

import numpy as np
from config import StochasticConfig
from inventory_lab.graph.types import CompiledGraph
from inventory_lab.sim.state import SimState
from parent_formulation import Formulation as ParentFormulation
from parent_formulation import LinearProgram
from planning import ScenarioBank
from scipy.sparse import coo_matrix


class Formulation:
    """Build a joint continuous LP without averaging independently solved actions."""

    def __init__(self, graph: CompiledGraph, config: StochasticConfig) -> None:
        """Keep native graph topology and exact frozen-parent surrogate settings."""
        self.graph = graph
        self.config = config
        self.parent = ParentFormulation(graph, config.economics)
        if (graph.edge_ship_bounds[:, 0] > 0).any():
            raise ValueError(
                "Positive lane minima require a disjunctive model outside this LP"
            )

    def build(
        self, state: SimState, environment: int, bank: ScenarioBank
    ) -> LinearProgram:
        """Lift observed state and immutable joint paths into an original-unit CSR LP."""
        base = self.parent
        base.validate_state(state)
        deterministic = base.build(state, environment)
        scenarios, horizon, retailers, skus = bank.demand.shape
        actions = base.actions
        if (horizon, retailers, skus) != (
            base.horizon,
            len(base.retailers),
            self.graph.num_skus,
        ):
            raise ValueError("Scenario bank shape does not match graph/horizon")
        if bank.delays.shape != (scenarios, horizon, self.graph.num_edges):
            raise ValueError("Malformed joint edge/day delays")
        if not np.isfinite(bank.demand).all() or (bank.demand < 0).any():
            raise ValueError("Invalid sampled demand")
        if (
            not np.issubdtype(bank.delays.dtype, np.integer)
            or (bank.delays < 1).any()
            or (bank.delays > state.pipeline.shape[-1]).any()
        ):
            raise ValueError("Invalid sampled delays")
        if (
            bank.probabilities.shape != (scenarios,)
            or (bank.probabilities <= 0).any()
            or not np.isclose(bank.probabilities.sum(), 1, rtol=0, atol=1e-12)
        ):
            raise ValueError("Scenario probabilities must be positive and normalized")
        q_count = (
            base.q_count
            if self.config.structure == "O"
            else actions + scenarios * (horizon - 1) * actions
        )
        tail_count = base.variables - base.q_count
        variables = q_count + scenarios * tail_count
        objective = np.zeros(variables)
        lower = np.zeros(variables)
        upper = np.full(variables, np.inf)
        rows, columns, values, row_lower, row_upper = [], [], [], [], []
        coo = deterministic.matrix.tocoo()
        # Negative shipment entries are precisely the parent's mean-delay arrivals.
        keep = ~((coo.col < base.q_count) & (coo.data < 0))
        fixed_rows, fixed_cols, fixed_values = (
            coo.row[keep],
            coo.col[keep],
            coo.data[keep],
        )
        outgoing_nodes = np.unique(base.src[base.edges])
        availability_nodes = [
            base.node_position[int(node)]
            for node in outgoing_nodes
            if int(node) in base.node_position
        ]
        availability_balance = np.array(
            [
                day * base.stock_count + position * skus + sku
                for day in range(horizon)
                for position in availability_nodes
                for sku in range(skus)
            ],
            dtype=np.int64,
        )
        availability_map = np.full(base.balance_rows, -1, dtype=np.int64)
        availability_map[availability_balance] = np.arange(len(availability_balance))
        rows_per_path = deterministic.matrix.shape[0] + len(availability_balance)
        mean_demand = np.zeros((horizon, len(base.nodes), skus))
        for retailer, node in enumerate(base.retailers):
            mean_demand[:, base.node_position[int(node)]] = (
                state.policy_inputs.demand_forecast.mu[environment, retailer]
                .cpu()
                .numpy()
            )
        initial_rhs = deterministic.row_lower[: base.balance_rows] + mean_demand.ravel()
        for scenario in range(scenarios):
            mapping = np.empty(base.variables, dtype=np.int64)
            if self.config.structure == "O":
                mapping[: base.q_count] = np.arange(base.q_count)
            else:
                mapping[:actions] = np.arange(actions)
                mapping[actions : base.q_count] = (
                    actions
                    + scenario * (horizon - 1) * actions
                    + np.arange((horizon - 1) * actions)
                )
            mapping[base.q_count :] = (
                q_count + scenario * tail_count + np.arange(tail_count)
            )
            objective[mapping] += bank.probabilities[scenario] * deterministic.objective
            lower[mapping] = deterministic.lower
            upper[mapping] = deterministic.upper
            upper[mapping[base.u_offset : base.v_offset]] = bank.demand[
                scenario
            ].ravel()
            arrival_rows, arrival_cols = [], []
            for day in range(horizon):
                arrival_day = day + bank.delays[scenario, day, base.edges]
                destination = np.array(
                    [
                        base.node_position.get(int(node), -1)
                        for node in base.dst[base.edges]
                    ]
                )
                inside = (arrival_day < horizon) & (destination >= 0)
                arrival_rows.append(
                    arrival_day[inside] * base.stock_count
                    + destination[inside] * skus
                    + base.skus[inside]
                )
                arrival_cols.append(day * actions + np.flatnonzero(inside))
            local_rows = np.concatenate([fixed_rows, *arrival_rows])
            local_cols = np.concatenate([fixed_cols, *arrival_cols])
            local_values = np.concatenate(
                [fixed_values, -np.ones(sum(len(x) for x in arrival_rows))]
            )
            offset = scenario * rows_per_path
            rows.append(offset + local_rows)
            columns.append(mapping[local_cols])
            values.append(local_values)
            # Availability removes closing inventory and lost-sales terms from
            # conservation: outbound <= observed/prior inventory + arrivals.
            balance = local_rows < base.balance_rows
            selected = np.zeros(len(local_rows), dtype=bool)
            selected[balance] = availability_map[local_rows[balance]] >= 0
            current_stock = local_cols == base.i_offset + local_rows
            lost_sales = (local_cols >= base.u_offset) & (local_cols < base.v_offset)
            selected &= ~current_stock & ~lost_sales
            rows.append(
                offset
                + deterministic.matrix.shape[0]
                + availability_map[local_rows[selected]]
            )
            columns.append(mapping[local_cols[selected]])
            values.append(local_values[selected])
            sampled_demand = np.zeros_like(mean_demand)
            for retailer, node in enumerate(base.retailers):
                sampled_demand[:, base.node_position[int(node)]] = bank.demand[
                    scenario, :, retailer
                ]
            rhs = initial_rhs - sampled_demand.ravel()
            lo, hi = deterministic.row_lower.copy(), deterministic.row_upper.copy()
            lo[: base.balance_rows] = rhs
            hi[: base.balance_rows] = rhs
            row_lower.extend([lo, np.full(len(availability_balance), -np.inf)])
            row_upper.extend([hi, initial_rhs[availability_balance]])
        matrix = coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
            shape=(scenarios * rows_per_path, variables),
        ).tocsr()
        return LinearProgram(
            matrix,
            objective,
            np.concatenate(row_lower),
            np.concatenate(row_upper),
            lower,
            upper,
            actions,
            deterministic.observation_roundoff,
        )
