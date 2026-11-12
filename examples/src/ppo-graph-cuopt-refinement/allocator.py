# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Selected cohort controls and fixed refill allocation over all routes and shared pools."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from information import business_view
from inventory_lab.policies.baseline_ss import _compute_inventory_position

from common.tuned_ss_policy import TunedSSPolicy


class Allocator:
    """Selected daily cohort/refill decoder with deterministic grouped reductions."""

    def __init__(self, graph, parameters):
        """Initialize the selected policy tensors and static graph mappings."""
        expected = {
            "architecture": "cohort",
            "allocation": "refill",
            "backend": "fast",
            "control_interval": 1,
            "route_controls": False,
            "arrival_budget": 0.0,
            "business_quantum": 0.0,
            "refill_weight_power": 0.0,
        }
        if any(
            (parameters.get(key, value) != value for key, value in expected.items())
        ):
            raise ValueError("Only the selected daily cohort/refill policy is retained")
        self.graph = graph
        self.parameters = parameters
        self.root = Path(__file__).parent / "assets"
        self.parent = TunedSSPolicy(
            graph,
            json.loads((self.root / "parent-policy.json").read_text())["parameters"],
        )
        g = graph
        self.e = g.action_edge
        self.k = g.action_sku
        self.src = g.edge_src[self.e]
        self.dst = g.edge_dst[self.e]
        self.A = g.num_actions
        self.nodes = self.parent.active_node_idx
        self.skus = self.parent.active_sku_idx
        self.D = len(self.nodes)
        lookup = torch.full(
            (g.num_nodes, g.num_skus), -1, device=g.device, dtype=torch.long
        )
        lookup[self.nodes, self.skus] = torch.arange(self.D, device=g.device)
        self.dest = lookup[self.dst, self.k]
        assert bool((self.dest >= 0).all())
        self.source = lookup[self.src, self.k]
        self.source_mask = self.source >= 0
        self.pool = g.capacity_pools.edge_pool_idx[self.e]
        self.P = len(g.capacity_pools.pool_daily_cap)
        self.poolcoeff = g.capacity_pools.pool_edge_coeff[self.e]
        dest = self.dest.cpu().numpy()
        src = self.source.cpu().numpy()
        pool = self.pool.cpu().numpy()
        self.source_groups = self.group_indices(src, self.D)
        self.destination_groups = self.group_indices(dest, self.D)
        self.pool_groups = self.group_indices(pool, self.P)
        self.alt = g.edge_priority[self.e] > 1
        self.control_group_index = self.parent.group_index
        self.action_dim = 18
        self.observation_dim = 31
        ids = torch.tensor(
            [sid for sid, _ in sorted(g.sku_id_to_idx.items(), key=lambda x: x[1])],
            device=g.device,
        )
        pos = (ids[self.skus] - 1) % 1000
        speed = torch.where(pos < 200, 0, torch.where(pos < 700, 1, 2))
        self.speed_group_index = self.parent.group_index * 3 + speed
        self.control_group_index = self.speed_group_index
        self.action_dim = 54
        self.observation_dim = 103
        if parameters.get("control_interval", 1) != 1:
            raise ValueError("Receipt history requires daily business decisions")
        self.observation_dim = 157
        self.speed_weights = torch.nn.functional.one_hot(
            self.speed_group_index, 18
        ).float()
        self.speed_weights /= self.speed_weights.sum(0, keepdim=True)
        from cohort import setup

        setup(self)
        self.control_width = 3
        self.reset()

    def group_indices(self, labels, count):
        """Build fixed padded action-index groups for deterministic reductions."""
        groups = [[] for _ in range(count)]
        for action, label in enumerate(labels.tolist()):
            if label >= 0:
                groups[label].append(action)
        width = max(map(len, groups))
        index = np.full((count, width), self.A, dtype=np.int64)
        for i, group in enumerate(groups):
            index[i, : len(group)] = group
        return torch.as_tensor(index, device=self.graph.device)

    def grouped_sum(self, values, index):
        """Sum action values in fixed index order without floating atomic accumulation."""
        padded = torch.cat(
            [
                values,
                torch.zeros(
                    values.shape[0], 1, device=values.device, dtype=values.dtype
                ),
            ],
            1,
        )
        return padded[:, index].sum(-1)

    def reset(self):
        """Clear policy memory at a new physical episode, not a metric-only reset."""
        self.day = 0
        self.records = []
        self.cohort_shipments = None
        self.cohort_known = None
        self.cohort_pipeline = None

    def __call__(self, st, control=None):
        """Map current native business inputs to requested shipment quantities."""
        st = business_view(st)
        if control is None:
            control = torch.zeros(
                st.inventory.shape[0], self.action_dim, device=self.graph.device
            )
        if control.shape != (st.inventory.shape[0], self.action_dim) or not bool(
            torch.isfinite(control).all() & (control.abs() <= 1).all()
        ):
            raise ValueError("Invalid latent control")
        from cohort import commit

        commit(self, st)
        z = control.reshape(
            -1, self.action_dim // self.control_width, self.control_width
        )[:, self.control_group_index, :]
        start = time.perf_counter()
        g = self.graph
        dev = g.device
        inputs = st.policy_inputs
        c = inputs.costs
        ip = _compute_inventory_position(st, g)[:, self.nodes, self.skus]
        inc = self.parent._active_retailer_mask.unsqueeze(0)
        mu = (inputs.demand_forecast.mu[:, :, self.skus].permute(0, 2, 1) * inc).sum(-1)
        var = (
            inputs.demand_forecast.sigma[:, :, self.skus].permute(0, 2, 1).square()
            * inc
        ).sum(-1)
        lead = inputs.lead_time_forecast.mu[:, self.parent.active_edge_idx]
        holding = c.holding[self.nodes, self.skus]
        penalty = (
            c.lost_sales_penalty[:, self.skus]
            .T.masked_fill(~self.parent._active_retailer_mask, 0)
            .amax(-1)
        )
        q0, alpha, Q, s, S = self.parent.compute_reorder_levels(st)
        lot = (q0 * torch.exp(z[:, :, 1])).clamp_min(1.0)
        isstore = g.retailer_mask[self.nodes]
        weekend = (
            self.parameters["weekend"] * float(self.day % 7 in [3, 4]) * mu * isstore
        )
        trigger = s + mu * lead.sqrt() + weekend + (-0.25 + 2 * z[:, :, 0]) * q0
        target = trigger + Q * torch.exp(z[:, :, 1])
        need = torch.where(ip <= trigger, (target - ip).clamp_min(0), 0.0)
        coverage = lead + lot / mu.clamp_min(0.01)
        coverage = (
            coverage
            + self.parameters["weekend"] * float(self.day % 7 in [3, 4]) * isstore
        )
        lead_variance = inputs.lead_time_forecast.sigma[
            :, self.parent.active_edge_idx
        ].square()
        sd = (var * coverage + mu.square() * lead_variance).sqrt().clamp_min(0.1)
        asset = torch.zeros_like(c.holding)
        pe = self.parent.active_edge_idx
        primary_unit = (c.shipping + c.variable_order)[pe, self.skus]
        for _ in range(g.num_nodes):
            asset[self.nodes, self.skus] = (
                primary_unit + asset[g.edge_src[pe], self.skus]
            )
        downstream_asset = (
            asset[g.retailer_indices][:, self.skus]
            .T.masked_fill(~self.parent._active_retailer_mask, 0)
            .amax(-1)
        )
        net_penalty = (penalty - downstream_asset).clamp_min(0.0)
        mid = torch.stack([ip + need * 0.25, ip + need * 0.75], 1)
        survival = 0.5 * torch.erfc(
            (mid - mu[:, None, :] * coverage[:, None, :]) / (sd[:, None, :] * 2**0.5)
        )
        marginal = (
            torch.exp(z[:, :, 2])[:, None, :] * net_penalty[None, None, :] * survival
            - holding[None, None, :] * coverage[:, None, :] * 0.5
        )
        unit = (c.shipping + c.variable_order)[self.e, self.k]
        fixed = c.fixed_order[self.e]
        setup = self.parameters["setup"] * fixed[None, :] / lot[:, self.dest]
        lexical = torch.arange(self.A, device=dev, dtype=torch.float32) * 1e-10
        objx = (
            unit[None, :]
            + asset[self.src, self.k]
            - asset[self.dst, self.k]
            + setup
            + lexical
        )
        pools = g.capacity_pools
        bucket = (
            int(
                np.searchsorted(
                    pools.bucket_day_boundaries.cpu().numpy(),
                    self.day % pools.cycle_length,
                    side="right",
                )
                - 1
            )
            if not hasattr(self, "calendar")
            else self.calendar[self.day % pools.cycle_length]
        )
        if not hasattr(self, "calendar"):
            bounds = pools.bucket_day_boundaries.cpu().numpy()
            self.calendar = (
                np.searchsorted(bounds, np.arange(pools.cycle_length), side="right") - 1
            )
            self.caps = pools.pool_bucket_daily_caps
        q = self.fast_allocate(st, need, lot, marginal, objx, bucket)
        self.day += 1
        self.records.append(
            dict(
                day=self.day - 1, usable=True, total_seconds=time.perf_counter() - start
            )
        )
        return q

    def features(self, st):
        """Build causal cohort observations from inventory and observed shipment history."""
        st = business_view(st)
        g = self.graph
        ip = _compute_inventory_position(st, g)[:, self.nodes, self.skus]
        q0, _, Q, s, S = self.parent.compute_reorder_levels(st)
        inv = st.inventory[:, self.nodes, self.skus]
        values = torch.stack(
            [
                (ip - S) / Q.clamp_min(1),
                inv / Q.clamp_min(1),
                (ip - inv) / Q.clamp_min(1),
                (inv <= 0).float(),
            ],
            -1,
        ).clamp(-10, 10)
        if not hasattr(self, "group_weights"):
            self.group_weights = torch.nn.functional.one_hot(
                self.parent.group_index, 6
            ).float()
            self.group_weights /= self.group_weights.sum(0, keepdim=True)
        pooled = torch.einsum("bdc,dg->bgc", values, self.group_weights).flatten(1)
        weekday = torch.nn.functional.one_hot(
            torch.full((ip.shape[0],), self.day % 7, device=g.device), 7
        ).float()
        global_features = torch.cat([pooled, weekday], 1)
        if not hasattr(self, "speed_weights"):
            self.speed_weights = torch.nn.functional.one_hot(
                self.speed_group_index, 18
            ).float()
            self.speed_weights /= self.speed_weights.sum(0, keepdim=True)
        local = torch.einsum("bdc,dg->bgc", values, self.speed_weights).flatten(1)
        speed_global = torch.cat([local, global_features], 1)
        from cohort import features

        return torch.cat([speed_global, features(self, st)], 1)

    def available_stock(self, st):
        """Return observed on-hand source stock; future arrivals are excluded."""
        st = business_view(st)
        stock = st.inventory[:, self.nodes, self.skus].clamp_min(0).clone()
        return stock

    def fast_allocate(self, st, need, lot, marginal, price, bucket):
        """Apply the fixed three-pass refill heuristic to current economic needs."""
        from refill import refill_allocate

        return refill_allocate(self, st, need, lot, marginal, price, bucket)
