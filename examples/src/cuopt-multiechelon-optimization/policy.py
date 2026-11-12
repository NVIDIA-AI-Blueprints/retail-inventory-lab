# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Causal daily economic allocation LP; all routes and shared pools jointly coupled."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from inventory_lab.policies.baseline_ss import _compute_inventory_position
from scipy.sparse import block_diag, coo_matrix
from solver_client import SolverClient

from common.tuned_ss_policy import TunedSSPolicy


class CuOptPolicy:
    """Original a1-15 LP and projection, using an isolated cuOpt worker."""

    def __init__(self, graph, parameters, *, solver_python: str):
        """Initialize the selected policy tensors and static graph mappings."""
        self.graph = graph
        self.parameters = parameters
        self.root = Path(__file__).parent / "assets"
        self.parent = TunedSSPolicy(
            graph,
            json.loads((self.root / "parent-policy.json").read_text())["parameters"],
        )
        self.settings_dict = json.loads((self.root / "protocol.json").read_text())[
            "solver"
        ].copy()
        self.settings_dict.update(
            method=1,
            pdlp_solver_mode=0,
            pdlp_precision=0,
            presolve=0,
            iteration_limit=1000,
        )
        self.settings_dict.update(
            {
                f"{scale}_{side}_tolerance": 0.0001
                for scale in ["absolute", "relative"]
                for side in ["primal", "dual", "gap"]
            }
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
        self.rows = self.D * 2 + self.P
        self.cols = self.A + 2 * self.D
        a = np.arange(self.A)
        dest = self.dest.cpu().numpy()
        src = self.source.cpu().numpy()
        valid = src >= 0
        pool = self.pool.cpu().numpy()
        pm = pool >= 0
        r = np.concatenate(
            [
                dest,
                src[valid] + self.D,
                pool[pm] + 2 * self.D,
                np.arange(self.D),
                np.arange(self.D),
            ]
        )
        col = np.concatenate(
            [
                a,
                a[valid],
                a[pm],
                self.A + np.arange(self.D),
                self.A + self.D + np.arange(self.D),
            ]
        )
        val = np.concatenate(
            [
                np.ones(self.A + valid.sum()),
                self.poolcoeff.cpu().numpy()[pm],
                -np.ones(2 * self.D),
            ]
        )
        self.matrix = coo_matrix((val, (r, col)), shape=(self.rows, self.cols)).tocsr()
        self.cache = {}
        self.alt = g.edge_priority[self.e] > 1
        self.reset()
        self.solver = SolverClient(solver_python)

    def reset(self):
        """Clear policy memory at a new physical episode, not a metric-only reset."""
        self.day = 0
        self.records = []
        self.last_action = None

    def _matrix(self, b):
        """Cache the original block-diagonal LP sparsity for this environment batch."""
        if b not in self.cache:
            m = block_diag([self.matrix] * b, format="csr")
            self.cache[b] = m
        return self.cache[b]

    def __call__(self, st):
        """Map current native business inputs to requested shipment quantities."""
        if self.parameters["family"] == "parent":
            return self.parent(st)
        start = time.perf_counter()
        g = self.graph
        b = st.inventory.shape[0]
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
        lot = (q0 * self.parameters["lot"]).clamp_min(1.0)
        isstore = g.retailer_mask[self.nodes]
        weekend = (
            self.parameters["weekend"] * float(self.day % 7 in [3, 4]) * mu * isstore
        )
        target = S + self.parameters["buffer"] * mu * lead.sqrt() + weekend
        trigger = s + self.parameters["buffer"] * mu * lead.sqrt() + weekend
        need = torch.where(ip <= trigger, (target - ip).clamp_min(0), 0.0)
        widths = need * 0.5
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
            net_penalty[None, None, :] * survival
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
        obj = torch.cat([objx, -marginal[:, 0], -marginal[:, 1]], 1)
        upper = torch.cat(
            [g.edge_ship_bounds[self.e, 1].expand(b, -1), widths, widths], 1
        )
        lower = torch.zeros_like(upper)
        rhs = torch.zeros(b, self.rows, device=dev)
        rhs[:, self.D : 2 * self.D] = st.inventory[:, self.nodes, self.skus].clamp_min(
            0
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
        rhs[:, 2 * self.D :] = self.caps[:, bucket]
        rowlow = torch.full_like(rhs, -float("inf"))
        rowlow[:, : self.D] = 0
        if self.graph.device.type == "cuda":
            torch.cuda.synchronize(self.graph.device)
        built = time.perf_counter()
        arrays = [
            x.cpu().numpy().astype(np.float64, copy=False).ravel()
            for x in [obj, lower, upper, rowlow, rhs]
        ]
        transferred = time.perf_counter()
        m = self._matrix(b)
        submitted = time.perf_counter()
        response = self.solver.solve(m, arrays, self.settings_dict)
        solved = time.perf_counter()
        status = response["status_code"]
        x = response["values"]
        finite = x.shape == arrays[0].shape and np.isfinite(x).all()
        resid = float("inf")
        scaled = float("inf")
        if finite:
            act = m @ x
            v = np.maximum.reduce(
                [arrays[3] - act, act - arrays[4], np.zeros_like(act)]
            )
            bv = np.maximum.reduce([arrays[1] - x, x - arrays[2], np.zeros_like(x)])
            resid = max(v.max(initial=0), bv.max(initial=0))
            scaled = max(
                (v / (1 + np.abs(arrays[4]))).max(initial=0),
                (bv / (1 + np.where(np.isfinite(arrays[2]), np.abs(arrays[2]), 0))).max(
                    initial=0
                ),
            )
        usable = finite and status in [1, 4] and (scaled <= 10.0)
        if usable:
            q = torch.as_tensor(
                x.reshape(b, -1)[:, : self.A].copy(), device=dev, dtype=torch.float32
            ).clamp_min(0)
            destination_total = torch.zeros(b, self.D, device=dev)
            destination_total.scatter_add_(1, self.dest[None, :].expand(b, -1), q)
            destination_scale = (need / destination_total.clamp_min(1e-12)).clamp_max(
                1.0
            )
            q = q * destination_scale[:, self.dest]
            q = torch.floor(q + 0.001)
            minimum = (self.parameters["deadband"] * lot[:, self.dest]).clamp_min(1.0)
            q = torch.where(q >= minimum, q, 0.0)
            source_total = torch.zeros(b, self.D, device=dev)
            source_total.scatter_add_(
                1,
                self.source[self.source_mask][None, :].expand(b, -1),
                q[:, self.source_mask],
            )
            source_scale = (
                st.inventory[:, self.nodes, self.skus].clamp_min(0)
                / source_total.clamp_min(1e-12)
            ).clamp_max(1.0)
            q[:, self.source_mask] *= source_scale[:, self.source[self.source_mask]]
            pt = torch.zeros(b, self.P, device=dev)
            pt.scatter_add_(1, self.pool[None, :].expand(b, -1), q * self.poolcoeff)
            ps = (self.caps[:, bucket][None, :] / pt.clamp_min(1e-12)).clamp_max(1.0)
            q = torch.floor(q * ps[:, self.pool])
        else:
            q = self.parent(st)
        if self.graph.device.type == "cuda":
            torch.cuda.synchronize(self.graph.device)
        end = time.perf_counter()
        self.records.append(
            dict(
                day=self.day,
                status=status,
                usable=bool(usable),
                residual_abs=resid if np.isfinite(resid) else None,
                residual_scaled=scaled if np.isfinite(scaled) else None,
                build_seconds=built - start,
                host_transfer_seconds=transferred - built,
                adapter_seconds=submitted - transferred,
                solve_seconds=solved - submitted,
                output_projection_seconds=end - solved,
                total_seconds=end - start,
                transfer_bytes=sum((z.nbytes for z in arrays)) + x.nbytes,
                torch_state_to_host_bytes=sum(
                    (
                        z.numel() * z.element_size()
                        for z in [obj, lower, upper, rowlow, rhs]
                    )
                ),
                solver_input_array_bytes=sum((z.nbytes for z in arrays)),
                solver_static_csr_bytes=m.data.nbytes
                + m.indices.nbytes
                + m.indptr.nbytes,
                solver_primal_array_bytes=x.nbytes,
                action_host_array_bytes=b * self.A * 8 if usable else 0,
                solved_by=response["solved_by"],
                objective=response["solver_primal_objective"] if finite else None,
            )
        )
        if self.day % 50 == 0:
            print(
                json.dumps(
                    dict(
                        day=self.day,
                        batch=b,
                        solve_seconds=solved - submitted,
                        status=status,
                        usable=bool(usable),
                        residual_scaled=scaled,
                    )
                ),
                flush=True,
            )
        self.day += 1
        return q

    def close(self) -> None:
        """Release the isolated GPU solver."""
        self.solver.close()
