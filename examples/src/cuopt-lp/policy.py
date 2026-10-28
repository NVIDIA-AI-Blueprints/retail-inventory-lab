# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Daily replanning policy and a portable, weight-free JSON bundle."""

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from config import LPConfig
from decomposition import SKUBlocks
from formulation import Formulation
from inventory_lab.config import ScenarioComponents, scenario_components_digest
from inventory_lab.sim.state import SimState
from solver import CuOptSolver

from common.evaluation import write_json


def compatibility(components: ScenarioComponents) -> dict:
    graph = components.graph
    tensors = {
        name: getattr(graph, name)
        for name in (
            "edge_src",
            "edge_dst",
            "action_edge",
            "action_sku",
            "edge_sku_mask",
            "supplier_mask",
            "retailer_mask",
            "edge_ship_bounds",
            "supplier_out_cap",
        )
    }
    tensors.update(
        {
            f"capacity.{name}": getattr(graph.capacity_pools, name)
            for name in (
                "edge_pool_idx",
                "pool_daily_cap",
                "pool_bucket_daily_caps",
                "bucket_day_boundaries",
                "pool_edge_coeff",
            )
        }
    )
    return {
        "scenario_digest": scenario_components_digest(components),
        "dimensions": [
            graph.num_nodes,
            graph.num_edges,
            graph.num_skus,
            graph.num_actions,
        ],
        "action_edge": graph.action_edge.tolist(),
        "action_sku": graph.action_sku.tolist(),
        "tensor_sha256": {
            name: hashlib.sha256(value.cpu().numpy().tobytes()).hexdigest()
            for name, value in tensors.items()
        },
        "supplier": components.scenario.supplier.model_dump(mode="json"),
    }


def export_bundle(path: Path, config: LPConfig, components: ScenarioComponents) -> None:
    bundle = {
        "schema_version": 1,
        "family": "cuopt_rolling_horizon_lp",
        "config": config.model_dump(),
        "compatibility": compatibility(components),
        "cuopt_version": "26.10.0",
        "lead_time_rounding": "nearest integer, half ties upward, clipped to [1, L_max]",
    }
    with path.open("x") as stream:
        json.dump(bundle, stream, indent=2, allow_nan=False)
        stream.write("\n")


class RollingLPPolicy:
    def __init__(
        self,
        components: ScenarioComponents,
        config: LPConfig,
        solver_python: str = sys.executable,
    ):
        if not components.scenario.supplier.infinite_stock:
            raise ValueError(
                "This example requires the native infinite-stock supplier contract"
            )
        self.config = config
        self.formulation = Formulation(components.graph, config)
        self.partition = (
            SKUBlocks(self.formulation, config.sku_block_size)
            if config.sku_block_size
            else None
        )
        self.solver = CuOptSolver(config, solver_python)
        self.records: list[dict] = []
        self.calls: list[float] = []
        self.snapshots: dict[int, dict] = {}
        self.failures: list[dict] = []
        self.failed_problem = None

    @classmethod
    def load(
        cls,
        path: Path,
        components: ScenarioComponents,
        solver_python: str = sys.executable,
    ) -> "RollingLPPolicy":
        bundle = json.loads(path.read_text())
        if set(bundle) != {
            "schema_version",
            "family",
            "config",
            "compatibility",
            "cuopt_version",
            "lead_time_rounding",
        }:
            raise ValueError("Invalid LP bundle fields")
        if (
            bundle.get("schema_version") != 1
            or bundle.get("family") != "cuopt_rolling_horizon_lp"
        ):
            raise ValueError("Unsupported LP bundle schema/family")
        if bundle["compatibility"] != compatibility(components):
            raise ValueError(
                "Bundle scenario/topology/action/capacity contract mismatch"
            )
        if bundle["cuopt_version"] != "26.10.0":
            raise ValueError("Reload requires the recorded cuOpt version")
        if (
            bundle["lead_time_rounding"]
            != "nearest integer, half ties upward, clipped to [1, L_max]"
        ):
            raise ValueError("Bundle arrival-rounding contract mismatch")
        return cls(components, LPConfig.model_validate(bundle["config"]), solver_python)

    def __call__(self, state: SimState) -> torch.Tensor:
        start = time.perf_counter()
        self.formulation.validate_state(state)
        day = int(state.time_step[0])
        if (
            day in (0, 7, 60, 89, 90, 180, 300, 364, 365, 424)
            and day not in self.snapshots
        ):
            inputs = state.policy_inputs
            self.snapshots[day] = {
                "inventory": state.inventory.clone().cpu(),
                "pipeline": state.pipeline.clone().cpu(),
                "time_step": state.time_step.clone().cpu(),
                "demand_mu": inputs.demand_forecast.mu.clone().cpu(),
                "demand_sigma": inputs.demand_forecast.sigma.clone().cpu(),
                "lead_mu": inputs.lead_time_forecast.mu.clone().cpu(),
                "lead_sigma": inputs.lead_time_forecast.sigma.clone().cpu(),
                "costs": {
                    name: getattr(inputs.costs, name).clone().cpu()
                    for name in (
                        "holding",
                        "lost_sales_penalty",
                        "fixed_order",
                        "variable_order",
                        "shipping",
                    )
                },
            }
        requests = []
        for environment in range(len(state.inventory)):
            built = time.perf_counter()
            joint = self.formulation.build(state, environment)
            blocks = (
                self.partition.split(joint)
                if self.partition
                else [(np.arange(self.formulation.actions), joint)]
            )
            build_seconds = time.perf_counter() - built
            action = np.zeros(self.formulation.actions, dtype=np.float32)
            for block_index, (indices, lp) in enumerate(blocks):
                try:
                    requested, diagnostic = self.solver.solve(
                        lp, state_key=(environment, block_index), day=day
                    )
                except Exception as exc:
                    self.failed_problem = lp
                    self.failures.append(
                        {
                            "day": day,
                            "environment": environment,
                            "block_index": block_index,
                            "error": repr(exc),
                            "observation_roundoff": joint.observation_roundoff,
                            "solver_attempt": self.solver.last_attempt,
                        }
                    )
                    raise
                action[indices] = requested
                # Solver indices are local to a block; retain native action IDs
                # for every modified first-day request in portable diagnostics.
                cleanup = diagnostic["numerical_cleanup"]
                if cleanup:
                    cleanup["native_action_indices"] = indices[
                        cleanup["first_day_indices"]
                    ].tolist()
                self.records.append(
                    {
                        "day": day,
                        "environment": environment,
                        "block_index": block_index,
                        "block_count": len(blocks),
                        "policy_call_index": len(self.calls),
                        "build_seconds": build_seconds if block_index == 0 else 0,
                        "observation_roundoff": (
                            joint.observation_roundoff if block_index == 0 else {}
                        ),
                        "rows": lp.matrix.shape[0],
                        "columns": lp.matrix.shape[1],
                        "nonzeros": lp.matrix.nnz,
                        "joint_rows": joint.matrix.shape[0],
                        "joint_columns": joint.matrix.shape[1],
                        "sparse_host_bytes": lp.matrix.data.nbytes
                        + lp.matrix.indices.nbytes
                        + lp.matrix.indptr.nbytes,
                        **diagnostic,
                    }
                )
            requests.append(action)
        result = torch.from_numpy(np.stack(requests)).to(state.inventory.device)
        if not torch.isfinite(result).all() or (result < 0).any():
            raise RuntimeError("Invalid LP requests after float32 conversion")
        self.calls.append(time.perf_counter() - start)
        if len(self.calls) % 25 == 0:
            print(
                f"LP progress: {len(self.records)} optimal solves; last policy call {self.calls[-1]:.6f}s",
                flush=True,
            )
        return result

    def save_diagnostics(self, output: Path) -> None:
        def summary(values: list[float]) -> dict:
            if not values:
                return {}
            return {
                "median": float(np.median(values)),
                "p95": float(np.quantile(values, 0.95)),
                "max": float(np.max(values)),
                "total": float(np.sum(values)),
            }

        timing_fields = (
            "build_seconds",
            "adapter_input_seconds",
            "solve_seconds",
            "adapter_output_seconds",
            "ipc_seconds",
            "failed_request_wall_seconds",
        )
        write_json(
            output / "solver-diagnostics.json",
            {
                "solves": len(self.records),
                "failed_solves": len(self.failures),
                "failures": self.failures,
                "statuses": dict(Counter(record["status"] for record in self.records)),
                "parameters": self.solver.parameters,
                "recovery_parameters": self.solver.recovery_parameters,
                "recovered_solves": sum(
                    len(record["solver_attempts"]) > 1 for record in self.records
                ),
                "initialized_solves": sum(
                    record.get("initialization_used", False) for record in self.records
                ),
                "worker_restarts": sum(
                    attempt.get("worker_restarted", False)
                    for record in self.records
                    for attempt in record["solver_attempts"]
                ),
                "solver_attempt_statuses": dict(
                    Counter(
                        attempt["status"]
                        for record in self.records
                        for attempt in record["solver_attempts"]
                    )
                ),
                "accepted_solver_methods": dict(
                    Counter(record["solved_by"] for record in self.records)
                ),
                "recovery_events": [
                    {
                        key: record[key]
                        for key in (
                            "day",
                            "environment",
                            "block_index",
                            "policy_call_index",
                            "solver_attempts",
                        )
                    }
                    for record in self.records
                    if len(record["solver_attempts"]) > 1
                ],
                "worker_runtime": self.solver.runtime,
                "observation_roundoff_events": [
                    {
                        key: record[key]
                        for key in ("day", "environment", "observation_roundoff")
                    }
                    for record in self.records
                    if record["observation_roundoff"]
                ],
                "timing_seconds": {
                    **{
                        field: summary([record[field] for record in self.records])
                        for field in timing_fields
                    },
                    "policy_call_seconds": summary(self.calls),
                },
                "max_primal_absolute": max(
                    (r["primal_absolute"] for r in self.records), default=0
                ),
                "max_primal_scaled": max(
                    (r["primal_scaled"] for r in self.records), default=0
                ),
                "max_solver_dual_residual": max(
                    (
                        r["solver_lp_stats"].get("dual_residual", 0) or 0
                        for r in self.records
                    ),
                    default=0,
                ),
                "max_solver_relative_gap": max(
                    (
                        (r["solver_lp_stats"].get("gap", 0) or 0)
                        / max(1, abs(r["planning_objective"]))
                        for r in self.records
                    ),
                    default=0,
                ),
                "representative_model": self.records[0] if self.records else None,
                "numerical_cleanup": {
                    "tolerance": self.config.numerical_zero_tolerance,
                    "first_day_lines": sum(
                        r["numerical_cleanup"].get("cleaned_first_day_lines", 0)
                        for r in self.records
                    ),
                    "first_day_units": sum(
                        r["numerical_cleanup"].get("cleaned_first_day_units", 0)
                        for r in self.records
                    ),
                    "max_absolute_objective_perturbation": max(
                        (
                            abs(r["numerical_cleanup"].get("objective_perturbation", 0))
                            for r in self.records
                        ),
                        default=0,
                    ),
                    "original_changed_requests": "numerical-cleanup.npz",
                },
                "transfer_accounting": "Host setters and solution retrieval timed separately; internal GPU transfer is included in Solve wall time.",
            },
        )
        np.savez_compressed(
            output / "solve-timings.npz",
            **{
                key: np.array([r[key] for r in self.records])
                for key in (*timing_fields, "primal_absolute", "primal_scaled")
            },
            policy_call_seconds=np.array(self.calls),
            solver_primal_objective=np.array(
                [r["solver_primal_objective"] for r in self.records]
            ),
            solver_dual_objective=np.array(
                [r["solver_dual_objective"] for r in self.records]
            ),
            solver_dual_residual=np.array(
                [r["solver_lp_stats"].get("dual_residual") for r in self.records],
                dtype=np.float64,
            ),
            solver_gap=np.array(
                [r["solver_lp_stats"].get("gap") for r in self.records],
                dtype=np.float64,
            ),
        )
        torch.save(self.snapshots, output / "decision-states.pt")
        if self.config.numerical_zero_tolerance:
            np.savez_compressed(
                output / "numerical-cleanup.npz",
                solve_index=np.array(
                    [
                        i
                        for i, r in enumerate(self.records)
                        for _ in r["numerical_cleanup"]["first_day_indices"]
                    ],
                    dtype=np.int64,
                ),
                action_index=np.array(
                    [
                        index
                        for r in self.records
                        for index in r["numerical_cleanup"]["native_action_indices"]
                    ],
                    dtype=np.int64,
                ),
                original_value=np.array(
                    [
                        value
                        for r in self.records
                        for value in r["numerical_cleanup"]["first_day_original_values"]
                    ]
                ),
                day=np.array([r["day"] for r in self.records]),
                environment=np.array([r["environment"] for r in self.records]),
                block_index=np.array([r["block_index"] for r in self.records]),
                policy_call_index=np.array(
                    [r["policy_call_index"] for r in self.records]
                ),
            )
        if self.failed_problem is not None:
            lp = self.failed_problem
            np.savez_compressed(
                output / "failed-problem.npz",
                data=lp.matrix.data,
                indices=lp.matrix.indices,
                indptr=lp.matrix.indptr,
                shape=lp.matrix.shape,
                objective=lp.objective,
                row_lower=lp.row_lower,
                row_upper=lp.row_upper,
                lower=lp.lower,
                upper=lp.upper,
                num_actions=lp.num_actions,
            )
