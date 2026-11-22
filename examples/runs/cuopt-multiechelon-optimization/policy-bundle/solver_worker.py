# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persistent cuOpt-only process; isolated dependencies, no simulator access.

Use the adjacent solver-runtime uv project. The private local socket receives
only sparse LP arrays and settings, and returns primal vectors and diagnostics.
"""

import importlib.metadata
import pickle
import socket
import sys
import time
import traceback

import cupy as cp
import numpy as np
from cuopt.linear_programming import data_model, solver, solver_settings


def _finite_scalar(value: float) -> float | None:
    """Keep diagnostic JSON valid even when a rejected solve reports infinity."""
    scalar = float(value)
    return scalar if np.isfinite(scalar) else None


def main() -> None:
    connection = socket.socket(fileno=int(sys.argv[1]))
    reader = connection.makefile("rb")
    writer = connection.makefile("wb")
    device = cp.cuda.runtime.getDeviceProperties(0)
    pickle.dump(
        {
            "version": importlib.metadata.version("cuopt-cu13"),
            "numpy": np.__version__,
            "gpu": device["name"].decode(),
            "gpu_pci_bus_id": str(cp.cuda.runtime.deviceGetPCIBusId(0)),
            "compute_capability": [device["major"], device["minor"]],
            "driver_version": cp.cuda.runtime.driverGetVersion(),
            "cuda_runtime_version": cp.cuda.runtime.runtimeGetVersion(),
            "pdlp_modes": {
                name: member.value
                for name, member in solver_settings.PDLPSolverMode.__members__.items()
            },
        },
        writer,
    )
    writer.flush()
    while True:
        try:
            request = pickle.load(reader)
        except EOFError:
            return
        if request is None:
            return
        try:
            started = time.perf_counter()
            # A recovery mode must not leak into the next primary solve, whose
            # settings may deliberately leave some parameters at their defaults.
            settings = solver_settings.SolverSettings()
            for name, value in request["parameters"].items():
                settings.set_parameter(name, value)
            model = data_model.DataModel()
            model.set_csr_constraint_matrix(*request["matrix"])
            model.set_objective_coefficients(request["objective"])
            model.set_variable_lower_bounds(request["lower"])
            model.set_variable_upper_bounds(request["upper"])
            model.set_constraint_lower_bounds(request["row_lower"])
            model.set_constraint_upper_bounds(request["row_upper"])
            if request.get("initial_solution") is not None:
                primal, dual = request["initial_solution"]
                # PSLP maps both vectors into the presolved problem. This uses
                # public solution initialization, not PDLP internal warm-start data.
                model.set_initial_primal_solution(primal)
                model.set_initial_dual_solution(dual)
            submitted = time.perf_counter()
            solution = solver.Solve(model, settings)
            solved = time.perf_counter()
            status_code = int(solution.get_termination_status())
            status = (
                "Optimal"
                if status_code == 1
                else str(solution.get_termination_reason())
            )
            values = np.asarray(solution.get_primal_solution(), dtype=np.float64)
            dual_values = (
                np.asarray(solution.get_dual_solution(), dtype=np.float64)
                if request.get("return_dual", False)
                else None
            )
            retrieved = time.perf_counter()
            response = {
                "values": values,
                "dual_values": dual_values,
                "initialization_used": request.get("initial_solution") is not None,
                "status": status,
                "status_code": status_code,
                "solved_by": str(solution.get_solved_by()),
                "adapter_input_seconds": submitted - started,
                "solve_seconds": solved - submitted,
                "adapter_output_seconds": retrieved - solved,
                "solver_primal_objective": _finite_scalar(
                    solution.get_primal_objective()
                ),
                "solver_dual_objective": _finite_scalar(solution.get_dual_objective()),
                "solver_lp_stats": {
                    name: _finite_scalar(value)
                    for name, value in solution.get_lp_stats().items()
                    if np.isscalar(value)
                },
            }
        except Exception:
            response = {"error": traceback.format_exc()}
        pickle.dump(response, writer, protocol=5)
        writer.flush()


if __name__ == "__main__":
    main()
