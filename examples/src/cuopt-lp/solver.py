# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cuOpt's public sparse Python interface and strict solution acceptance."""

import contextlib
import pickle
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
from config import LPConfig
from formulation import LinearProgram


def accept_solution(
    lp: LinearProgram, values: np.ndarray, status: str, config: LPConfig
) -> tuple[np.ndarray, dict]:
    if status != "Optimal":
        raise RuntimeError(
            f"cuOpt LP status is {status}; no nonoptimal action is allowed"
        )
    cleanup = {}
    if config.numerical_zero_tolerance:
        # Native activation is discontinuous at exactly zero. Remove only
        # numerical bound noise, then validate the entire LP vector again.
        # No positive request above the declared micro-unit scale is rounded.
        mask = (
            (lp.lower == 0) & (values > 0) & (values <= config.numerical_zero_tolerance)
        )
        original_objective = float(lp.objective @ values)
        original_residuals = lp.residuals(values)
        cleaned = values.copy()
        cleaned[mask] = 0
        perturbation = float(lp.objective @ (cleaned - values))
        if abs(perturbation) > 1e-6 * max(1, abs(original_objective)):
            raise RuntimeError(
                "Numerical zero cleanup materially changed the LP objective"
            )
        cleanup = {
            "numerical_zero_tolerance": config.numerical_zero_tolerance,
            "cleaned_variables": int(mask.sum()),
            "cleaned_first_day_lines": int(mask[: lp.num_actions].sum()),
            "cleaned_first_day_units": float(
                values[: lp.num_actions][mask[: lp.num_actions]].sum()
            ),
            "first_day_indices": np.flatnonzero(mask[: lp.num_actions]).tolist(),
            "first_day_original_values": values[: lp.num_actions][
                mask[: lp.num_actions]
            ].tolist(),
            "objective_perturbation": perturbation,
            "original_primal_absolute": original_residuals[0],
            "original_primal_scaled": original_residuals[1],
        }
        values = cleaned
    absolute, scaled = lp.residuals(values)
    activity = lp.matrix @ values
    for bound, residual in (
        (lp.row_lower, lp.row_lower - activity),
        (lp.row_upper, activity - lp.row_upper),
        (lp.lower, lp.lower - values),
        (lp.upper, values - lp.upper),
    ):
        finite = np.isfinite(bound)
        if np.any(
            residual[finite]
            > config.residual_absolute
            + config.residual_relative * np.abs(bound[finite])
        ):
            raise RuntimeError(
                f"LP primal residual rejected: absolute={absolute}, scaled={scaled}"
            )
    action = values[: lp.num_actions].copy()
    if action.min(initial=0) < -config.negative_tolerance:
        raise RuntimeError("Materially negative first-day request")
    action[action < 0] = 0
    return action.astype(np.float32), {
        "primal_absolute": absolute,
        "primal_scaled": scaled,
        "numerical_cleanup": cleanup,
    }


class CuOptSolver:
    """One persistent GPU worker, independent of the simulator's Python stack."""

    def __init__(self, config: LPConfig, python: str):
        self.config = config
        self.python = python
        self.last_attempt: dict = {}
        self.initial_solutions: dict[
            tuple[int, int], tuple[int, np.ndarray, np.ndarray]
        ] = {}
        self.runtime = self._start_worker()
        parameters = {
            "method": 1 if config.method == "pdlp" else 3,
            "time_limit": config.time_limit,
            "presolve": 2 if config.presolve else 0,
            "crossover": config.crossover,
            "log_to_console": False,
            "num_cpu_threads": config.solver_threads,
            "cudss_deterministic": config.cudss_deterministic,
            "augmented": config.barrier_augmented,
            "iteration_limit": config.barrier_iteration_limit or 2_147_483_647,
        }
        for side in ("primal", "dual", "gap"):
            tolerance = {
                "primal": config.tolerance,
                "dual": config.dual_tolerance or config.tolerance,
                "gap": config.gap_tolerance or config.tolerance,
            }[side]
            for scale in ("absolute", "relative"):
                parameters[f"{scale}_{side}_tolerance"] = tolerance
        if config.pdlp_mode != "default":
            parameters["pdlp_solver_mode"] = self.runtime["pdlp_modes"][
                config.pdlp_mode
            ]
        self.parameters = parameters
        self.recovery_parameters = (
            {**parameters, "method": 1, "iteration_limit": 2_147_483_647}
            if config.recovery_method == "pdlp"
            else None
        )
        if config.pdlp_recovery_mode is not None:
            self.recovery_parameters = {
                **parameters,
                "pdlp_solver_mode": self.runtime["pdlp_modes"][
                    config.pdlp_recovery_mode
                ],
            }

    def _start_worker(self) -> dict:
        """Start an isolated solver; retain fatal interpreter traces in stderr."""
        parent, child = socket.socketpair()
        parent.settimeout(max(180, self.config.time_limit + 30))
        self.connection = parent
        self.process = subprocess.Popen(
            [
                self.python,
                "-X",
                "faulthandler",
                str(Path(__file__).with_name("solver_worker.py")),
                str(child.fileno()),
            ],
            pass_fds=(child.fileno(),),
        )
        child.close()
        self.reader = parent.makefile("rb")
        self.writer = parent.makefile("wb")
        try:
            runtime = pickle.load(self.reader)
            if runtime["version"] != "26.10.0":
                raise ValueError("Validated cuOpt 26.10.0 runtime required")
        except Exception:
            self.close()
            raise
        return runtime

    def _restart_worker(self) -> None:
        self.close()
        runtime = self._start_worker()
        if runtime != self.runtime:
            self.close()
            raise RuntimeError("Recovery worker runtime/device identity changed")

    def request(
        self,
        lp: LinearProgram,
        parameters: dict,
        initial_solution: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> dict:
        """Run one actual cuOpt attempt; never choose or alter its action."""
        start = time.perf_counter()
        pickle.dump(
            {
                "parameters": parameters,
                "matrix": (lp.matrix.data, lp.matrix.indices, lp.matrix.indptr),
                "objective": lp.objective,
                "lower": lp.lower,
                "upper": lp.upper,
                "row_lower": lp.row_lower,
                "row_upper": lp.row_upper,
                "initial_solution": initial_solution,
                "return_dual": self.config.primal_dual_initialization,
            },
            self.writer,
            protocol=5,
        )
        self.writer.flush()
        response = pickle.load(self.reader)
        elapsed = time.perf_counter() - start
        if "error" in response:
            self.last_attempt = response
            raise RuntimeError(response["error"])
        response["ipc_seconds"] = max(
            0,
            elapsed
            - sum(
                response[key]
                for key in (
                    "adapter_input_seconds",
                    "solve_seconds",
                    "adapter_output_seconds",
                )
            ),
        )
        return response

    def solve(
        self,
        lp: LinearProgram,
        *,
        state_key: tuple[int, int] | None = None,
        day: int | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Solve with optional initialization and one cold recovery attempt.

        Every rejected attempt is retained. Only a fresh optimal, residual-checked
        result can supply an action. Proven infeasibility/unboundedness and worker
        errors fail immediately. There is no heuristic action fallback.
        """
        attempts = []
        self.last_attempt = {"attempts": attempts}
        initial = None
        if self.config.primal_dual_initialization and state_key is not None:
            previous = self.initial_solutions.pop(state_key, None)
            if previous is not None:
                previous_day, primal, dual = previous
                if (
                    day == previous_day + 1
                    and primal.shape == lp.objective.shape
                    and dual.shape == lp.row_lower.shape
                ):
                    initial = (primal, dual)
        configurations = [self.parameters]
        if self.recovery_parameters is not None:
            configurations.append(self.recovery_parameters)
        for index, parameters in enumerate(configurations):
            # A rejected initialized attempt never seeds its own recovery.
            started = time.perf_counter()
            try:
                response = self.request(lp, parameters, initial if index == 0 else None)
            except (
                EOFError,
                BrokenPipeError,
                ConnectionResetError,
                TimeoutError,
            ) as exc:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self.process.wait(timeout=1)
                record = {
                    "method": parameters["method"],
                    "status": "WorkerTransportFailure",
                    "accepted": False,
                    "rejection": repr(exc),
                    "worker_exit_code": self.process.poll(),
                    "failed_request_wall_seconds": time.perf_counter() - started,
                    "initialization_used": initial is not None and index == 0,
                }
                attempts.append(record)
                if not self.config.restart_worker_on_failure or index + 1 == len(
                    configurations
                ):
                    raise
                self._restart_worker()
                record["worker_restarted"] = True
                continue
            values = response.pop("values")
            dual_values = response.pop("dual_values", None)
            record = {"method": parameters["method"], **response}
            attempts.append(record)
            try:
                action, residuals = accept_solution(
                    lp, values, response["status"], self.config
                )
            except (ValueError, RuntimeError) as exc:
                record.update(accepted=False, rejection=repr(exc))
                recoverable = response["status"] in {
                    "Optimal",
                    "NumericalError",
                    "IterationLimit",
                    "TimeLimit",
                }
                if index + 1 == len(configurations) or not recoverable:
                    raise
                continue
            record["accepted"] = True
            if (
                self.config.primal_dual_initialization
                and state_key is not None
                and day is not None
                and dual_values is not None
                and dual_values.shape == lp.row_lower.shape
                and np.isfinite(dual_values).all()
            ):
                self.initial_solutions[state_key] = (
                    day,
                    values.copy(),
                    dual_values.copy(),
                )
            timing = {
                key: sum(attempt.get(key, 0) for attempt in attempts)
                for key in (
                    "adapter_input_seconds",
                    "solve_seconds",
                    "adapter_output_seconds",
                    "ipc_seconds",
                )
            }
            return action, {
                "planning_objective": float(lp.objective @ values),
                **response,
                **timing,
                **residuals,
                "solver_attempts": attempts,
                "failed_request_wall_seconds": sum(
                    attempt.get("failed_request_wall_seconds", 0)
                    for attempt in attempts
                ),
            }
        raise AssertionError("Solver attempt loop returned no result")

    def close(self) -> None:
        if self.process.poll() is None:
            try:
                pickle.dump(None, self.writer)
                self.writer.flush()
            except (BrokenPipeError, OSError):
                pass
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        for stream in (self.writer, self.reader, self.connection):
            with contextlib.suppress(BrokenPipeError, OSError):
                stream.close()
