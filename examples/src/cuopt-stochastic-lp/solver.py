# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isolated cuOpt execution with original-unit acceptance and no hidden time cap."""

import contextlib
import pickle
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
from config import SolverTolerances
from parent_formulation import LinearProgram

METHOD_NAMES = {
    "pdlp": "PDLP",
    "barrier": "Barrier",
    "concurrent": "Concurrent",
    "dual_simplex": "DualSimplex",
}


def audit_dual(
    lp: LinearProgram,
    values: np.ndarray,
    dual: np.ndarray,
    tolerances: SolverTolerances | None = None,
) -> dict[str, object]:
    """Independently audit row multipliers, reduced costs and original LP gap.

    cuOpt's returned objective pair can coincide even when the barrier console
    reports a material objective gap. Reconstruct the bound from original arrays
    instead of trusting that pair. Finite-bound signs follow minimization duality.
    """
    tolerances = tolerances or SolverTolerances()
    if dual.shape != lp.row_lower.shape or not np.isfinite(dual).all():
        raise ValueError("Invalid original-row dual vector")
    reduced = lp.objective - lp.matrix.T @ dual
    value = 0.0
    violation = 0.0
    squared_violation = 0.0
    for multiplier, lower, upper in (
        (dual, lp.row_lower, lp.row_upper),
        (reduced, lp.lower, lp.upper),
    ):
        selected = np.where(multiplier >= 0, lower, upper)
        finite = np.isfinite(selected)
        violation = max(violation, float(np.abs(multiplier[~finite]).max(initial=0)))
        squared_violation += float(multiplier[~finite] @ multiplier[~finite])
        value += float(multiplier[finite] @ selected[finite])
    primal = float(lp.objective @ values)
    gap = abs(primal - value)
    # Match the registered absolute-plus-relative solver tolerance definition.
    # Componentwise original-unit primal checks remain unchanged.
    allowance = (
        tolerances.absolute_gap_tolerance
        + tolerances.relative_gap_tolerance * (abs(primal) + abs(value))
    )
    dual_allowance = (
        tolerances.absolute_dual_tolerance
        + tolerances.relative_dual_tolerance * float(np.linalg.norm(lp.objective))
    )
    dual_violation = float(np.sqrt(squared_violation))
    return {
        "reconstructed_primal": primal,
        "reconstructed_dual": value,
        "absolute_objective_gap": gap,
        "relative_objective_gap": gap / max(1.0, abs(primal), abs(value)),
        "maximum_unbounded_dual_violation": violation,
        "l2_unbounded_dual_violation": dual_violation,
        "dual_allowance": dual_allowance,
        "gap_allowance": allowance,
        "passed": bool(gap <= allowance and dual_violation <= dual_allowance),
    }


def _check_residuals(lp: LinearProgram, values: np.ndarray) -> dict[str, float]:
    """Check every finite original-unit row and variable bound independently."""
    absolute, scaled = lp.residuals(values)
    activity = lp.matrix @ values
    worst_ratio = 0.0
    for bound, residual in (
        (lp.row_lower, lp.row_lower - activity),
        (lp.row_upper, activity - lp.row_upper),
        (lp.lower, lp.lower - values),
        (lp.upper, values - lp.upper),
    ):
        finite = np.isfinite(bound)
        ratios = np.maximum(residual[finite], 0) / (1e-4 + 1e-6 * np.abs(bound[finite]))
        worst_ratio = max(worst_ratio, float(ratios.max(initial=0)))
    if worst_ratio > 1:
        raise ValueError(
            f"Original-unit residual contract rejected: {worst_ratio=}, {absolute=}"
        )
    return {
        "primal_absolute": absolute,
        "primal_scaled": scaled,
        "maximum_acceptance_ratio": worst_ratio,
    }


def accept_solution(
    lp: LinearProgram, values: np.ndarray, status: str
) -> tuple[np.ndarray, dict[str, object]]:
    """Validate before and after bounded cleanup and native float32 root conversion."""
    if status != "Optimal":
        raise ValueError(f"Only finite Optimal solutions may supply actions: {status}")
    original = _check_residuals(lp, values)
    cleaned = values.copy()
    tiny = (lp.lower == 0) & (cleaned != 0) & (np.abs(cleaned) <= 1e-6)
    cleaned[tiny] = 0
    root = cleaned[: lp.num_actions].copy()
    if (root < -1e-4).any():
        raise ValueError("Material negative root request")
    root = np.maximum(root, 0).astype(np.float32)
    cleaned[: lp.num_actions] = root.astype(np.float64)
    perturbation = float(lp.objective @ (cleaned - values))
    objective = float(lp.objective @ values)
    if abs(perturbation) > 1e-6 * max(1, abs(objective)):
        raise ValueError("Cleanup/root conversion materially changes objective")
    final = _check_residuals(lp, cleaned)
    return cleaned, {
        "original_residuals": original,
        "post_cleanup_residuals": final,
        "planning_objective": float(lp.objective @ cleaned),
        "objective_perturbation": perturbation,
        "cleaned_variables": int(tiny.sum()),
        "cleaned_root_lines": int(tiny[: lp.num_actions].sum()),
        "positive_root_lines": int((root > 0).sum()),
        "positive_root_lines_below_milliunit": int(((root > 0) & (root < 0.001)).sum()),
        "positive_root_units_below_milliunit": float(
            root[(root > 0) & (root < 0.001)].sum()
        ),
    }


class CuOptSolver:
    """Cold LP solves in one isolated worker; no scenario warm starts or heuristics."""

    def __init__(
        self,
        python: str,
        *,
        crossover: bool = False,
        presolve: int = 2,
        tolerances: SolverTolerances | None = None,
    ) -> None:
        """Launch the pinned solver interpreter without native simulator access."""
        self.python = python
        self.crossover = crossover
        self.presolve = presolve
        self.tolerances = tolerances or SolverTolerances()
        self.last_attempt: dict[str, object] = {}
        parent, child = socket.socketpair()
        parent.settimeout(None)
        self.connection = parent
        self.process = subprocess.Popen(
            [
                python,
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
            self.runtime = pickle.load(self.reader)
            if self.runtime["version"] != "26.10.0":
                raise ValueError("Pinned cuOpt 26.10.0 required")
        except BaseException:
            self.close()
            raise

    def solve(
        self, lp: LinearProgram, method: str
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Perform one uncapped attempt; the campaign controller owns cancellation."""
        started = time.perf_counter()
        record: dict[str, object] = {"requested_method": method, "accepted": False}
        self.last_attempt = record
        try:
            enum_name = METHOD_NAMES[method]
            if enum_name not in self.runtime["methods"]:
                raise ValueError(
                    f"Unsupported method {enum_name}: {self.runtime['methods']}"
                )
            parameters = {
                "method": self.runtime["methods"][enum_name],
                "time_limit": float("inf"),
                "presolve": self.presolve,
                "crossover": self.crossover,
                "log_to_console": True,
                "num_cpu_threads": 4,
                "cudss_deterministic": True,
            }
            parameters.update(self.tolerances.model_dump())
            record["parameters"] = {**parameters, "time_limit": "infinity"}
            pickle.dump(
                {
                    "parameters": parameters,
                    "matrix": (lp.matrix.data, lp.matrix.indices, lp.matrix.indptr),
                    "objective": lp.objective,
                    "lower": lp.lower,
                    "upper": lp.upper,
                    "row_lower": lp.row_lower,
                    "row_upper": lp.row_upper,
                    "return_dual": True,
                },
                self.writer,
                protocol=5,
            )
            self.writer.flush()
            response = pickle.load(self.reader)
            values = response.pop("values", None)
            dual = response.pop("dual_values", None)
            record.update(response)
            if "error" in response:
                raise RuntimeError(response["error"])
            for name, expected in self.tolerances.model_dump().items():
                if response["effective_parameters"][name] != expected:
                    raise ValueError(f"Pinned public API did not retain {name}")
            if response["status"] == "Optimal":
                record["external_dual_audit"] = audit_dual(
                    lp, values, dual, self.tolerances
                )
            cleaned, diagnostics = accept_solution(lp, values, response["status"])
            record.update(diagnostics)
            record["post_cleanup_dual_audit"] = audit_dual(
                lp, cleaned, dual, self.tolerances
            )
            if not record["external_dual_audit"]["passed"]:
                raise ValueError("Original-unit dual/objective-gap audit rejected")
            if not record["post_cleanup_dual_audit"]["passed"]:
                raise ValueError("Post-cleanup dual/objective-gap audit rejected")
            record["accepted"] = True
            return cleaned, record
        except (ValueError, RuntimeError, EOFError, OSError) as exc:
            record["error"] = repr(exc)
            raise
        finally:
            record["end_to_end_seconds"] = time.perf_counter() - started

    def close(self) -> None:
        """Terminate owned workers promptly, including watchdog failures."""
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        for stream in (self.writer, self.reader, self.connection):
            with contextlib.suppress(OSError):
                stream.close()
