# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Causal daily policy and portable known-distribution stochastic LP bundle."""

import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np
import torch
from config import StochasticConfig
from formulation import Formulation
from inventory_lab.config import ScenarioComponents, scenario_components_digest
from inventory_lab.sim.state import SimState
from planning import PlanningSampler
from solver import CuOptSolver


def _identity(components: ScenarioComponents) -> dict[str, object]:
    """Bind the native scenario, action ordering and public distribution laws."""
    return {
        "scenario_digest": scenario_components_digest(components),
        "action_edge": components.graph.action_edge.tolist(),
        "action_sku": components.graph.action_sku.tolist(),
        "distribution": PlanningSampler(components).distribution,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("inventory-lab", "torch", "numpy")
        },
    }


def export_bundle(
    path: Path, config: StochasticConfig, components: ScenarioComponents
) -> None:
    """Export only an explicitly chosen method; no unresolved default may deploy."""
    if config.method is None:
        raise ValueError("User-directed solver selection is unresolved")
    bundle = {
        "schema_version": 1,
        "family": "cuopt_stochastic_rolling_lp",
        "config": config.model_dump(),
        "identity": _identity(components),
        "solver_version": "26.10.0",
        "planning_key_contract": "stochastic-lp-v1:master:stable_episode_ordinal:day:scenario:stream; sha256 little-endian 63-bit",
        "information_structure": "shared future shipments"
        if config.structure == "O"
        else "optimistic full-path future recourse, shared current shipment",
        "training": None,
    }
    with path.open("x") as stream:
        json.dump(bundle, stream, indent=2, allow_nan=False)
        stream.write("\n")


class StochasticLPPolicy:
    """Execute only the common current action and replan from observed native state."""

    def __init__(
        self,
        components: ScenarioComponents,
        config: StochasticConfig,
        solver_python: str,
        episode_offset: int = 0,
    ) -> None:
        """Use caller-owned stable episode ordinals, never evaluation seed labels."""
        if config.method is None:
            raise ValueError(
                "Select and validate a cuOpt method before policy execution"
            )
        if not components.scenario.supplier.infinite_stock:
            raise ValueError(
                "Only the native infinite-stock supplier contract is supported"
            )
        if episode_offset < 0:
            raise ValueError("Stable episode offset must be nonnegative")
        self.config = config
        self.solver_python = solver_python
        self.sampler = PlanningSampler(components)
        self.formulation = Formulation(components.graph, config)
        self.solver = CuOptSolver(
            solver_python,
            tolerances=config.solver_tolerances,
            presolve=config.solver_presolve,
            crossover=config.solver_crossover,
        )
        self.episode_offset = episode_offset
        self.previous_day: int | None = None
        self.batch_size: int | None = None
        self.records: list[dict[str, object]] = []

    @classmethod
    def load(
        cls,
        path: Path,
        components: ScenarioComponents,
        solver_python: str,
        episode_offset: int = 0,
    ) -> "StochasticLPPolicy":
        """Reconstruct law and numerical choices in an independent process."""
        bundle = json.loads(path.read_text())
        if (
            bundle.get("schema_version") != 1
            or bundle.get("family") != "cuopt_stochastic_rolling_lp"
            or bundle.get("solver_version") != "26.10.0"
        ):
            raise ValueError("Unsupported bundle schema/family/solver")
        if bundle["identity"] != _identity(components):
            raise ValueError(
                "Bundle scenario/distribution/action/runtime identity differs"
            )
        return cls(
            components,
            StochasticConfig.model_validate(bundle["config"]),
            solver_python,
            episode_offset,
        )

    def __call__(self, state: SimState) -> torch.Tensor:
        """Return float32 [two ordered environments, native eligible actions]."""
        started = time.perf_counter()
        batch = len(state.inventory)
        day = int(state.time_step[0])
        if batch != 2 or not torch.all(state.time_step == day):
            raise ValueError(
                "Evaluation requires two ordered environments at the same day"
            )
        if self.batch_size is not None and self.batch_size != batch:
            raise ValueError("Native group size cannot change")
        if day == 0 and self.previous_day is not None and self.previous_day > 0:
            self.episode_offset += batch
        elif self.previous_day is not None and day not in (
            self.previous_day,
            self.previous_day + 1,
        ):
            raise ValueError("Unexpected decision-day discontinuity")
        self.batch_size = batch
        actions = []
        for environment in range(batch):
            self.sampler.validate_forecasts(state, environment)
            episode = self.episode_offset + environment
            built = time.perf_counter()
            bank = self.sampler.sample(
                self.config.planning_seed,
                episode,
                day,
                self.config.scenarios,
                self.config.economics.horizon,
            )
            lp = self.formulation.build(state, environment, bank)
            record = {
                "episode_ordinal": episode,
                "day": day,
                "bank_identity": bank.identity,
                "build_seconds": time.perf_counter() - built,
                "observation_roundoff": lp.observation_roundoff,
                "attempts": [],
            }
            self.records.append(record)
            methods = [self.config.method]
            if self.config.recovery_method is not None:
                methods.append(self.config.recovery_method)
            for attempt, method in enumerate(methods):
                try:
                    solution, diagnostic = self.solver.solve(lp, method)
                except (ValueError, RuntimeError, EOFError, OSError):
                    record["attempts"].append(dict(self.solver.last_attempt))
                    self.solver.close()
                    if attempt + 1 == len(methods):
                        raise
                    old_runtime = self.solver.runtime
                    self.solver = CuOptSolver(
                        self.solver_python,
                        tolerances=self.config.solver_tolerances,
                        presolve=self.config.solver_presolve,
                        crossover=self.config.solver_crossover,
                    )
                    if self.solver.runtime != old_runtime:
                        raise ValueError("Recovery worker identity changed")
                    continue
                record["attempts"].append(diagnostic)
                action = solution[: lp.num_actions].astype(np.float32)
                record["action_sha256"] = hashlib.sha256(action.tobytes()).hexdigest()
                actions.append(torch.from_numpy(action))
                break
        self.previous_day = day
        self.records[-1]["two_environment_call_seconds"] = time.perf_counter() - started
        return torch.stack(actions)

    def close(self) -> None:
        """Stop the policy-owned solver worker without altering other jobs."""
        self.solver.close()

    def save_diagnostics(self, path: Path) -> None:
        """Retain all attempts and bank/action identities, including failures."""
        path.write_text(
            json.dumps(
                {
                    "config": self.config.model_dump(),
                    "runtime": self.solver.runtime,
                    "records": self.records,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
