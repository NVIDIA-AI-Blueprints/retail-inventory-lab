# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare first-day requests across horizons on identical causal observations."""

import argparse
from pathlib import Path

import numpy as np
import torch
from benchmark import restore
from config import LPConfig
from formulation import Formulation
from inventory_lab.config import load_scenario_components
from solver import CuOptSolver

from common.evaluation import sha256, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--solver-python", required=True)
    parser.add_argument("--horizons", type=int, nargs="+", default=[7, 14, 28, 56])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    states = torch.load(args.states, weights_only=True)
    components = load_scenario_components(
        "baseline", catalog_root="configs/scenarios", device="cpu"
    )
    config = LPConfig.read(args.policy)
    solver = CuOptSolver(config, args.solver_python)
    records = []
    actions = {}
    for horizon in args.horizons:
        candidate = LPConfig.model_validate({**config.model_dump(), "horizon": horizon})
        formulation = Formulation(components.graph, candidate)
        requests = []
        for day, snapshot in states.items():
            state = restore(snapshot, components)
            for environment in range(len(state.inventory)):
                lp = formulation.build(state, environment)
                action, diagnostic = solver.solve(lp)
                requests.append(action)
                records.append(
                    {
                        "horizon": horizon,
                        "day": day,
                        "environment": environment,
                        "dimensions": list(lp.matrix.shape),
                        "nonzeros": lp.matrix.nnz,
                        "action": action.tolist(),
                        "solve_seconds": diagnostic["solve_seconds"],
                        "primal_absolute": diagnostic["primal_absolute"],
                    }
                )
        actions[horizon] = np.stack(requests)
    solver.close()
    reference = 28 if 28 in actions else args.horizons[0]
    write_json(
        args.output,
        {
            "decision_states_sha256": sha256(args.states),
            "config": config.model_dump(),
            "reference_horizon": reference,
            "sensitivity": {
                str(horizon): {
                    "max_absolute_action_difference": float(
                        np.abs(value - actions[reference]).max()
                    ),
                    "mean_l1_action_difference": float(
                        np.abs(value - actions[reference]).sum(-1).mean()
                    ),
                }
                for horizon, value in actions.items()
            },
            "records": records,
        },
    )


if __name__ == "__main__":
    main()
