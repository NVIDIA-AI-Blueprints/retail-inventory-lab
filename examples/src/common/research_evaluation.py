# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small shared setup for the four retained historical research experiments."""

import argparse
import json
from pathlib import Path

from inventory_lab.config import load_scenario_components
from inventory_lab.config.scenario import scenario_components_digest

from common.evaluation import evaluate, read_protocol, write_json

SCENARIO = "constrained_economic_sku_classes"
SOURCE_DIGEST = "f8ff8bb80f8623c290edb328648b1b113cd476ecc978fe523e0f3d0f446ec940"


def load_components(device: str):
    """Require the unchanged historical scenario; record resolved identity per run."""
    components = load_scenario_components(SCENARIO, device=device)
    if components.scenario.digest != SOURCE_DIGEST:
        raise ValueError(
            "The retained experiments require their recorded scenario identity"
        )
    return components


def parser(description: str) -> argparse.ArgumentParser:
    """Use the existing evaluation protocol and explicit output/device inputs."""
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--evaluation", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--device", default="cpu")
    result.add_argument("--num-envs", type=int, default=2)
    return result


def read_policy(path: Path) -> dict:
    """Read selected settings or settings exported by a previous evaluation."""
    data = json.loads(path.read_text())
    if data.get("scenario_source_digest", SOURCE_DIGEST) != SOURCE_DIGEST:
        raise ValueError("Policy scenario identity mismatch")
    return data


def run(
    args, components, policy, *, slug: str, inputs: tuple[Path, ...], settings=None
):
    """Evaluate with native accounting; keep new evidence separate from historical KPIs."""
    identity = {
        "experiment": slug,
        "scenario_source_digest": SOURCE_DIGEST,
        "scenario_components_digest": scenario_components_digest(components),
        "evidence": "new execution; not the historical leaderboard measurement",
    }
    if settings is not None:
        identity["parameters"] = settings
    previous_state = None
    diagnostics = []
    group_index = -1

    def evaluation_policy(state):
        """Reset policy memory once per native rollout, never at metric reset."""
        nonlocal previous_state, group_index
        if state is not previous_state:
            if previous_state is not None:
                diagnostics.extend(
                    {"rollout_group": group_index, **row}
                    for row in getattr(policy, "records", [])
                )
            group_index += 1
            if hasattr(policy, "reset"):
                policy.reset()
            previous_state = state
        return policy(state)

    evaluate(
        components=components,
        policy=evaluation_policy,
        protocol=read_protocol(args.evaluation),
        output=args.output,
        identity=identity,
        device=args.device,
        num_envs=args.num_envs,
        input_paths=(*inputs, args.evaluation),
    )
    if settings is not None:
        write_json(
            args.output / "policy.json",
            {"scenario_source_digest": SOURCE_DIGEST, "parameters": settings},
        )
    if hasattr(policy, "records"):
        diagnostics.extend(
            {"rollout_group": group_index, **row} for row in policy.records
        )
        write_json(args.output / "policy-diagnostics.json", diagnostics)
