# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify native late-window and standalone bundle semantics on CPU fixtures."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import torch
from bundle import GNNPolicy, export, load
from inventory_lab.config import load_scenario_components
from numerics import initialize
from reference.artifacts import write_json
from reference.evaluation import evaluate
from reference.features import state_for


def main() -> None:
    """Check 2+125 native days, bundle tamper rejection, and relocated fresh process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reload-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    c = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    if args.reload_only:
        policy = load(args.output / "relocated", c)
        result = policy(state_for(c, 2))
        torch.save(result, args.output / "fresh-actions.pt")
        return
    args.output.mkdir(parents=True, exist_ok=False)
    p, teacher, model = initialize(args.teacher, c, "dense")
    model.distribution.actor.quantities.weight.data.zero_()
    model.distribution.actor.quantities.bias.data.zero_()
    policy = GNNPolicy(p, model.distribution)
    export(args.output / "fixture-bundle", policy, c, {"fixture_only": True})
    loaded = load(args.output / "fixture-bundle", c)
    original = policy(state_for(c, 2))
    torch.testing.assert_close(original, loaded(state_for(c, 2)), rtol=0, atol=0)
    shutil.copytree(args.output / "fixture-bundle", args.output / "relocated")
    subprocess.run(
        [
            "uv",
            "run",
            "--frozen",
            "python",
            __file__,
            "--teacher",
            str(args.teacher),
            "--output",
            str(args.output),
            "--reload-only",
        ],
        check=True,
    )
    torch.testing.assert_close(
        original,
        torch.load(args.output / "fresh-actions.pt", weights_only=True),
        rtol=0,
        atol=0,
    )
    marker = args.output / "relocated" / "semantics.json"
    marker.write_text(marker.read_text() + " ")
    try:
        load(args.output / "relocated", c)
    except ValueError as error:
        rejection = str(error)
    else:
        raise RuntimeError("Changed dependency was not rejected")
    native_policy = GNNPolicy(p, teacher)
    evaluate(
        c,
        p,
        native_policy,
        [51_300_000, 51_300_001],
        args.output / "native-window-check",
        warmup=2,
        measurement=125,
    )
    data = torch.load(
        args.output / "native-window-check" / "details.pt", weights_only=True
    )
    for key, value in data["kpis"].items():
        torch.testing.assert_close(value, data["late_kpis"][key], rtol=0, atol=0)
    write_json(
        args.output / "checks.json",
        {
            "passed": True,
            "late_equals_full_for_125_measured_days": True,
            "bundle_reload_actions_exact": True,
            "fresh_process_actions_exact": True,
            "tamper_rejection": rejection,
            "not_selected_bundle": True,
            "relocated_source_execution": False,
        },
    )
    print(json.dumps({"passed": True, "fixture_only": True}), flush=True)


if __name__ == "__main__":
    main()
