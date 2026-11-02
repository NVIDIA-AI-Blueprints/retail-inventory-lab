# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check portable scenario packaging and dependency rejection on a frozen pilot fixture."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from bundle import load
from confirm import _package_environment
from inventory_lab.config import load_scenario_components
from reference.artifacts import write_json
from reference.features import state_for


def main() -> None:
    """Require exact CPU actions after relocation and rejection of a changed lockfile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root="configs/scenarios", device="cpu"
    )
    original = load(args.source, components)
    destination = args.output / "relocated/bundle"
    shutil.copytree(args.source, destination)
    _package_environment(destination, components)
    embedded = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root=destination / "catalog", device="cpu"
    )
    relocated = load(destination, embedded)
    torch.testing.assert_close(
        original(state_for(components, 2)),
        relocated(state_for(embedded, 2)),
        rtol=0,
        atol=0,
    )
    lock = destination / "environment/uv.lock"
    content = lock.read_bytes()
    lock.write_bytes(content + b"\n")
    try:
        load(destination, embedded)
    except ValueError as error:
        rejection = str(error)
    else:
        raise AssertionError("Changed dependency specification was accepted")
    finally:
        lock.write_bytes(content)
    write_json(
        args.output / "checks.json",
        {
            "passed": True,
            "embedded_scenario_actions_bitwise_equal": True,
            "changed_dependency_specification_rejected": rejection,
            "fixture_only": True,
            "not_final_metrics": True,
        },
    )


if __name__ == "__main__":
    main()
