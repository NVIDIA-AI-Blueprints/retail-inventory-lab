# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the actual bundled inference loaders from an independent directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from audit_io import _module, load_policy, modules, write_json
from inventory_lab.config import load_scenario_components


@torch.no_grad()
def main() -> None:
    """Check bundled-source reload against the audit adapter for every checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--subject", choices=("mlp", "gnn"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.root.resolve()
    registration = json.loads((root / "registration.json").read_text())
    components = load_scenario_components(
        "retail_10n_2000sku_v1", catalog_root=args.catalog, device="cpu"
    )
    results = {}
    for name in registration["checkpoints"][args.subject]:
        loaded = modules(args.subject, root / "frozen" / args.subject / "source")
        p, distribution, _ = load_policy(args.subject, root, name, components, loaded)
        state = loaded["features"].state_for(components, 2)
        features = p(state)
        expected = distribution.decode(features)
        expected_parameters = distribution.parameters_at(features)
        bundle = root / "frozen" / args.subject / name / "bundle"
        if args.subject == "mlp":
            for module in ("features", "model", "artifacts"):
                portable = _module(module, bundle / f"{module}.py")
            projection, reloaded, _ = portable.load_bundle(bundle, components)
        else:
            _module("reference", bundle / "reference/__init__.py")
            for module in ("features", "model", "artifacts"):
                _module(f"reference.{module}", bundle / f"reference/{module}.py")
            _module("graph", bundle / "graph.py")
            portable = _module("bundle", bundle / "bundle.py")
            policy = portable.load(bundle, components)
            projection, reloaded = policy.projection, policy.distribution
        for key, value in distribution.state_dict().items():
            torch.testing.assert_close(
                reloaded.state_dict()[key], value, rtol=0, atol=0
            )
        torch.testing.assert_close(
            reloaded.decode(projection(state)), expected, rtol=0, atol=0
        )
        for left, right in zip(
            reloaded.parameters_at(projection(state)), expected_parameters
        ):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        results[name] = {
            "loader": str(Path(portable.__file__).resolve()),
            "bundle_tensors_exact": True,
            "parameters_exact": True,
            "decoded_actions_exact": True,
        }
    write_json(
        root / f"portable-{args.subject}.json",
        {
            "working_directory": str(Path.cwd()),
            "checkpoints": results,
            "limit": "Two native initial states; full native replay is separately checked by the trajectory and self-swap records.",
        },
    )
    print(
        json.dumps(
            {"subject": args.subject, "portable_checks": len(results), "passed": True}
        )
    )


if __name__ == "__main__":
    main()
