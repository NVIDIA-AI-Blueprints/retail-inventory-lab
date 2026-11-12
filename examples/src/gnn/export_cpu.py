# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export a separate CPU deployment bundle after an explicit device-identity audit.

Categorical lead-time forecast standard deviations can differ by one float32 ULP
between CPU and CUDA resolution. This command preserves the original training
bundle and every tensor. It binds a new artifact to the audited CPU execution
identity; ordinary bundle loaders retain exact scenario-digest checks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from inventory_lab.config import load_scenario_components, scenario_components_digest

from common.evaluation import sha256, write_json
from common.policy_bundle import validate_policy_bundle_for_scenario


def main() -> None:
    """Export unchanged weights only when an explicit CPU identity audit passes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="Optional custom catalog; defaults to packaged scenarios",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.output.exists():
        raise FileExistsError(args.output)
    components = load_scenario_components(
        args.scenario, catalog_root=args.catalog, device="cpu"
    )
    audit = json.loads(args.audit.read_text())
    bundle = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    allowed = {"lead_time.sigma_e", "lead_time.sigma_ek"}
    differences = audit["differences"]
    if (
        audit["scenario"] != args.scenario
        or not audit["source_identical"]
        or audit["source_scenario_digest"] != components.scenario.digest
        or audit["cpu_digest"] != scenario_components_digest(components)
        or audit["cuda_digest"] != bundle["metadata"]["scenario_digest"]
        or not differences
        or any(
            item["field"] not in allowed
            or item["kind"] != "tensor"
            or item["dtype"] != "torch.float32"
            or not item["close_1e6"]
            or not 0 <= item["max_abs"] <= 1e-6
            for item in differences
        )
    ):
        raise ValueError("The audit does not authorize this CPU deployment identity")
    provenance = {
        "original_training_bundle_sha256": sha256(args.checkpoint),
        "training_execution_digest": audit["cuda_digest"],
        "cpu_execution_digest": audit["cpu_digest"],
        "audit_sha256": sha256(args.audit),
        "audited_differences": differences,
        "weights_and_normalization": "unchanged",
        "meaning": "explicit CPU deployment context, not exact CPU/CUDA scenario identity",
    }
    bundle["metadata"]["scenario_digest"] = audit["cpu_digest"]
    bundle["metadata"]["cpu_deployment_export"] = provenance
    validate_policy_bundle_for_scenario(bundle, scenario_components=components)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, args.output)
    saved = torch.load(args.output, map_location="cpu", weights_only=True)
    original = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    for key, value in original["state_dict"].items():
        if not torch.equal(value, saved["state_dict"][key]):
            raise RuntimeError(f"CPU export changed a policy tensor: {key}")
    write_json(
        args.output.with_suffix(".json"),
        {**provenance, "export_sha256": sha256(args.output)},
    )


if __name__ == "__main__":
    main()
