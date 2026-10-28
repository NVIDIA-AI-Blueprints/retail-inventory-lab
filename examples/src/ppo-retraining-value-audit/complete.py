# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify preserved artifacts, required replay counts, streams, and final evidence."""

from __future__ import annotations

import json
from pathlib import Path

from audit_io import sha256, write_json


def main() -> None:
    """Fail closed if the report's required evidence is incomplete or inputs changed."""
    root = Path("runs/ppo-retraining-value-audit")
    manifest = json.loads((root / "frozen/manifest.json").read_text())
    for item in manifest:
        for role in ("source", "copy"):
            if sha256(Path(item[role])) != item["sha256"]:
                raise ValueError(f"Changed frozen artifact: {item[role]}")
    scenario = json.loads((root / "scenario-manifest.json").read_text())
    for item in scenario["files"]:
        for role in ("source", "copy"):
            if sha256(Path(item[role])) != item["sha256"]:
                raise ValueError(f"Changed scenario input: {item[role]}")
    required = {"screen": 32, "confirm": 40, "value": 2}
    versions = json.loads((root / "source-versions.json").read_text())
    allowed_probe_hashes = {versions["v1_probe_sha256"], versions["v2_probe_sha256"]}
    if sha256(root / "source-v1/probe.py") != versions["v1_probe_sha256"]:
        raise ValueError("Retained first probe source changed")
    if (
        sha256(Path("src/ppo-retraining-value-audit/probe.py"))
        != versions["v2_probe_sha256"]
    ):
        raise ValueError("Current probe source differs from validated second version")
    counts = {}
    cpu_seconds = 0.0
    for partition, expected in required.items():
        execution = json.loads((root / f"{partition}-execution.json").read_text())
        expected_processes = expected + (2 if partition == "confirm" else 0)
        if len(execution) != expected_processes or any(
            row["returncode"] != 0 for row in execution
        ):
            raise ValueError(f"Incomplete or unsuccessful final matrix: {partition}")
        records = [
            json.loads(path.read_text()) for path in (root / partition).glob("*.json")
        ]
        if len(records) != expected:
            raise ValueError(
                f"Expected {expected} {partition} records, got {len(records)}"
            )
        for record in records:
            if len(record["episodes"]) != 32 or not record["reload"]["tensor_exact"]:
                raise ValueError("Incomplete episodes or failed reload")
            if record["registration_sha256"] != sha256(root / "registration.json"):
                raise ValueError("Registration changed during replay")
            probe_hash = record.get("probe_source_sha256_at_start")
            if probe_hash is None:
                commands = json.loads((root / f"{partition}-commands.json").read_text())
                probe_hash = commands["source_hashes"][
                    "src/ppo-retraining-value-audit/probe.py"
                ]
            if probe_hash not in allowed_probe_hashes:
                raise ValueError("Replay used an unverified probe implementation")
            cpu_seconds += record["cpu_seconds"]
        counts[partition] = len(records)
    summary = json.loads((root / "summary.json").read_text())
    if set(summary) != {"mlp/screen", "gnn/screen", "mlp/confirm", "gnn/confirm"}:
        raise ValueError("Missing subject/partition summary")
    for item in summary.values():
        if not item["streams_exact"]:
            raise ValueError("Stream mismatch")
    self_swap = json.loads((root / "self-swap-verification.json").read_text())
    if not all(self_swap[subject]["passed"] for subject in ("mlp", "gnn")):
        raise ValueError("Full-trajectory self-swap verification failed")
    report = Path("src/ppo-retraining-value-audit/README.md")
    if "Execution in progress" in report.read_text():
        raise ValueError("Report is not finalized")
    budget = json.loads((root / "resource-ledger.json").read_text())
    if budget["allocated_gpu_hours"] > 16 or budget["max_concurrent_gpus"] > 4:
        raise ValueError("GPU budget exceeded")
    if budget["accounted_cpu_core_hours_upper_bound"] > 56:
        raise ValueError("Final prospective CPU bound exceeded")
    evidence = {
        str(path): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.name not in ("artifact-hashes.json", "completion.json")
    }
    write_json(root / "artifact-hashes.json", evidence)
    write_json(
        root / "completion.json",
        {
            "frozen_sources_and_copies_verified": len(manifest),
            "scenario_sources_and_copies_verified": len(scenario["files"]),
            "records": counts,
            "full_self_swap_checks": 2,
            "all_paired_streams_exact": True,
            "measured_process_cpu_seconds_main_replays": cpu_seconds,
            "evidence_files_hashed": len(evidence),
            "report_sha256": sha256(report),
            "audit_source_sha256": {
                str(path): sha256(path)
                for path in sorted(Path("src/ppo-retraining-value-audit").glob("*.py"))
            },
            "arena_lifecycle_mutated": False,
            "policy_metrics_submitted": False,
            "resource_ledger": "resource-ledger.json",
        },
    )
    print(json.dumps({"complete": True, "records": counts, "hashes": len(evidence)}))


if __name__ == "__main__":
    main()
