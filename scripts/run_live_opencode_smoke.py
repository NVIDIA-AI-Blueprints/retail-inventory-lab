#!/usr/bin/env python3
"""Run the Phase 5 live OpenCode candidate-generation smoke."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from inventory_lab.discovery.live_opencode_smoke import run_live_opencode_smoke


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Artifact directory for the live smoke run.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root used for source-tree side-effect checks.",
    )
    parser.add_argument(
        "--discovery-config",
        type=Path,
        default=Path("configs/discovery/baseline.yaml"),
        help="Discovery config used only to resolve hidden promotion seed IDs.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Local env file containing inf_key if it is not already exported.",
    )
    parser.add_argument(
        "--opencode-executable",
        default="opencode",
        help="OpenCode executable name or path.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=180,
        help="OpenCode subprocess timeout.",
    )
    args = parser.parse_args()

    run_dir = args.run_dir
    if run_dir is None:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run_dir = Path("artifacts") / "discovery" / f"live_opencode_smoke_{timestamp}"

    result = run_live_opencode_smoke(
        run_dir=run_dir,
        repo_root=args.repo_root,
        discovery_config_path=args.discovery_config,
        env_file=args.env_file,
        opencode_executable=args.opencode_executable,
        timeout_sec=args.timeout_sec,
    )
    payload = {
        "status": result.harness_result.run_record.status,
        "status_path": str(result.status_path),
        "candidate_path": str(result.candidate_path),
        "generated_code_hash": result.generated_code_hash,
        "nat_runtime_available": result.nat_runtime_available,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
