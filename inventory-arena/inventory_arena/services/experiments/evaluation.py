# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persist evaluation requests and validate their frozen input files.

Arena owns dispatch and provenance checks. Inventory Lab owns the policy
interface, simulation, and metric computation invoked by the worker command.
"""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ...helpers import resolve_project_path


class EvaluationSpec(BaseModel):
    """Record one evaluation attempt independently of development jobs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(min_length=1)
    policy_bundle: Path
    scenario: str = Field(min_length=1)
    evaluation_protocol: Path
    horizon: int = Field(gt=0, strict=True)
    device: str = Field(default="cpu", min_length=1)
    num_envs: int = Field(default=1, gt=0, strict=True)
    policy_seed: int = Field(default=0, ge=0, le=2**63 - 1, strict=True)
    catalog: Path | None = None
    result_path: Path
    input_hashes: dict[str, str]
    runner: list[str] | None = None
    bundle_hash: str | None = None

    @property
    def log_path(self) -> Path:
        """Keep process logs beside the output directory so it stays unclaimed."""
        return self.result_path.parent.with_suffix(".log")

    def argv(self) -> list[str]:
        """Build explicit process arguments run from the Arena project root."""
        arguments = [
            "uv",
            "run",
            "python",
            "-m",
            "inventory_lab.evaluation",
            "--bundle",
            self.policy_bundle.as_posix(),
            "--scenario",
            self.scenario,
            "--protocol",
            self.evaluation_protocol.as_posix(),
            "--horizon",
            str(self.horizon),
            "--output",
            self.result_path.parent.as_posix(),
            "--device",
            self.device,
            "--num-envs",
            str(self.num_envs),
            "--policy-seed",
            str(self.policy_seed),
            "--request-id",
            self.request_id,
        ]
        if self.catalog is not None:
            arguments.extend(["--catalog", self.catalog.as_posix()])
        return arguments

    def command(self) -> str:
        """Format the argument list for display without executing a shell."""
        return shlex.join(self.argv())


def file_sha256(path: Path) -> str:
    """Hash a file without retaining the entire checkpoint in memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def policy_bundle_identity(manifest_path: Path) -> str:
    """Match the native receipt's canonical manifest hash without loading policy code.

    The staged-policy-v1 manifest includes the hash of each policy file. Its
    canonical JSON omits optional null fields, sorts keys, and has no whitespace.
    Inventory Lab validates the manifest and its files during evaluation.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Policy bundle manifest must be a JSON object.")
    canonical = json.dumps(
        {key: value for key, value in manifest.items() if value is not None},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def evaluation_input_hashes(
    root: Path,
    policy_bundle: Path,
    protocol: Path,
    catalog: Path | None,
) -> dict[str, str]:
    """Snapshot project-contained policy, protocol, and custom catalog files."""
    bundle_directory = resolve_project_path(root, policy_bundle)
    protocol_file = resolve_project_path(root, protocol)
    if not bundle_directory.is_dir() or not (bundle_directory / "bundle.json").is_file():
        raise ValueError("Policy bundle must be a directory containing bundle.json.")
    if not protocol_file.is_file():
        raise ValueError("Evaluation protocol must be an existing file.")
    directories = [bundle_directory]
    if catalog is not None:
        catalog_directory = resolve_project_path(root, catalog)
        if not catalog_directory.is_dir():
            raise ValueError("Scenario catalog must be an existing directory.")
        directories.append(catalog_directory)
    paths = [protocol_file]
    for directory in directories:
        paths.extend(path for path in directory.rglob("*") if path.is_file() and "__pycache__" not in path.parts)
    return {resolve_project_path(root, path).relative_to(root).as_posix(): file_sha256(path) for path in sorted(paths)}
