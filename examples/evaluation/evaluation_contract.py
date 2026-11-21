# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare evaluation inputs and write a verified result receipt.

Evaluation scripts use these helpers to locate the final policy in
``<run_directory>/policy-bundle/``, calculate hashes identifying policy and
evaluation files, and check that those inputs remain unchanged.

Each attempt uses its own directory under ``policy-bundle/eval/<attempt-id>/``.
``load_run`` selects the paths; the evaluator creates the output directory,
runs its tool, and saves settings and detailed results. ``publish_result``
writes ``evaluation.json`` with metrics, input hashes, result paths, and
optional metadata.

File transfers and execution through SSH or Slurm belong in ``run.sh``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

_CACHE_DIRECTORIES = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".cache",
}


@dataclass(frozen=True)
class EvaluationRequest:
    """Paths, input hashes, and result location for one evaluation attempt."""

    project_root: Path
    request_id: str
    evaluation_path: Path
    run_directory: Path
    policy_bundle: Path
    input_hashes: dict[str, str]
    output_directory: Path


def _contained_path(root: Path, path: Path) -> Path:
    """Check symlink containment while preserving the logical input path."""
    absolute = Path(os.path.abspath(path))
    if not absolute.is_relative_to(root) or not absolute.resolve().is_relative_to(root):
        raise ValueError(f"Path escapes the project: {path}")
    return absolute


def _input_files(
    path: Path, root: Path, ancestors: frozenset[Path], output: Path
) -> set[Path]:
    """Collect logical file paths, rejecting escaping links and directory cycles."""
    logical = _contained_path(root, path)
    resolved = logical.resolve()
    if resolved.is_relative_to(output):
        raise ValueError("Evaluation inputs must not alias generated evaluation output")
    if resolved.is_file():
        return set() if logical.suffix in {".pyc", ".pyo"} else {logical}
    if not resolved.is_dir():
        raise ValueError(f"Input must be an existing regular file or directory: {path}")
    if resolved in ancestors:
        raise ValueError(f"Input directory contains a symlink cycle: {path}")
    files: set[Path] = set()
    for child in sorted(logical.iterdir()):
        resolved_child = _contained_path(root, child).resolve()
        if resolved_child.is_relative_to(output):
            raise ValueError(
                "Evaluation inputs must not alias generated evaluation output"
            )
        if child.name not in _CACHE_DIRECTORIES or not resolved_child.is_dir():
            files.update(_input_files(child, root, ancestors | {resolved}, output))
    return files


def _real_policy_bundle(root: Path, path: Path) -> Path:
    """Require a portable handoff that Git can store without following links."""
    bundle = Path(os.path.abspath(path))
    if not bundle.is_relative_to(root):
        raise ValueError(f"Path escapes the project: {path}")

    # Git cannot traverse a linked ancestor any more than a linked handoff.
    current = root
    for component in bundle.relative_to(root).parts:
        current /= component
        if current.is_symlink():
            raise ValueError(
                f"Policy bundle paths must not contain symlinks; copy the final files instead: {current}"
            )

    if not bundle.is_dir():
        raise ValueError(f"Publish the final policy folder before evaluation: {bundle}")

    # Check excluded output and cache paths too, so they cannot conceal links.
    for entry in bundle.rglob("*"):
        if entry.is_symlink():
            raise ValueError(
                f"Policy bundles must not contain symlinks; copy the final files instead: {entry}"
            )
        if not entry.is_file() and not entry.is_dir():
            raise ValueError(
                f"Policy bundles may contain only regular files and directories: {entry}"
            )
    return bundle


def input_hashes(
    root: Path, evaluation_path: Path, policy_bundle: Path
) -> dict[str, str]:
    """Return hashes identifying the policy and evaluation input files.

    Previous evaluation output, cache directories, and Python bytecode are
    excluded so generating results does not change the candidate's identity.
    """
    bundle = _real_policy_bundle(root, policy_bundle)
    canonical_output = bundle.resolve() / "eval"
    paths = _input_files(evaluation_path, root, frozenset(), canonical_output)
    for child in sorted(bundle.iterdir()):
        if child.name == "eval":
            continue
        resolved_child = _contained_path(root, child).resolve()
        if resolved_child.is_relative_to(canonical_output):
            raise ValueError(
                "Evaluation inputs must not alias generated evaluation output"
            )
        if child.name not in _CACHE_DIRECTORIES or not resolved_child.is_dir():
            paths.update(
                _input_files(
                    child, root, frozenset({bundle.resolve()}), canonical_output
                )
            )
    actual: dict[str, str] = {}
    for path in sorted(paths):
        with path.open("rb") as stream:
            actual[path.relative_to(root).as_posix()] = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()
    return actual


def _input_digest(hashes: dict[str, str]) -> str:
    """Represent arbitrarily large input inventories with a small environment value."""
    canonical = json.dumps(hashes, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_run(run_directory: Path) -> EvaluationRequest:
    """Locate the final policy and validate inputs for an evaluation attempt.

    Run from the project root and pass the experiment's run directory.
    The returned request identifies ``policy-bundle/`` and an unused output
    directory under ``policy-bundle/eval/``. The caller creates that directory
    when it is ready to write results.
    """
    root = Path.cwd().resolve()
    run = Path(os.path.abspath(run_directory))
    bundle = _real_policy_bundle(root, run / "policy-bundle")
    evaluation = root / "evaluation"
    if not run.is_dir() or not evaluation.is_dir():
        raise ValueError("Experiment run directory and project evaluation/ must exist")
    environment = [
        os.environ.get(name)
        for name in (
            "ARENA_EVALUATION_REQUEST_ID",
            "ARENA_EVALUATION_INPUT_DIGEST",
            "ARENA_EVALUATION_OUTPUT_DIR",
        )
    ]
    if any(value is not None for value in environment) and not all(environment):
        raise ValueError("Arena evaluation environment is incomplete")
    request_id = environment[0] or str(uuid.uuid4())
    if Path(request_id).name != request_id or request_id in {".", ".."}:
        raise ValueError("Evaluation request ID must be one path component")
    output = _contained_path(root, bundle / "eval" / request_id)
    if (
        environment[2] is not None
        and Path(environment[2]).resolve() != output.resolve()
    ):
        raise ValueError("Arena output must be policy-bundle/eval/<request_id>")
    if output.exists():
        raise FileExistsError(f"Evaluation output directory already exists: {output}")
    hashes = input_hashes(root, evaluation, bundle)
    if environment[1] is not None and _input_digest(hashes) != environment[1]:
        raise ValueError("Evaluation inputs differ from the dispatched input hashes")
    return EvaluationRequest(root, request_id, evaluation, run, bundle, hashes, output)


def verify_inputs(request: EvaluationRequest) -> dict[str, str]:
    """Check that policy and evaluation files still match this attempt.

    Return the current file hashes, or raise ``ValueError`` if inputs changed.
    """
    actual = input_hashes(
        request.project_root, request.evaluation_path, request.policy_bundle
    )
    if actual != request.input_hashes:
        raise ValueError("Evaluation inputs differ from the dispatched input hashes")
    return actual


def _string_mapping(value: object, field: str) -> dict[str, str]:
    """Narrow an artifact mapping to nonempty string keys and values."""
    if not isinstance(value, dict) or any(
        not isinstance(key, str) or not key or not isinstance(item, str) or not item
        for key, item in value.items()
    ):
        raise ValueError(f"{field} must map nonempty strings to nonempty strings")
    return {key: item for key, item in value.items()}


def _finite_number(value: object) -> bool:
    """Reject booleans, nonnumeric values, and numbers outside finite float range."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def publish_result(
    request: EvaluationRequest,
    *,
    metrics: dict[str, int | float],
    artifacts: dict[str, str],
    metadata: dict[str, object] | None = None,
) -> None:
    """Write ``evaluation.json`` for a completed evaluation.

    Check that inputs are unchanged, metrics are finite numbers, and referenced
    results exist inside the attempt's output directory. Save the metrics,
    input hashes, result paths, and optional metadata in the receipt.

    The caller must create the output directory and result files first.
    """
    hashes = verify_inputs(request)
    if any(
        not isinstance(key, str) or not key or not _finite_number(value)
        for key, value in metrics.items()
    ):
        raise ValueError("Metrics must map names to finite numeric values")
    output = request.output_directory
    for name, value in _string_mapping(artifacts, "artifacts").items():
        relative = Path(value)
        path = (output / relative).resolve()
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not path.is_relative_to(output.resolve())
            or not path.exists()
        ):
            raise ValueError(
                f"Artifact {name!r} must exist within the output directory"
            )
    receipt = {
        "schema_version": 1,
        "request_id": request.request_id,
        "status": "complete",
        "input_hashes": hashes,
        "metrics": metrics,
        "artifacts": artifacts,
        "metadata": metadata or {},
    }
    temporary = output / "evaluation.json.tmp"
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(
            json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    temporary.replace(output / "evaluation.json")
