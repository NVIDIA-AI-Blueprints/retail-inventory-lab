# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load Arena evaluation requests and publish results without importing Arena.

These helpers use only Python's standard library. An evaluator verifies the
declared input files before execution, then publish_result verifies them again
before writing a complete receipt. Remote evaluators must also verify staged
copies before using them; copying expected hashes into a receipt is insufficient.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvaluationRequest:
    """Resolved local inputs and output ownership for one evaluation attempt."""

    project_root: Path
    request_id: str
    evaluation_path: Path
    inputs: dict[str, Path]
    input_hashes: dict[str, str]
    output_directory: Path


def _project_path(root: Path, value: str) -> Path:
    """Resolve an existing or future path without allowing project escapes."""
    path = Path(value)
    if path.is_absolute():
        raise ValueError(f"Expected a project-relative path: {value}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path escapes the project: {value}")
    return resolved


def _string_mapping(value: object, field: str) -> dict[str, str]:
    """Narrow a JSON object to nonempty string keys and values."""
    if not isinstance(value, dict) or any(
        not isinstance(key, str) or not key or not isinstance(item, str) or not item
        for key, item in value.items()
    ):
        raise ValueError(f"{field} must map nonempty strings to nonempty strings")
    return {key: item for key, item in value.items()}


def load_request(request_path: Path, output_directory: Path) -> EvaluationRequest:
    """Load the versioned request, resolve paths, and require an unclaimed output."""
    root = Path.cwd().resolve()
    payload = json.loads(request_path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] != 1
    ):
        raise ValueError("Expected an Arena evaluation request with schema_version 1")
    request_id = payload.get("request_id")
    evaluation_path = payload.get("evaluation_path")
    result_path = payload.get("result_path")
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("Request must contain a nonempty request_id")
    if not isinstance(evaluation_path, str) or not isinstance(result_path, str):
        raise ValueError("Request must contain evaluation_path and result_path strings")
    output = output_directory.resolve()
    if (
        not output.is_relative_to(root)
        or _project_path(root, result_path) != output / "evaluation.json"
    ):
        raise ValueError(
            "Output directory does not match the request's project-owned result path"
        )
    if output.exists():
        raise FileExistsError(f"Evaluation output directory already exists: {output}")

    request = EvaluationRequest(
        project_root=root,
        request_id=request_id,
        evaluation_path=_project_path(root, evaluation_path),
        inputs={
            key: _project_path(root, value)
            for key, value in _string_mapping(payload.get("inputs"), "inputs").items()
        },
        input_hashes=_string_mapping(payload.get("input_hashes"), "input_hashes"),
        output_directory=output,
    )
    if not request.evaluation_path.is_dir():
        raise ValueError("Evaluator path must be an existing directory")
    sources = [request.evaluation_path, *request.inputs.values()]
    if any(output.is_relative_to(path) for path in sources):
        raise ValueError("Evaluation output must be outside declared inputs")
    verify_inputs(request)
    return request


def _input_files(path: Path, root: Path, ancestors: frozenset[Path]) -> set[Path]:
    """Collect canonical files, checking linked directories and recursion cycles."""
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Input path escapes the project: {path}")
    if resolved.is_file():
        return {resolved}
    if not resolved.is_dir():
        raise ValueError(f"Input must be an existing regular file or directory: {path}")
    if resolved in ancestors:
        raise ValueError(f"Input directory contains a symlink cycle: {path}")
    files: set[Path] = set()
    for child in sorted(resolved.iterdir()):
        if child.name != "__pycache__":
            files.update(_input_files(child, root, ancestors | {resolved}))
    return files


def verify_inputs(request: EvaluationRequest) -> dict[str, str]:
    """Hash the actual declared local files and reject changes or missing inputs."""
    paths: set[Path] = set()
    for path in (request.evaluation_path, *request.inputs.values()):
        paths.update(_input_files(path, request.project_root, frozenset()))
    actual: dict[str, str] = {}
    for path in sorted(paths):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        actual[path.relative_to(request.project_root).as_posix()] = digest
    if actual != request.input_hashes:
        raise ValueError("Evaluation inputs differ from the dispatched input hashes")
    return actual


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
    """Verify final inputs and artifacts, then atomically publish a complete receipt."""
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
            or not path.is_relative_to(output)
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
