# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate project-independent evaluator provenance and result boundaries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from inventory_arena.services.evaluation import (
    EvaluationRequest,
    EvaluationResult,
    evaluation_input_hashes,
    file_sha256,
    validate_evaluation_result,
)
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessRequest


def _request(root: Path) -> EvaluationRequest:
    """Freeze arbitrary project config and a small dataset for contract tests."""
    (root / "evaluation.toml").write_text("metric = 'accuracy'\n", encoding="utf-8")
    dataset = root / "dataset"
    dataset.mkdir()
    (dataset / "examples.json").write_text('[{"label": 1}]', encoding="utf-8")
    inputs = {"examples": Path("dataset")}
    return EvaluationRequest(
        request_id="evaluation-1",
        config_path=Path("evaluation.toml"),
        inputs=inputs,
        input_hashes=evaluation_input_hashes(root, Path("evaluation.toml"), inputs),
        runner=["bash", "scripts/custom-evaluator.sh"],
        result_path=Path("runs/evaluation-1/evaluation.json"),
        log_path=Path("runs/evaluation-1.log"),
    )


def _write_result(root: Path, request: EvaluationRequest, **changes: Any) -> dict[str, Any]:
    """Publish a generic result and one artifact without importing evaluator code."""
    output = root / request.result_path.parent
    output.mkdir(parents=True, exist_ok=True)
    (output / "details.txt").write_text("Evaluation details", encoding="utf-8")
    result: dict[str, Any] = {
        "schema_version": 1,
        "status": "complete",
        "request_id": request.request_id,
        "input_hashes": request.input_hashes,
        "metrics": {"accuracy": 0.8, "examples": 5},
        "artifacts": {"details": "details.txt"},
        "metadata": {"runner": "custom", "labels": [1, "positive", None]},
    }
    result.update(changes)
    (root / request.result_path).write_text(json.dumps(result), encoding="utf-8")
    return result


def test_evaluation_contract_is_generic_and_validates_complete_result(tmp_path: Path) -> None:
    """Opaque config, arbitrary named inputs, and custom metrics form a complete result."""
    request = _request(tmp_path)
    _write_result(tmp_path, request)

    result = validate_evaluation_result(tmp_path, request)

    assert EvaluationProcessRequest is EvaluationRequest
    assert request.schema_version == 1
    assert request.request_path == Path("runs/evaluation-1.request.json")
    assert result.metrics == {"accuracy": 0.8, "examples": 5.0}
    assert result.artifacts == {"details": Path("details.txt")}
    assert result.metadata["runner"] == "custom"
    with pytest.raises(ValueError):
        EvaluationRequest.model_validate({**request.model_dump(), "scenario": "inventory-specific"})


@pytest.mark.parametrize("version", [None, True, 1.0, "1", 2])
def test_evaluation_contract_requires_explicit_integer_version_in_json(tmp_path: Path, version: object) -> None:
    """Wire contracts must declare their exact version even when Python defaults apply."""
    request = _request(tmp_path).model_dump(mode="json")
    if version is None:
        request.pop("schema_version")
    else:
        request["schema_version"] = version

    with pytest.raises(ValueError, match="integer schema_version 1"):
        EvaluationRequest.model_validate_json(json.dumps(request))


def test_evaluation_hashes_include_config_and_recursive_inputs(tmp_path: Path) -> None:
    """Directory caches are ignored while explicitly declared files always contribute."""
    request = _request(tmp_path)
    cache = tmp_path / "dataset/__pycache__"
    cache.mkdir()
    cached_file = cache / "worker.pyc"
    cached_file.write_bytes(b"ignored cache")
    nested = tmp_path / "dataset/nested"
    nested.mkdir()
    (nested / "checkpoint.bin").write_bytes(b"checkpoint")
    inputs = {**request.inputs, "explicit_cache": cached_file.relative_to(tmp_path)}

    hashes = evaluation_input_hashes(tmp_path, request.config_path, inputs)

    assert hashes == {
        "dataset/__pycache__/worker.pyc": hashlib.sha256(b"ignored cache").hexdigest(),
        "dataset/examples.json": file_sha256(tmp_path / "dataset/examples.json"),
        "dataset/nested/checkpoint.bin": hashlib.sha256(b"checkpoint").hexdigest(),
        "evaluation.toml": file_sha256(tmp_path / "evaluation.toml"),
    }
    assert "dataset/__pycache__/worker.pyc" not in evaluation_input_hashes(
        tmp_path, request.config_path, request.inputs
    )


@pytest.mark.parametrize("kind", ["config", "input", "nested-symlink"])
def test_evaluation_hashes_reject_project_escapes(tmp_path: Path, kind: str) -> None:
    """Neither explicit inputs nor recursively encountered symlinks can leave the project."""
    request = _request(tmp_path)
    outside = tmp_path.parent / f"{tmp_path.name}-outside.bin"
    outside.write_bytes(b"outside")
    config = request.config_path
    inputs = request.inputs
    if kind == "config":
        config = outside
    elif kind == "input":
        inputs = {"outside": outside}
    else:
        (tmp_path / "dataset/escaped.bin").symlink_to(outside)

    with pytest.raises(ValueError, match="outside the project root"):
        evaluation_input_hashes(tmp_path, config, inputs)


def test_evaluation_hashes_follow_contained_directory_symlinks_and_reject_cycles(tmp_path: Path) -> None:
    """Contained aliases contribute their files without allowing recursive directory loops."""
    request = _request(tmp_path)
    actual = tmp_path / "actual"
    actual.mkdir()
    (actual / "weights.bin").write_bytes(b"weights")
    (tmp_path / "dataset/linked").symlink_to(actual, target_is_directory=True)

    assert "actual/weights.bin" in evaluation_input_hashes(tmp_path, request.config_path, request.inputs)

    (actual / "loop").symlink_to(tmp_path / "dataset", target_is_directory=True)
    with pytest.raises(ValueError, match="symlink cycle"):
        evaluation_input_hashes(tmp_path, request.config_path, request.inputs)


@pytest.mark.parametrize("missing", ["config", "input"])
def test_evaluation_hashes_require_existing_sources(tmp_path: Path, missing: str) -> None:
    """Missing config or declared input files cannot produce a frozen request."""
    request = _request(tmp_path)
    config = Path("missing.toml") if missing == "config" else request.config_path
    inputs = {"missing": Path("absent")} if missing == "input" else request.inputs

    with pytest.raises(ValueError, match="existing"):
        evaluation_input_hashes(tmp_path, config, inputs)


@pytest.mark.parametrize("metric", [True, False, "1.5", None, [], {}, float("nan"), float("inf"), 10**400])
def test_evaluation_metrics_require_finite_json_numbers(metric: object) -> None:
    """Metrics cannot silently coerce booleans, strings, containers, or unbounded numbers."""
    with pytest.raises(ValueError, match="finite JSON numbers"):
        EvaluationResult(
            status="complete", request_id="request", input_hashes={}, metrics={"accuracy": metric}
        )


@pytest.mark.parametrize("change", ["request-id", "hashes", "config", "input", "added-input"])
def test_evaluation_result_rejects_stale_or_changed_inputs(tmp_path: Path, change: str) -> None:
    """Results must match both their frozen request and the current declared files."""
    request = _request(tmp_path)
    changes: dict[str, Any] = {}
    if change == "request-id":
        changes["request_id"] = "other-request"
    elif change == "hashes":
        changes["input_hashes"] = {}
    elif change == "config":
        (tmp_path / request.config_path).write_text("changed config", encoding="utf-8")
    elif change == "input":
        (tmp_path / "dataset/examples.json").write_text("changed dataset", encoding="utf-8")
    else:
        (tmp_path / "dataset/new-examples.json").write_text("new dataset", encoding="utf-8")
    _write_result(tmp_path, request, **changes)

    with pytest.raises(ValueError):
        validate_evaluation_result(tmp_path, request)


@pytest.mark.parametrize("artifact", ["absolute", "escape", "missing", "symlink"])
def test_evaluation_result_rejects_invalid_artifact_references(tmp_path: Path, artifact: str) -> None:
    """Published artifact names cannot point outside output or to absent data."""
    request = _request(tmp_path)
    _write_result(tmp_path, request)
    output = tmp_path / request.result_path.parent
    if artifact == "absolute":
        path = str(output / "details.txt")
    elif artifact == "escape":
        path = "../../evaluation.toml"
    elif artifact == "symlink":
        (output / "escaped.txt").symlink_to(tmp_path / request.config_path)
        path = "escaped.txt"
    else:
        path = "absent.txt"
    _write_result(tmp_path, request, artifacts={"details": path})

    with pytest.raises(ValueError, match="artifact"):
        validate_evaluation_result(tmp_path, request)


@pytest.mark.parametrize(
    "change", [{"schema_version": 2}, {"schema_version": True}, {"status": "failed"}, {"unexpected": "field"}]
)
def test_evaluation_result_rejects_unsupported_shapes(tmp_path: Path, change: dict[str, Any]) -> None:
    """The complete result contract is versioned and rejects undeclared fields."""
    request = _request(tmp_path)
    _write_result(tmp_path, request, **change)

    with pytest.raises(ValueError):
        validate_evaluation_result(tmp_path, request)
