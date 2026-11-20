# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate project-independent evaluator provenance and result boundaries."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from inventory_arena.services.evaluation import (
    EvaluationRequest,
    EvaluationResult,
    evaluation_input_hashes,
    file_sha256,
    validate_evaluation_paths,
    validate_evaluation_result,
)
from inventory_arena.services.subagents.backends.evaluation import EvaluationProcessRequest


def _request(root: Path) -> EvaluationRequest:
    """Freeze an arbitrary evaluation program and a small dataset."""
    evaluation = root / "evaluation"
    evaluation.mkdir()
    (evaluation / "settings.toml").write_text("metric = 'accuracy'\n", encoding="utf-8")
    (evaluation / "run.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (evaluation / "constants.py").write_text("THRESHOLD = 0.5\n", encoding="utf-8")
    (evaluation / "protocol.yaml").write_text("splits: [holdout]\n", encoding="utf-8")
    dataset = root / "dataset"
    dataset.mkdir()
    (dataset / "examples.json").write_text('[{"label": 1}]', encoding="utf-8")
    inputs = {"examples": Path("dataset")}
    return EvaluationRequest(
        request_id="evaluation-1",
        evaluation_path=Path("evaluation"),
        inputs=inputs,
        input_hashes=evaluation_input_hashes(root, Path("evaluation"), inputs),
        runner=["bash", "evaluation/run.sh"],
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
    """An opaque evaluation program, named inputs, and custom metrics form a complete result."""
    request = _request(tmp_path)
    _write_result(tmp_path, request)

    result = validate_evaluation_result(tmp_path, request)

    assert EvaluationProcessRequest is EvaluationRequest
    assert request.schema_version == 1
    assert request.evaluation_path == Path("evaluation")
    assert request.request_path == Path("runs/evaluation-1.request.json")
    assert result.metrics == {"accuracy": 0.8, "examples": 5.0}
    assert result.artifacts == {"details": Path("details.txt")}
    assert result.metadata["runner"] == "custom"
    with pytest.raises(ValueError):
        EvaluationRequest.model_validate({**request.model_dump(), "scenario": "inventory-specific"})


def test_evaluation_request_defaults_to_project_evaluation_directory(tmp_path: Path) -> None:
    """Callers may omit the conventional program directory from a new request."""
    payload = _request(tmp_path).model_dump(mode="json")
    payload.pop("evaluation_path")

    request = EvaluationRequest.model_validate_json(json.dumps(payload))

    assert request.evaluation_path == Path("evaluation")


def test_evaluation_request_loads_legacy_configuration_file(tmp_path: Path) -> None:
    """Existing persisted config_path requests retain their frozen file identity."""
    original = _request(tmp_path)
    legacy_path = Path("evaluation/settings.toml")
    payload = original.model_dump(mode="json")
    payload.pop("evaluation_path")
    payload["config_path"] = legacy_path.as_posix()
    payload["input_hashes"] = evaluation_input_hashes(tmp_path, legacy_path, original.inputs)

    request = EvaluationRequest.model_validate_json(json.dumps(payload))
    _write_result(tmp_path, request)

    assert request.evaluation_path == legacy_path
    assert "config_path" not in request.model_dump(mode="json")
    assert request.model_dump(mode="json")["evaluation_path"] == legacy_path.as_posix()
    assert validate_evaluation_result(tmp_path, request).request_id == original.request_id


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


def test_evaluation_hashes_include_program_and_recursive_inputs(tmp_path: Path) -> None:
    """Directory caches are ignored while explicitly declared files always contribute."""
    request = _request(tmp_path)
    program_cache = tmp_path / "evaluation/__pycache__"
    program_cache.mkdir()
    (program_cache / "constants.pyc").write_bytes(b"program cache")
    cache = tmp_path / "dataset/__pycache__"
    cache.mkdir()
    cached_file = cache / "worker.pyc"
    cached_file.write_bytes(b"ignored cache")
    nested = tmp_path / "dataset/nested"
    nested.mkdir()
    (nested / "checkpoint.bin").write_bytes(b"checkpoint")
    inputs = {**request.inputs, "explicit_cache": cached_file.relative_to(tmp_path)}

    hashes = evaluation_input_hashes(tmp_path, request.evaluation_path, inputs)

    assert hashes == {
        "dataset/__pycache__/worker.pyc": hashlib.sha256(b"ignored cache").hexdigest(),
        "dataset/examples.json": file_sha256(tmp_path / "dataset/examples.json"),
        "dataset/nested/checkpoint.bin": hashlib.sha256(b"checkpoint").hexdigest(),
        "evaluation/constants.py": file_sha256(tmp_path / "evaluation/constants.py"),
        "evaluation/protocol.yaml": file_sha256(tmp_path / "evaluation/protocol.yaml"),
        "evaluation/run.sh": file_sha256(tmp_path / "evaluation/run.sh"),
        "evaluation/settings.toml": file_sha256(tmp_path / "evaluation/settings.toml"),
    }
    assert "dataset/__pycache__/worker.pyc" not in evaluation_input_hashes(
        tmp_path, request.evaluation_path, request.inputs
    )
    assert "evaluation/__pycache__/constants.pyc" not in hashes


@pytest.mark.parametrize("kind", ["evaluation", "input", "nested-symlink"])
def test_evaluation_hashes_reject_project_escapes(tmp_path: Path, kind: str) -> None:
    """Neither explicit inputs nor recursively encountered symlinks can leave the project."""
    request = _request(tmp_path)
    outside = tmp_path.parent / f"{tmp_path.name}-outside.bin"
    outside.write_bytes(b"outside")
    evaluation_path = request.evaluation_path
    inputs = request.inputs
    if kind == "evaluation":
        evaluation_path = outside
    elif kind == "input":
        inputs = {"outside": outside}
    else:
        (tmp_path / "dataset/escaped.bin").symlink_to(outside)

    with pytest.raises(ValueError, match="outside the project root"):
        evaluation_input_hashes(tmp_path, evaluation_path, inputs)


def test_evaluation_hashes_follow_contained_directory_symlinks_and_reject_cycles(tmp_path: Path) -> None:
    """Contained aliases contribute their files without allowing recursive directory loops."""
    request = _request(tmp_path)
    actual = tmp_path / "actual"
    actual.mkdir()
    (actual / "weights.bin").write_bytes(b"weights")
    (tmp_path / "dataset/linked").symlink_to(actual, target_is_directory=True)

    assert "actual/weights.bin" in evaluation_input_hashes(tmp_path, request.evaluation_path, request.inputs)

    (actual / "loop").symlink_to(tmp_path / "dataset", target_is_directory=True)
    with pytest.raises(ValueError, match="symlink cycle"):
        evaluation_input_hashes(tmp_path, request.evaluation_path, request.inputs)


@pytest.mark.parametrize("missing", ["evaluation", "input"])
def test_evaluation_hashes_require_existing_sources(tmp_path: Path, missing: str) -> None:
    """Missing evaluation programs or inputs cannot produce a frozen request."""
    request = _request(tmp_path)
    evaluation_path = Path("missing-evaluation") if missing == "evaluation" else request.evaluation_path
    inputs = {"missing": Path("absent")} if missing == "input" else request.inputs

    with pytest.raises(ValueError, match="existing"):
        evaluation_input_hashes(tmp_path, evaluation_path, inputs)


def test_missing_evaluation_directory_explains_how_to_recover(tmp_path: Path) -> None:
    """A project without its program directory receives an actionable dispatch error."""
    with pytest.raises(ValueError, match="Initialize or restore the project's evaluation folder"):
        evaluation_input_hashes(tmp_path, Path("evaluation"), {})


@pytest.mark.parametrize("metric", [True, False, "1.5", None, [], {}, float("nan"), float("inf"), 10**400])
def test_evaluation_metrics_require_finite_json_numbers(metric: object) -> None:
    """Metrics cannot silently coerce booleans, strings, containers, or unbounded numbers."""
    with pytest.raises(ValueError, match="finite JSON numbers"):
        EvaluationResult(
            status="complete", request_id="request", input_hashes={}, metrics={"accuracy": metric}
        )


@pytest.mark.parametrize(
    "change", ["request-id", "hashes", "config", "script", "constant", "protocol", "added-program-file",
               "input", "added-input"]
)
def test_evaluation_result_rejects_stale_or_changed_inputs(tmp_path: Path, change: str) -> None:
    """Results must match both their frozen request and the current declared files."""
    request = _request(tmp_path)
    changes: dict[str, Any] = {}
    if change == "request-id":
        changes["request_id"] = "other-request"
    elif change == "hashes":
        changes["input_hashes"] = {}
    elif change == "config":
        (tmp_path / request.evaluation_path / "settings.toml").write_text("changed config", encoding="utf-8")
    elif change in {"script", "constant", "protocol", "added-program-file"}:
        filename = {
            "script": "run.sh", "constant": "constants.py", "protocol": "protocol.yaml",
            "added-program-file": "new-module.py",
        }[change]
        (tmp_path / request.evaluation_path / filename).write_text("changed evaluation program", encoding="utf-8")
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
        path = "../../evaluation/settings.toml"
    elif artifact == "symlink":
        (output / "escaped.txt").symlink_to(tmp_path / request.evaluation_path / "settings.toml")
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


def _fixed_request(root: Path) -> EvaluationRequest:
    """Create a conventional policy handoff with no generated output yet."""
    original = _request(root)
    run_dir = Path("runs/candidate")
    bundle = root / run_dir / "policy-bundle"
    bundle.mkdir(parents=True)
    (bundle / "manifest.json").write_text('{"policy": "test"}', encoding="utf-8")
    (bundle / "weights.bin").write_bytes(b"policy weights")
    inputs = {"policy_bundle": run_dir / "policy-bundle"}
    result_path = run_dir / "policy-bundle/eval" / original.request_id / "evaluation.json"
    return EvaluationRequest(
        request_id=original.request_id,
        run_dir_path=run_dir,
        inputs=inputs,
        input_hashes=evaluation_input_hashes(
            root, original.evaluation_path, inputs, run_dir_path=run_dir
        ),
        runner=original.runner,
        result_path=result_path,
        log_path=run_dir / f"evaluation-{original.request_id}.log",
    )


def test_legacy_evaluation_request_omits_fixed_handoff(tmp_path: Path) -> None:
    """Previously persisted requests continue using their original input layout."""
    payload = _request(tmp_path).model_dump(mode="json")
    payload.pop("run_dir_path")

    request = EvaluationRequest.model_validate_json(json.dumps(payload))
    _write_result(tmp_path, request)

    assert request.run_dir_path is None
    assert validate_evaluation_result(tmp_path, request).request_id == request.request_id


def test_fixed_policy_evaluation_result_ignores_current_and_previous_outputs(tmp_path: Path) -> None:
    """Completed receipts and logs never become inputs to later evaluations."""
    request = _fixed_request(tmp_path)
    bundle = tmp_path / request.inputs["policy_bundle"]
    previous = bundle / "eval/previous-request"
    previous.mkdir(parents=True)
    (previous / "evaluation.json").write_text("previous result", encoding="utf-8")
    (bundle / "eval/previous-request.log").write_text("previous log", encoding="utf-8")
    (bundle / "eval/previous-request.request.json").write_text("previous request", encoding="utf-8")
    _write_result(tmp_path, request)

    result = validate_evaluation_result(tmp_path, request)

    assert result.request_id == request.request_id
    assert request.request_path == Path("runs/candidate/policy-bundle/eval/evaluation-1.request.json")
    assert not any("/eval/" in path for path in request.input_hashes)


def test_fixed_policy_hashes_ignore_caches_but_include_regular_files_with_cache_names(tmp_path: Path) -> None:
    """Only cache directories and bytecode files are omitted from new handoffs."""
    request = _fixed_request(tmp_path)
    bundle = tmp_path / request.inputs["policy_bundle"]
    for name in ("__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache"):
        cache = bundle / name
        cache.mkdir()
        (cache / "temporary.json").write_text("ignored", encoding="utf-8")
        (tmp_path / "evaluation" / name).write_text("real program input", encoding="utf-8")
    (bundle / "worker.pyc").write_bytes(b"ignored bytecode")
    (bundle / "worker.pyo").write_bytes(b"ignored optimized bytecode")

    hashes = evaluation_input_hashes(
        tmp_path, request.evaluation_path, request.inputs, run_dir_path=request.run_dir_path
    )

    assert not any(path.endswith((".pyc", ".pyo", "/temporary.json")) for path in hashes)
    for name in ("__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache"):
        assert f"evaluation/{name}" in hashes


def test_fixed_policy_hashes_include_nested_eval_data(tmp_path: Path) -> None:
    """Output exclusion applies only to the policy bundle's top-level eval folder."""
    request = _fixed_request(tmp_path)
    bundle = tmp_path / request.inputs["policy_bundle"]
    output = bundle / "eval/old"
    output.mkdir(parents=True)
    (output / "evaluation.json").write_text("previous result", encoding="utf-8")
    nested = bundle / "nested/eval"
    nested.mkdir(parents=True)
    (nested / "dataset.json").write_text("genuine input", encoding="utf-8")

    hashes = evaluation_input_hashes(
        tmp_path, request.evaluation_path, request.inputs, run_dir_path=request.run_dir_path
    )

    assert "runs/candidate/policy-bundle/nested/eval/dataset.json" in hashes
    assert not any("output-alias" in path or "/eval/old/" in path for path in hashes)


def test_fixed_policy_hashes_include_regular_nested_files(tmp_path: Path) -> None:
    """A portable bundle binds each regular inference asset to its own bytes."""
    request = _fixed_request(tmp_path)
    bundle = tmp_path / request.inputs["policy_bundle"]
    assets = bundle / "assets"
    assets.mkdir()
    weights = assets / "weights.bin"
    weights.write_bytes(b"policy weights")
    first = evaluation_input_hashes(
        tmp_path, request.evaluation_path, request.inputs, run_dir_path=request.run_dir_path
    )
    weights.write_bytes(b"other policy weights")
    second = evaluation_input_hashes(
        tmp_path, request.evaluation_path, request.inputs, run_dir_path=request.run_dir_path
    )

    key = "runs/candidate/policy-bundle/assets/weights.bin"
    assert first.keys() == second.keys()
    assert first[key] == hashlib.sha256(b"policy weights").hexdigest()
    assert second[key] == hashlib.sha256(b"other policy weights").hexdigest()


@pytest.mark.parametrize(
    "kind",
    [
        "bundle", "ancestor", "file", "directory", "dangling", "directory-cycle",
        "file-cycle", "outside", "eval-alias", "cache", "previous-output",
    ],
)
def test_fixed_policy_hashes_reject_all_bundle_symlinks(tmp_path: Path, kind: str) -> None:
    """Every bundle path must be Git portable, including caches and prior output."""
    request = _fixed_request(tmp_path)
    bundle = tmp_path / request.inputs["policy_bundle"]
    if kind in {"bundle", "ancestor"}:
        linked_path = bundle if kind == "bundle" else bundle.parent
        actual = tmp_path / "actual"
        linked_path.rename(actual)
        linked_path.symlink_to(actual, target_is_directory=True)
    elif kind == "file":
        (bundle / "linked-weights.bin").symlink_to("weights.bin")
    elif kind == "directory":
        actual = bundle / "assets"
        actual.mkdir()
        (actual / "asset.json").write_text("{}", encoding="utf-8")
        (bundle / "linked-assets").symlink_to(actual, target_is_directory=True)
    elif kind == "dangling":
        (bundle / "missing.bin").symlink_to("does-not-exist.bin")
    elif kind == "directory-cycle":
        (bundle / "loop").symlink_to(bundle, target_is_directory=True)
    elif kind == "file-cycle":
        (bundle / "loop").symlink_to("loop")
    elif kind == "outside":
        outside = tmp_path.parent / f"{tmp_path.name}-outside.bin"
        outside.write_bytes(b"outside")
        (bundle / "escaped.bin").symlink_to(outside)
    elif kind == "eval-alias":
        (bundle / "eval").symlink_to(bundle, target_is_directory=True)
    else:
        directory = bundle / (".cache" if kind == "cache" else "eval/old")
        directory.mkdir(parents=True)
        (directory / "linked-weights.bin").symlink_to(bundle / "weights.bin")

    with pytest.raises(ValueError, match="must not contain symlinks"):
        evaluation_input_hashes(
            tmp_path, request.evaluation_path, request.inputs, run_dir_path=request.run_dir_path
        )


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="Named pipes require POSIX.")
def test_fixed_policy_hashes_reject_nonregular_files(tmp_path: Path) -> None:
    """Named pipes cannot be hashed or committed as reproducible policy assets."""
    request = _fixed_request(tmp_path)
    os.mkfifo(tmp_path / request.inputs["policy_bundle"] / "stream")

    with pytest.raises(ValueError, match="requires regular files"):
        evaluation_input_hashes(
            tmp_path, request.evaluation_path, request.inputs, run_dir_path=request.run_dir_path
        )


@pytest.mark.parametrize(
    "change",
    [
        {"run_dir_path": "/absolute/run"},
        {"run_dir_path": "runs/../elsewhere"},
        {"request_id": "../old-request"},
        {"inputs": {"policy_bundle": "runs/other/policy-bundle"}},
        {"inputs": {"dataset": "dataset"}},
        {"result_path": "runs/candidate/policy-bundle/eval/old-request/evaluation.json"},
        {"result_path": "/outside/eval/evaluation-1/evaluation.json"},
        {"result_path": "../outside/eval/evaluation-1/evaluation.json"},
    ],
)
def test_fixed_policy_request_rejects_mismatched_handoff_paths(tmp_path: Path, change: dict[str, Any]) -> None:
    """New requests cannot independently select their bundle or receipt identity."""
    payload = _fixed_request(tmp_path).model_dump(mode="json")
    payload.update(change)

    with pytest.raises(ValueError):
        EvaluationRequest.model_validate_json(json.dumps(payload))


@pytest.mark.parametrize("alias", ["eval", "attempt", "receipt", "log"])
def test_fixed_policy_paths_reject_output_aliases(tmp_path: Path, alias: str) -> None:
    """Log, output, and receipt stay at their canonical experiment locations."""
    request = _fixed_request(tmp_path)
    bundle = tmp_path / request.inputs["policy_bundle"]
    actual = tmp_path / "elsewhere"
    actual.mkdir()
    if alias == "eval":
        (bundle / "eval").symlink_to(actual, target_is_directory=True)
    else:
        (bundle / "eval").mkdir()
        if alias == "attempt":
            (tmp_path / request.result_path.parent).symlink_to(actual, target_is_directory=True)
        elif alias == "receipt":
            (tmp_path / request.result_path.parent).mkdir()
            (tmp_path / request.result_path).symlink_to(actual / "evaluation.json")
        else:
            (tmp_path / request.log_path).symlink_to(actual / "evaluation.log")

    with pytest.raises(ValueError, match=r"canonical|alias|symlinks"):
        validate_evaluation_paths(tmp_path, request)


def test_fixed_policy_result_rejects_bundle_symlink_added_after_dispatch(tmp_path: Path) -> None:
    """A receipt cannot validate a bundle that gained a link during execution."""
    request = _fixed_request(tmp_path)
    bundle = tmp_path / request.inputs["policy_bundle"]
    _write_result(tmp_path, request)
    (bundle / "current-weights.bin").symlink_to("weights.bin")

    with pytest.raises(ValueError, match="must not contain symlinks"):
        validate_evaluation_result(tmp_path, request)


@pytest.mark.parametrize("location", ["program", "bundle"])
def test_fixed_policy_hashes_reject_aliases_into_output(tmp_path: Path, location: str) -> None:
    """Programs and policies cannot read output through an unhashed alias."""
    request = _fixed_request(tmp_path)
    bundle = tmp_path / request.inputs["policy_bundle"]
    output = bundle / "eval/old"
    output.mkdir(parents=True)
    (output / "evaluation.json").write_text("previous result", encoding="utf-8")
    directory = tmp_path / "evaluation" if location == "program" else bundle
    (directory / "output-alias").symlink_to(output, target_is_directory=True)

    with pytest.raises(ValueError, match=r"aliases must not reference evaluation output|must not contain symlinks"):
        evaluation_input_hashes(
            tmp_path, request.evaluation_path, request.inputs, run_dir_path=request.run_dir_path
        )



def test_fixed_policy_paths_reject_unrelated_canonical_receipt(tmp_path: Path) -> None:
    """A syntactically valid receipt path must still belong to this policy bundle."""
    payload = _fixed_request(tmp_path).model_dump(mode="json")
    payload["result_path"] = "other-policy/eval/evaluation-1/evaluation.json"
    request = EvaluationRequest.model_validate_json(json.dumps(payload))

    with pytest.raises(ValueError, match="canonical policy bundle output path"):
        validate_evaluation_paths(tmp_path, request)
