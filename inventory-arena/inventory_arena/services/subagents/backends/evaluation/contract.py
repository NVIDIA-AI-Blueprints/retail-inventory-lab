# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Define the project-independent contract for explicit evaluation runners."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Literal, cast

from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    ValidationInfo,
    field_validator,
    model_validator,
)

from .....helpers import resolve_project_path


def _json_number(value: object) -> float:
    """Reject coercible values and nonfinite numbers in reported metrics."""
    if type(value) not in (int, float):
        raise ValueError("Metric values must be finite JSON numbers")
    try:
        number = float(cast(int | float, value))
    except OverflowError:
        raise ValueError("Metric values must be finite JSON numbers") from None
    if not math.isfinite(number):
        raise ValueError("Metric values must be finite JSON numbers")
    return number


MetricValue = Annotated[float, BeforeValidator(_json_number)]

_CACHE_DIRECTORIES = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache"})
_CACHE_SUFFIXES = frozenset({".pyc", ".pyo"})


class _EvaluationContract(BaseModel):
    """Require an explicit supported integer version in serialized contracts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1

    @model_validator(mode="before")
    @classmethod
    def validate_schema_version(cls, value: object, info: ValidationInfo) -> object:
        """Allow Python defaults while rejecting unversioned or ambiguous JSON."""
        if isinstance(value, dict):
            version = value.get("schema_version", 1 if info.mode == "python" else None)
            if type(version) is not int or version != 1:
                raise ValueError("Evaluation contracts require integer schema_version 1.")
        return value


class EvaluationRequest(_EvaluationContract):
    """Describe one runner invocation without interpreting its evaluation program."""

    request_id: str = Field(min_length=1)
    evaluation_path: Path = Field(
        default=Path("evaluation"), validation_alias=AliasChoices("evaluation_path", "config_path")
    )
    run_dir_path: Path | None = None
    inputs: dict[str, Path] = Field(default_factory=dict)
    input_hashes: dict[str, str]
    runner: list[str] = Field(min_length=1)
    result_path: Path
    log_path: Path

    @field_validator("runner")
    @classmethod
    def validate_runner_arguments(cls, value: list[str]) -> list[str]:
        """Keep every runner argument literal, nonblank, and subprocess-compatible."""
        if any(not argument.strip() or "\x00" in argument for argument in value):
            raise ValueError("Evaluation runner arguments must be nonblank and contain no NUL bytes.")
        return value

    @model_validator(mode="after")
    def validate_fixed_policy_handoff(self) -> EvaluationRequest:
        """Bind new requests to the experiment's conventional policy bundle."""
        if self.run_dir_path is None:
            return self
        if self.run_dir_path.is_absolute() or ".." in self.run_dir_path.parts:
            raise ValueError("Evaluation run_dir_path must be relative to the project root.")
        if Path(self.request_id).name != self.request_id or self.request_id in {".", ".."}:
            raise ValueError("Evaluation request_id must be a single path component.")
        bundle = self.run_dir_path / "policy-bundle"
        if self.inputs != {"policy_bundle": bundle}:
            raise ValueError("Evaluation inputs must identify the run directory's policy-bundle.")
        # Keep persisted receipt locations loadable without checking today's
        # candidate files. Filesystem ownership is checked before execution.
        if (
            self.result_path.is_absolute()
            or ".." in self.result_path.parts
            or self.result_path.parts[-3:] != ("eval", self.request_id, "evaluation.json")
        ):
            raise ValueError(
                "Evaluation result_path must be project-relative and end with eval/request_id/evaluation.json."
            )
        return self

    @property
    def request_path(self) -> Path:
        """Keep the request beside the output directory without creating output."""
        return self.result_path.parent.with_suffix(".request.json")


class EvaluationResult(_EvaluationContract):
    """Carry completed metrics and provenance from any project runner."""

    status: Literal["complete"]
    request_id: str = Field(min_length=1)
    input_hashes: dict[str, str]
    metrics: dict[str, MetricValue]
    artifacts: dict[str, Path] = Field(default_factory=dict)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


def file_sha256(path: Path) -> str:
    """Hash a file without retaining large inputs in memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _resolve_input_path(root: Path, path: Path) -> Path:
    """Resolve contained input aliases and translate filesystem symlink loops."""
    try:
        return resolve_project_path(root, path)
    except RuntimeError as error:
        raise ValueError(f"Evaluation inputs contain a symlink cycle: {path}") from error


def validate_policy_bundle(root: Path, bundle_path: Path) -> Path:
    """Return a contained, portable bundle made of real directories and files.

    Reject links before resolving the candidate, including its ancestors within
    the project and links inside excluded caches or prior evaluation output.
    Git cannot preserve the files behind such links as part of the handoff.
    This check deliberately runs at dispatch and execution, not model loading,
    so historical records and owned process cleanup remain accessible.
    """
    root = root.expanduser().resolve()
    bundle = root / bundle_path
    if not bundle.is_relative_to(root) or ".." in bundle.relative_to(root).parts:
        raise ValueError(f"Evaluation policy bundle must remain inside the project: {bundle_path}")

    current = root
    for component in bundle.relative_to(root).parts:
        current = current / component
        if current.is_symlink():
            raise ValueError(f"Evaluation policy bundle must not contain symlinks: {current.relative_to(root)}")
    if not bundle.is_dir():
        raise ValueError(f"Evaluation policy bundle must be an existing directory: {bundle_path}")

    pending_directories = [bundle]
    while pending_directories:
        directory = pending_directories.pop()
        for child in directory.iterdir():
            if child.is_symlink():
                raise ValueError(f"Evaluation policy bundle must not contain symlinks: {child.relative_to(root)}")
            if child.is_dir():
                pending_directories.append(child)
            elif not child.is_file():
                raise ValueError(f"Evaluation policy bundle requires regular files: {child.relative_to(root)}")
    return bundle


def _policy_bundle_output(root: Path, inputs: dict[str, Path]) -> Path | None:
    """Identify the excluded output subtree without hiding genuine bundle data."""
    bundle_path = inputs.get("policy_bundle")
    if bundle_path is None:
        return None
    bundle = validate_policy_bundle(root, bundle_path)
    output = bundle / "eval"
    if _resolve_input_path(root, output) != output:
        raise ValueError("Evaluation policy-bundle/eval must not alias another directory.")
    return output


def validate_evaluation_paths(root: Path, request: EvaluationRequest) -> None:
    """Check project containment and the canonical output location before execution.

    Legacy requests retain their original layout. New requests require a real
    policy-bundle directory and regular files. Its eval directory and this
    attempt's output must stay at their canonical locations within that bundle.
    """
    root = root.expanduser().resolve()
    paths = (
        request.evaluation_path,
        *request.inputs.values(),
        request.result_path,
        request.log_path,
    )
    for path in paths:
        _resolve_input_path(root, path)
    if request.run_dir_path is None:
        _resolve_input_path(root, request.request_path)
        return
    run_directory = _resolve_input_path(root, request.run_dir_path)
    output = _policy_bundle_output(root, request.inputs)
    assert output is not None
    expected_result = output / request.request_id / "evaluation.json"
    if _resolve_input_path(root, request.result_path) != expected_result:
        raise ValueError("Evaluation result must remain at its canonical policy bundle output path.")
    expected_log = run_directory / f"evaluation-{request.request_id}.log"
    if _resolve_input_path(root, request.log_path) != expected_log:
        raise ValueError("Evaluation log must remain at its canonical run directory path.")


def _input_files(
    root: Path,
    path: Path,
    ancestors: frozenset[Path] = frozenset(),
    *,
    excluded_output: Path | None = None,
    output_path: Path | None = None,
    preserve_aliases: bool = False,
) -> Iterator[Path]:
    """Walk contained inputs, preserving logical aliases for fixed handoffs."""
    if output_path is not None and path == output_path:
        return
    resolved = _resolve_input_path(root, path)
    if excluded_output is not None and resolved.is_relative_to(excluded_output):
        raise ValueError("Evaluation input aliases must not reference evaluation output.")
    if resolved.is_file():
        if not preserve_aliases or path.suffix not in _CACHE_SUFFIXES:
            yield path if preserve_aliases else resolved
    elif resolved.is_dir():
        if resolved in ancestors:
            raise ValueError(f"Evaluation inputs contain a directory symlink cycle: {path}")
        directory = path if preserve_aliases else resolved
        cache_directories = _CACHE_DIRECTORIES if preserve_aliases else frozenset({"__pycache__"})
        for child in sorted(directory.iterdir()):
            # Resolve aliases before applying directory-name exclusions so a
            # cache-looking link cannot conceal an escape from the project.
            child_resolved = _resolve_input_path(root, child)
            if (
                excluded_output is not None
                and child != output_path
                and child_resolved.is_relative_to(excluded_output)
            ):
                raise ValueError("Evaluation input aliases must not reference evaluation output.")
            if child.name in cache_directories and child_resolved.is_dir():
                continue
            yield from _input_files(
                root,
                child,
                ancestors | {resolved},
                excluded_output=excluded_output,
                output_path=output_path,
                preserve_aliases=preserve_aliases,
            )
    else:
        raise ValueError(f"Evaluation input must be an existing file or directory: {path}")


def evaluation_input_hashes(
    root: Path,
    evaluation_path: Path,
    inputs: dict[str, Path],
    *,
    run_dir_path: Path | None = None,
) -> dict[str, str]:
    """Snapshot the evaluation program and policy bytes without generated output.

    Fixed handoffs require a real bundle with no symlinks. Program aliases
    retain their logical file paths, and the top-level bundle eval directory is
    omitted. Program aliases into output are rejected so evaluation cannot
    depend on unhashed results. Legacy requests retain their canonical keys,
    contained aliases, and cache handling for their original input layout.
    """
    root = root.expanduser().resolve()
    evaluation = _resolve_input_path(root, evaluation_path)
    if not evaluation.exists():
        raise ValueError(
            f"Evaluation path must be an existing directory or legacy configuration file: {evaluation_path}. "
            "Initialize or restore the project's evaluation folder before dispatching."
        )
    preserve_aliases = run_dir_path is not None
    excluded_output = None
    output_path = None
    if run_dir_path is not None:
        if inputs != {"policy_bundle": run_dir_path / "policy-bundle"}:
            raise ValueError("Evaluation inputs must identify the run directory's policy-bundle.")
        excluded_output = _policy_bundle_output(root, inputs)
        output_path = root / run_dir_path / "policy-bundle/eval"
        for path in (evaluation_path, *inputs.values()):
            source = _resolve_input_path(root, path)
            if excluded_output is not None and source.is_relative_to(excluded_output):
                raise ValueError("Evaluation outputs cannot be declared as evaluation inputs.")
    files: set[Path] = set()
    for path in (evaluation_path, *inputs.values()):
        files.update(
            _input_files(
                root,
                root / path,
                excluded_output=excluded_output,
                output_path=output_path,
                preserve_aliases=preserve_aliases,
            )
        )
    return {path.relative_to(root).as_posix(): file_sha256(path) for path in sorted(files)}


def validate_evaluation_result(root: Path, request: EvaluationRequest) -> EvaluationResult:
    """Verify completion, frozen inputs, metrics, and contained result artifacts."""
    validate_evaluation_paths(root, request)
    output_directory = resolve_project_path(root, request.result_path.parent)
    result_path = resolve_project_path(root, request.result_path)
    if not result_path.is_relative_to(output_directory):
        raise ValueError("Evaluation result must remain inside its output directory.")
    result = EvaluationResult.model_validate_json(result_path.read_text(encoding="utf-8"))
    if result.request_id != request.request_id:
        raise ValueError("Evaluation result belongs to another request.")
    if result.input_hashes != request.input_hashes:
        raise ValueError("Evaluation result input hashes do not match its request.")
    actual_hashes = evaluation_input_hashes(
        root,
        request.evaluation_path,
        request.inputs,
        run_dir_path=request.run_dir_path,
    )
    if actual_hashes != request.input_hashes:
        raise ValueError("Evaluation inputs changed after the request was created.")
    for path in result.artifacts.values():
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Evaluation artifact paths must be relative to the output directory.")
        artifact = (output_directory / path).resolve()
        if not artifact.is_relative_to(output_directory) or not artifact.exists():
            raise ValueError(f"Evaluation artifact must exist inside the output directory: {path}")
    return result
