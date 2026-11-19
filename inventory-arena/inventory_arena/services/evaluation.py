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

from ..helpers import resolve_project_path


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


def _input_files(root: Path, path: Path, ancestors: frozenset[Path] = frozenset()) -> Iterator[Path]:
    """Expand contained file inputs and directories while rejecting symlink cycles."""
    resolved = resolve_project_path(root, path)
    if resolved.is_file():
        yield resolved
    elif resolved.is_dir():
        if resolved in ancestors:
            raise ValueError(f"Evaluation inputs contain a directory symlink cycle: {path}")
        for child in sorted(resolved.iterdir()):
            if child.name != "__pycache__":
                yield from _input_files(root, child, ancestors | {resolved})
    else:
        raise ValueError(f"Evaluation input must be an existing file or directory: {path}")


def evaluation_input_hashes(root: Path, evaluation_path: Path, inputs: dict[str, Path]) -> dict[str, str]:
    """Snapshot the whole evaluation program and declared project-relative inputs.

    Older persisted requests may identify a single configuration file. New
    requests identify the evaluation directory so scripts, constants, and
    protocols are frozen together without prescribing their internal format.
    """
    root = root.expanduser().resolve()
    evaluation = resolve_project_path(root, evaluation_path)
    if not evaluation.exists():
        raise ValueError(
            f"Evaluation path must be an existing directory or legacy configuration file: {evaluation_path}. "
            "Initialize or restore the project's evaluation folder before dispatching."
        )
    files = set(_input_files(root, evaluation))
    for path in inputs.values():
        files.update(_input_files(root, path))
    return {path.relative_to(root).as_posix(): file_sha256(path) for path in sorted(files)}


def validate_evaluation_result(root: Path, request: EvaluationRequest) -> EvaluationResult:
    """Verify completion, frozen inputs, metrics, and contained result artifacts."""
    output_directory = resolve_project_path(root, request.result_path.parent)
    result_path = resolve_project_path(root, request.result_path)
    if not result_path.is_relative_to(output_directory):
        raise ValueError("Evaluation result must remain inside its output directory.")
    result = EvaluationResult.model_validate_json(result_path.read_text(encoding="utf-8"))
    if result.request_id != request.request_id:
        raise ValueError("Evaluation result belongs to another request.")
    if result.input_hashes != request.input_hashes:
        raise ValueError("Evaluation result input hashes do not match its request.")
    if evaluation_input_hashes(root, request.evaluation_path, request.inputs) != request.input_hashes:
        raise ValueError("Evaluation inputs changed after the request was created.")
    for path in result.artifacts.values():
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Evaluation artifact paths must be relative to the output directory.")
        artifact = (output_directory / path).resolve()
        if not artifact.is_relative_to(output_directory) or not artifact.exists():
            raise ValueError(f"Evaluation artifact must exist inside the output directory: {path}")
    return result
