# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Describe the saved command and paths for an evaluation process invocation."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator


class EvaluationRequest(BaseModel):
    """Snapshot the command and experiment paths for one process invocation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(min_length=1)
    run_dir_path: Path
    src_dir_path: Path
    runner: list[str] = Field(min_length=1)
    log_path: Path

    @field_validator("runner")
    @classmethod
    def validate_runner_arguments(cls, value: list[str]) -> list[str]:
        """Keep command arguments literal, nonblank, and subprocess-compatible."""
        if any(not argument.strip() or "\x00" in argument for argument in value):
            raise ValueError("Evaluation runner arguments must be nonblank and contain no NUL bytes.")
        return value

    @property
    def response_path(self) -> Path:
        """Locate the captured stdout returned as the worker's final message."""
        return self.log_path.with_suffix(".response.txt")
