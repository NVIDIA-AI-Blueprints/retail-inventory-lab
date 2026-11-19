# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Models for durable judge inbox state."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import ClassVar, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ...agent.codex_judge import CodexVerdict

JudgeBlockKind: TypeAlias = Literal[
    "judge_requested",
    "judge_error",
]


class JudgeBlock(BaseModel):
    """Describe why judge processing requires manual recovery."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    kind: JudgeBlockKind
    message: str = Field(min_length=1)
    action_index: int | None = Field(default=None, ge=0, exclude=True)
    action: dict[str, object] | None = Field(default=None, exclude=True)
    error_type: str | None = Field(default=None, min_length=1)
    blocked_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("kind", mode="before")
    @classmethod
    def _migrate_legacy_kind(cls, value: object) -> object:
        """Map obsolete structured-decision failures to a generic judge error."""
        return "judge_error" if value == "decision_rejected" or value == "apply_error" else value


class JudgeInboxItem(BaseModel):
    """Persist one subagent completion and its judge action progress."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    sequence: int = Field(ge=1)
    payload: dict[str, object]
    decision: dict[str, object] | None = Field(default=None, exclude=True)
    codex_verdict: CodexVerdict | None = Field(default=None, exclude_if=lambda value: value is None)
    decision_revision: int = Field(default=0, ge=0)
    applied_action_count: int = Field(default=0, ge=0, exclude=True)
    correction_attempts: int = Field(default=0, ge=0, exclude=True)
    correction: dict[str, object] | None = Field(default=None, exclude=True)
    output: str | None = None
    error: str | None = None
    block: JudgeBlock | None = None
    queued_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    consumed_at: datetime | None = None
