"""Immutable claim metadata for assistant-managed runs."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..utilities.time import utc_now


class RunClaim(BaseModel):
    """Persisted pointer to one exclusive canonical RunSpec snapshot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1)
    run_spec_path: Path
    run_spec_digest: str
    scenario_digest: str
    approved_plan_digest: str
    claimed_at: datetime = Field(default_factory=utc_now)

    @field_validator("run_spec_digest", "scenario_digest", "approved_plan_digest")
    @classmethod
    def digest_is_sha256(cls, value: str) -> str:
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("claim digests must be lowercase SHA-256 values")
        return value


__all__ = ["RunClaim"]
