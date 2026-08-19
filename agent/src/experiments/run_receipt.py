"""Minimal immutable receipts for assistant-managed runs."""

from __future__ import annotations

import json
import re
from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ProducedArtifact(BaseModel):
    """One digest-bound file produced by a managed run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    digest: str

    @field_validator("path")
    @classmethod
    def path_is_safe(cls, value: str) -> str:
        path = PurePosixPath(value)
        if (
            not value
            or "\\" in value
            or path.is_absolute()
            or path == PurePosixPath(".")
            or ".." in path.parts
            or path.as_posix() != value
        ):
            raise ValueError("artifact path must be a safe POSIX-relative path")
        return value

    @field_validator("digest")
    @classmethod
    def digest_is_sha256(cls, value: str) -> str:
        if not _SHA256_RE.fullmatch(value):
            raise ValueError("artifact digest must be a lowercase SHA-256 value")
        return value


class RunReceipt(BaseModel):
    """Strict schema-version-1 identity for one completed managed run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    experiment_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    run_spec_digest: str
    scenario_digest: str
    approved_plan_digest: str
    inventory_lab_version: str = Field(min_length=1)
    artifacts: tuple[ProducedArtifact, ...] = Field(min_length=1)

    @field_validator("run_spec_digest", "scenario_digest", "approved_plan_digest")
    @classmethod
    def digest_is_sha256(cls, value: str) -> str:
        if not _SHA256_RE.fullmatch(value):
            raise ValueError("receipt digests must be lowercase SHA-256 values")
        return value

    @model_validator(mode="after")
    def artifacts_belong_to_run(self) -> RunReceipt:
        prefix = ("runs", self.run_id)
        paths = [artifact.path for artifact in self.artifacts]
        if len(paths) != len(set(paths)):
            raise ValueError("receipt artifact paths must be unique")
        for value in paths:
            parts = PurePosixPath(value).parts
            if parts[:2] != prefix or parts == (*prefix, "run-spec.json") or parts == (*prefix, "receipt.json"):
                raise ValueError(f"receipt artifact path must be inside runs/{self.run_id}/")
        return self


def canonical_run_receipt_bytes(receipt: RunReceipt) -> bytes:
    """Return stable JSON bytes for exclusive receipt creation."""
    return (
        json.dumps(
            receipt.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


__all__ = ["ProducedArtifact", "RunReceipt", "canonical_run_receipt_bytes"]
