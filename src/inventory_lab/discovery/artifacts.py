"""JSON and JSONL helpers for discovery artifacts.

The helpers in this module provide storage mechanics only. They do not interpret
simulator semantics, candidate behavior, rewards, costs, KPIs, or seed policy
beyond optional hidden-seed leak checks on serialized payloads.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from .seed_visibility import find_seed_id_leaks

ModelT = TypeVar("ModelT", bound=BaseModel)


class DiscoveryArtifactError(ValueError):
    """Base error for discovery artifact persistence failures."""


class DiscoveryArtifactSeedLeakError(DiscoveryArtifactError):
    """Raised when a candidate-visible artifact contains hidden seed IDs."""

    def __init__(self, *, artifact_name: str, leaked_seed_ids: Sequence[int]) -> None:
        self.artifact_name = artifact_name
        self.leaked_seed_ids = tuple(leaked_seed_ids)
        super().__init__(
            f"{artifact_name} leaked hidden promotion seed IDs: {list(self.leaked_seed_ids)}"
        )


def json_ready(payload: BaseModel | Mapping[str, Any]) -> dict[str, Any]:
    """Return a JSON-serializable dict for a Pydantic model or mapping."""
    if isinstance(payload, BaseModel):
        return payload.model_dump(mode="json")
    return dict(payload)


def assert_no_hidden_seed_leaks(
    payload: BaseModel | Mapping[str, Any],
    *,
    hidden_seed_ids: Iterable[int],
    artifact_name: str,
) -> None:
    """Fail closed if ``payload`` contains hidden promotion seed IDs."""
    leaked = find_seed_id_leaks(json_ready(payload), hidden_seed_ids)
    if leaked:
        raise DiscoveryArtifactSeedLeakError(
            artifact_name=artifact_name,
            leaked_seed_ids=leaked,
        )


def write_json_artifact(
    path: Path,
    payload: BaseModel | Mapping[str, Any],
    *,
    hidden_seed_ids: Iterable[int] = (),
    scan_for_seed_leaks: bool = False,
) -> Path:
    """Write one structured JSON artifact and optionally scan for seed leaks."""
    data = json_ready(payload)
    if scan_for_seed_leaks:
        assert_no_hidden_seed_leaks(
            data,
            hidden_seed_ids=hidden_seed_ids,
            artifact_name=path.name,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def read_json_artifact(path: Path, model_type: type[ModelT]) -> ModelT:
    """Read and validate one JSON artifact as ``model_type``."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise DiscoveryArtifactError(f"JSON artifact must contain an object: {path}")
    return model_type.model_validate(raw)


def append_jsonl_artifact(
    path: Path,
    payload: BaseModel | Mapping[str, Any],
    *,
    hidden_seed_ids: Iterable[int] = (),
    scan_for_seed_leaks: bool = False,
) -> Path:
    """Append one structured record to a JSONL artifact."""
    data = json_ready(payload)
    if scan_for_seed_leaks:
        assert_no_hidden_seed_leaks(
            data,
            hidden_seed_ids=hidden_seed_ids,
            artifact_name=path.name,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(data, sort_keys=True) + "\n")
    return path


def read_jsonl_artifacts(path: Path, model_type: type[ModelT]) -> list[ModelT]:
    """Read and validate all non-empty records from a JSONL artifact."""
    records: list[ModelT] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            if not isinstance(raw, dict):
                raise DiscoveryArtifactError(
                    f"JSONL record must contain an object: {path}:{line_number}"
                )
            records.append(model_type.model_validate(raw))
    return records


class DiscoveryArtifactStore:
    """Root-scoped writer for discovery JSON and JSONL artifacts."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, relative_path: str | Path) -> Path:
        """Resolve a relative artifact path under the store root."""
        relative = Path(relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise DiscoveryArtifactError(
                f"artifact path must be relative to store root: {relative}"
            )
        return self.root / relative

    def write_json(
        self,
        relative_path: str | Path,
        payload: BaseModel | Mapping[str, Any],
        *,
        hidden_seed_ids: Iterable[int] = (),
        scan_for_seed_leaks: bool = False,
    ) -> Path:
        """Write a JSON artifact under the store root."""
        return write_json_artifact(
            self.path_for(relative_path),
            payload,
            hidden_seed_ids=hidden_seed_ids,
            scan_for_seed_leaks=scan_for_seed_leaks,
        )

    def read_json(self, relative_path: str | Path, model_type: type[ModelT]) -> ModelT:
        """Read and validate a JSON artifact under the store root."""
        return read_json_artifact(self.path_for(relative_path), model_type)

    def append_jsonl(
        self,
        relative_path: str | Path,
        payload: BaseModel | Mapping[str, Any],
        *,
        hidden_seed_ids: Iterable[int] = (),
        scan_for_seed_leaks: bool = False,
    ) -> Path:
        """Append a JSONL artifact under the store root."""
        return append_jsonl_artifact(
            self.path_for(relative_path),
            payload,
            hidden_seed_ids=hidden_seed_ids,
            scan_for_seed_leaks=scan_for_seed_leaks,
        )

    def read_jsonl(self, relative_path: str | Path, model_type: type[ModelT]) -> list[ModelT]:
        """Read and validate JSONL artifacts under the store root."""
        return read_jsonl_artifacts(self.path_for(relative_path), model_type)


__all__ = [
    "DiscoveryArtifactError",
    "DiscoveryArtifactSeedLeakError",
    "DiscoveryArtifactStore",
    "append_jsonl_artifact",
    "assert_no_hidden_seed_leaks",
    "json_ready",
    "read_json_artifact",
    "read_jsonl_artifacts",
    "write_json_artifact",
]
