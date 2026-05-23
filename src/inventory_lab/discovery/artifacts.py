"""JSON and JSONL helpers for discovery artifacts.

The helpers in this module provide storage mechanics only. They do not interpret
simulator semantics, candidate behavior, rewards, costs, KPIs, or seed policy
beyond optional hidden-seed leak checks on serialized payloads.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel

from .seed_visibility import find_seed_id_leaks

ModelT = TypeVar("ModelT", bound=BaseModel)


class DiscoveryArtifactError(ValueError):
    """Base error for discovery artifact persistence failures."""


class DiscoveryArtifactRefError(DiscoveryArtifactError):
    """Raised when an artifact reference cannot be normalized or read."""

    def __init__(
        self,
        *,
        code: str,
        raw_path: str | None,
        kind: str,
        run_dir: Path,
        message: str,
    ) -> None:
        self.finding = {
            "code": code,
            "kind": kind,
            "path": raw_path,
            "run_dir": str(run_dir),
            "message": message,
        }
        super().__init__(json.dumps(self.finding, sort_keys=True))


class DiscoveryArtifactSeedLeakError(DiscoveryArtifactError):
    """Raised when a candidate-visible artifact contains hidden seed IDs."""

    def __init__(self, *, artifact_name: str, leaked_seed_ids: Sequence[int]) -> None:
        self.artifact_name = artifact_name
        self.leaked_seed_ids = tuple(leaked_seed_ids)
        super().__init__(
            f"{artifact_name} leaked hidden promotion seed IDs: {list(self.leaked_seed_ids)}"
        )


ArtifactHashBasis = Literal["persisted_bytes", "canonical_json"]


@dataclass(frozen=True)
class ArtifactRef:
    """Canonical run-local, hash-addressed artifact reference."""

    artifact_id: str
    path: str
    kind: str
    hash: str
    candidate_visible: bool
    hash_basis: ArtifactHashBasis = "persisted_bytes"

    def to_source_ref_payload(self) -> dict[str, Any]:
        """Return a JSON payload compatible with ``DiscoverySourceArtifactRef``."""
        return {
            "artifact_id": self.artifact_id,
            "path": self.path,
            "kind": self.kind,
            "hash": self.hash,
            "candidate_visible": self.candidate_visible,
            "hash_basis": self.hash_basis,
        }


def json_ready(payload: BaseModel | Mapping[str, Any]) -> dict[str, Any]:
    """Return a JSON-serializable dict for a Pydantic model or mapping."""
    if isinstance(payload, BaseModel):
        return payload.model_dump(mode="json")
    return dict(payload)


def normalize_artifact_ref(
    run_dir: Path,
    raw_path: str | Path | None,
    *,
    kind: str,
    candidate_visible: bool,
    allow_legacy_artifact_root: bool = True,
    forbidden_path_markers: Sequence[str] = (),
) -> ArtifactRef:
    """Normalize a run-local file reference and compute its persisted-byte hash.

    Persisted references are always returned as paths relative to ``run_dir``.
    Existing artifact-root-relative references such as
    ``artifacts/discovery/<run_id>/evaluations/.../score.json`` are accepted
    only through this explicit legacy normalizer.
    """
    absolute, relative_text = _resolve_artifact_path(
        run_dir,
        raw_path,
        kind=kind,
        allow_legacy_artifact_root=allow_legacy_artifact_root,
        allow_directory=False,
        require_exists=True,
    )
    marker = next(
        (marker for marker in forbidden_path_markers if marker and marker in relative_text),
        None,
    )
    if marker is not None:
        _raise_artifact_ref_error(
            "artifact_ref_hidden_path",
            raw_path,
            kind,
            run_dir,
            f"artifact path contains forbidden hidden marker {marker!r}: {relative_text}",
        )
    digest = sha256(absolute.read_bytes()).hexdigest()
    return ArtifactRef(
        artifact_id=relative_text,
        path=relative_text,
        kind=kind,
        hash=digest,
        candidate_visible=candidate_visible,
        hash_basis="persisted_bytes",
    )


def normalize_artifact_path_for_storage(
    run_dir: Path,
    raw_path: str | Path | None,
    *,
    kind: str,
    allow_legacy_artifact_root: bool = True,
    allow_directory: bool = True,
    allow_missing: bool = False,
) -> str | None:
    """Return a run-relative path for persisted store/UI fields.

    Non-path references such as ``builtin:no_order`` can be retained by passing
    ``allow_missing=True``. Existing run-local file or directory paths are
    normalized to run-relative form.
    """
    if raw_path is None:
        return None
    try:
        _, relative_text = _resolve_artifact_path(
            run_dir,
            raw_path,
            kind=kind,
            allow_legacy_artifact_root=allow_legacy_artifact_root,
            allow_directory=allow_directory,
            require_exists=not allow_missing,
        )
    except DiscoveryArtifactRefError:
        if allow_missing:
            return str(raw_path)
        raise
    return relative_text


def load_json_object_artifact_ref(
    run_dir: Path,
    raw_path: str | Path | None,
    *,
    kind: str,
    candidate_visible: bool,
    allow_legacy_artifact_root: bool = True,
    forbidden_path_markers: Sequence[str] = (),
) -> tuple[dict[str, Any], ArtifactRef]:
    """Load a normalized JSON object artifact and return its source ref."""
    ref = normalize_artifact_ref(
        run_dir,
        raw_path,
        kind=kind,
        candidate_visible=candidate_visible,
        allow_legacy_artifact_root=allow_legacy_artifact_root,
        forbidden_path_markers=forbidden_path_markers,
    )
    path = Path(run_dir) / ref.path
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        _raise_artifact_ref_error(
            "artifact_ref_invalid_json",
            raw_path,
            kind,
            run_dir,
            f"artifact reference is not valid JSON: {exc}",
        )
    if not isinstance(payload, dict):
        _raise_artifact_ref_error(
            "artifact_ref_not_json_object",
            raw_path,
            kind,
            run_dir,
            "artifact reference must contain a JSON object",
        )
    return payload, ref


def _resolve_artifact_path(
    run_dir: Path,
    raw_path: str | Path | None,
    *,
    kind: str,
    allow_legacy_artifact_root: bool,
    allow_directory: bool,
    require_exists: bool,
) -> tuple[Path, str]:
    raw_text = "" if raw_path is None else str(raw_path).strip()
    if not raw_text:
        _raise_artifact_ref_error(
            "artifact_ref_missing",
            raw_text or None,
            kind,
            run_dir,
            "artifact reference path is required",
        )
    posix_text = raw_text.replace("\\", "/")
    posix_parts = tuple(part for part in posix_text.split("/") if part)
    if ".." in posix_parts:
        _raise_artifact_ref_error(
            "artifact_ref_traversal",
            raw_text,
            kind,
            run_dir,
            "artifact reference path must not contain traversal",
        )

    root = Path(run_dir).resolve()
    path = Path(posix_text)
    candidates: list[Path] = []
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.append(Path(run_dir) / path)
        if allow_legacy_artifact_root:
            suffix = _legacy_artifact_root_suffix(posix_parts, run_id=Path(run_dir).name)
            if suffix is not None:
                candidates.append(Path(run_dir) / suffix)

    directory_candidate: Path | None = None
    for candidate in candidates:
        if not candidate.exists():
            continue
        if candidate.is_dir():
            directory_candidate = candidate
            if not allow_directory:
                continue
        resolved = candidate.resolve()
        try:
            relative = resolved.relative_to(root)
        except ValueError:
            _raise_artifact_ref_error(
                "artifact_ref_outside_run",
                raw_text,
                kind,
                run_dir,
                f"artifact reference resolves outside run directory: {resolved}",
            )
        return resolved, relative.as_posix()

    if directory_candidate is not None:
        _raise_artifact_ref_error(
            "artifact_ref_is_directory",
            raw_text,
            kind,
            run_dir,
            f"artifact reference must be a file, got directory: {directory_candidate}",
        )
    if require_exists:
        _raise_artifact_ref_error(
            "artifact_ref_not_found",
            raw_text,
            kind,
            run_dir,
            "artifact reference does not resolve to a readable run-local path",
        )
    return Path(run_dir) / path, path.as_posix()


def _legacy_artifact_root_suffix(parts: Sequence[str], *, run_id: str) -> Path | None:
    for idx in range(0, max(0, len(parts) - 2)):
        if parts[idx : idx + 2] != ("artifacts", "discovery"):
            continue
        if parts[idx + 2] != run_id:
            continue
        suffix = parts[idx + 3 :]
        if not suffix:
            return None
        return Path(*suffix)
    return None


def _raise_artifact_ref_error(
    code: str,
    raw_path: str | Path | None,
    kind: str,
    run_dir: Path,
    message: str,
) -> None:
    raise DiscoveryArtifactRefError(
        code=code,
        raw_path=None if raw_path is None else str(raw_path),
        kind=kind,
        run_dir=run_dir,
        message=message,
    )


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
    "ArtifactHashBasis",
    "ArtifactRef",
    "DiscoveryArtifactError",
    "DiscoveryArtifactRefError",
    "DiscoveryArtifactSeedLeakError",
    "DiscoveryArtifactStore",
    "append_jsonl_artifact",
    "assert_no_hidden_seed_leaks",
    "json_ready",
    "load_json_object_artifact_ref",
    "normalize_artifact_path_for_storage",
    "normalize_artifact_ref",
    "read_json_artifact",
    "read_jsonl_artifacts",
    "write_json_artifact",
]
