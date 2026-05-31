"""Policy-wrapped Deep Agents virtual backends for discovery workflows."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Literal

import yaml
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from deepagents.backends.protocol import (
    EditResult,
    FileInfo,
    GlobResult,
    GrepMatch,
    GrepResult,
    LsResult,
    ReadResult,
    WriteResult,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .seed_visibility import find_seed_id_leaks

BackendMode = Literal["read_only", "write_once", "read_write", "scratch"]
BackendKind = Literal["state", "filesystem"]

_CREDENTIAL_RE = re.compile(
    r"(?i)(api[_-]?key|token|secret|password|credential|authorization|bearer|"
    r"nvapi-[a-z0-9_-]+|sk-[a-z0-9_-]+)"
)
_FORBIDDEN_PATH_PARTS = {
    ".env",
    ".git",
    ".cursor",
    "docs",
    "tests",
    "src",
    "configs/discovery/seeds",
    "hidden_promotion",
    "hidden_stress",
}


class DeepAgentsBackendRouteConfig(BaseModel):
    """One virtual backend route exposed to Deep Agents."""

    model_config = ConfigDict(extra="forbid")

    route_id: str
    virtual_prefix: str
    backend: BackendKind = "state"
    mode: BackendMode
    root: Path | None = None
    max_bytes: int = 64 * 1024
    allowed_read_globs: list[str] = Field(default_factory=lambda: ["**/*"])
    allowed_write_paths: list[str] = Field(default_factory=list)
    redact_hidden_seeds: Literal[True] = True
    reject_credentials: Literal[True] = True

    @field_validator("route_id")
    @classmethod
    def route_id_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("backend route_id must not be empty")
        return value

    @field_validator("virtual_prefix")
    @classmethod
    def virtual_prefix_is_absolute_route(cls, value: str) -> str:
        if not value.startswith("/") or not value.endswith("/"):
            raise ValueError("backend virtual_prefix must start and end with '/'")
        parts = PurePosixPath(value).parts
        if ".." in parts or "~" in parts:
            raise ValueError("backend virtual_prefix must not contain traversal")
        return value

    @field_validator("root")
    @classmethod
    def root_is_relative_when_present(cls, value: Path | None) -> Path | None:
        if value is None:
            return value
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("backend root must be relative without traversal")
        root_text = value.as_posix()
        forbidden = [part for part in _FORBIDDEN_PATH_PARTS if part in root_text]
        if forbidden:
            raise ValueError(f"backend root exposes forbidden path component(s): {forbidden}")
        return value

    @field_validator("max_bytes")
    @classmethod
    def max_bytes_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("backend max_bytes must be positive")
        return value

    @field_validator("allowed_read_globs", "allowed_write_paths")
    @classmethod
    def virtual_globs_and_paths_are_safe(cls, value: list[str]) -> list[str]:
        for item in value:
            if not item.strip():
                raise ValueError("backend path entries must not be empty")
            parts = PurePosixPath(item.replace("\\", "/")).parts
            if ".." in parts or "~" in parts:
                raise ValueError("backend path entries must not contain traversal")
        return value

    @model_validator(mode="after")
    def route_policy_is_safe(self) -> DeepAgentsBackendRouteConfig:
        if self.backend == "filesystem" and self.root is None:
            raise ValueError("filesystem backend routes require root")
        if self.mode == "read_only" and self.allowed_write_paths:
            raise ValueError("read_only backend routes cannot declare allowed_write_paths")
        if self.mode in {"write_once", "read_write"} and not self.allowed_write_paths:
            raise ValueError("writable backend routes must declare allowed_write_paths")
        return self


class DeepAgentsBackendsConfig(BaseModel):
    """Backend route registry loaded from configs/discovery/deep_agents."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    default_backend: Literal["state"] = "state"
    allow_unmatched_paths: Literal[False] = False
    routes: list[DeepAgentsBackendRouteConfig]

    @field_validator("routes")
    @classmethod
    def routes_cover_required_prefixes(
        cls, value: list[DeepAgentsBackendRouteConfig]
    ) -> list[DeepAgentsBackendRouteConfig]:
        required = {"/context/", "/evidence/", "/task/", "/workspace/", "/memories/", "/scratch/"}
        prefixes = {route.virtual_prefix for route in value}
        missing = sorted(required - prefixes)
        if missing:
            raise ValueError(f"Deep Agents backend routes missing required prefix(es): {missing}")
        if len(prefixes) != len(value):
            raise ValueError("Deep Agents backend virtual_prefix entries must be unique")
        route_ids = [route.route_id for route in value]
        if len(set(route_ids)) != len(route_ids):
            raise ValueError("Deep Agents backend route_id entries must be unique")
        return value


class PolicyWrappedBackend:
    """Backend wrapper that audits and enforces repo route policy."""

    def __init__(
        self,
        *,
        route: DeepAgentsBackendRouteConfig,
        backend: StateBackend | FilesystemBackend,
        hidden_seed_ids: list[int] | None = None,
    ) -> None:
        self.route = route
        self.backend = backend
        self.hidden_seed_ids = [int(seed_id) for seed_id in hidden_seed_ids or []]
        self.audit_log: list[dict[str, str]] = []

    def ls(self, path: str) -> LsResult:
        error = self._validate_access("read", path)
        if error:
            return LsResult(error=error, entries=None)
        self._audit("ls", path)
        result = self.backend.ls(self._backend_path(path))
        if self.route.backend != "state" or result.entries is None:
            return result
        return LsResult(
            error=result.error,
            entries=[self._route_local_file_info(entry) for entry in result.entries],
        )

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        error = self._validate_access("read", file_path)
        if error:
            return ReadResult(error=error, file_data=None)
        self._audit("read", file_path)
        return self.backend.read(self._backend_path(file_path), offset, limit)

    def grep(self, pattern: str, path: str | None = None, glob: str | None = None) -> GrepResult:
        error = self._validate_text(pattern) or self._validate_access("read", path or "/")
        if error:
            return GrepResult(error=error, matches=None)
        self._audit("grep", path or "/")
        result = self.backend.grep(pattern, self._backend_path(path or "/"), glob)
        if self.route.backend != "state" or result.matches is None:
            return result
        return GrepResult(
            error=result.error,
            matches=[self._route_local_grep_match(match) for match in result.matches],
        )

    def glob(self, pattern: str, path: str = "/") -> GlobResult:
        error = self._validate_text(pattern) or self._validate_access("read", path)
        if error:
            return GlobResult(error=error, matches=None)
        self._audit("glob", path)
        result = self.backend.glob(pattern, self._backend_path(path))
        if self.route.backend != "state" or result.matches is None:
            return result
        return GlobResult(
            error=result.error,
            matches=[self._route_local_file_info(match) for match in result.matches],
        )

    def write(self, file_path: str, content: str) -> WriteResult:
        error = self._validate_access("write", file_path) or self._validate_text(content)
        if error:
            return WriteResult(error=error, path=None)
        if len(content.encode("utf-8")) > self.route.max_bytes:
            return WriteResult(
                error="backend write exceeds route max_bytes",
                path=None,
            )
        self._audit("write", file_path)
        result = self.backend.write(self._backend_path(file_path), content)
        if self.route.backend != "state" or result.path is None:
            return result
        return WriteResult(error=result.error, path=self._route_local_path(result.path))

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        error = (
            self._validate_access("write", file_path)
            or self._validate_text(old_string)
            or self._validate_text(new_string)
        )
        if error:
            return EditResult(error=error, path=None, occurrences=None)
        self._audit("edit", file_path)
        result = self.backend.edit(
            self._backend_path(file_path),
            old_string,
            new_string,
            replace_all,
        )
        if self.route.backend != "state" or result.path is None:
            return result
        return EditResult(
            error=result.error,
            path=self._route_local_path(result.path),
            occurrences=result.occurrences,
        )

    def _backend_path(self, path: str) -> str:
        if self.route.backend != "state":
            return path
        if path.startswith(self.route.virtual_prefix):
            return path
        return f"{self.route.virtual_prefix.rstrip('/')}/{path.lstrip('/')}"

    def _route_local_path(self, path: str) -> str:
        if self.route.backend != "state":
            return path
        prefix = self.route.virtual_prefix
        if path.startswith(prefix):
            suffix = path[len(prefix) :]
            return f"/{suffix}" if suffix else "/"
        route_root = prefix.rstrip("/")
        if path == route_root:
            return "/"
        return path

    def _route_local_file_info(self, info: FileInfo) -> FileInfo:
        return FileInfo(
            path=self._route_local_path(info.get("path", "")),
            is_dir=info.get("is_dir", False),
            size=info.get("size", 0),
            modified_at=info.get("modified_at", ""),
        )

    def _route_local_grep_match(self, match: GrepMatch) -> GrepMatch:
        return GrepMatch(
            path=self._route_local_path(match.get("path", "")),
            line=match.get("line", 0),
            text=match.get("text", ""),
        )

    def _validate_access(self, operation: Literal["read", "write"], path: str) -> str | None:
        if not path.startswith("/"):
            return "backend paths must be absolute virtual paths"
        parts = PurePosixPath(path.replace("\\", "/")).parts
        if ".." in parts or "~" in parts:
            return "backend path traversal is denied"
        text = path.lower()
        if "hidden_promotion" in text or "hidden_stress" in text:
            return "hidden seed and hidden stress paths are denied"
        if find_seed_id_leaks(path, self.hidden_seed_ids):
            return "hidden seed IDs are denied"
        if operation == "write":
            if self.route.mode == "read_only":
                return "backend route is read-only"
            if not self._path_allowed_for_write(path):
                return "backend write path is not allowlisted"
        return None

    def _validate_text(self, text: str) -> str | None:
        if self.route.reject_credentials and _CREDENTIAL_RE.search(text):
            return "credential-like content is denied"
        lowered = text.lower()
        if "hidden_promotion" in lowered or "hidden_stress" in lowered:
            return "hidden seed and hidden stress content is denied"
        if find_seed_id_leaks(text, self.hidden_seed_ids):
            return "hidden seed IDs are denied"
        return None

    def _path_allowed_for_write(self, path: str) -> bool:
        if not self.route.allowed_write_paths:
            return False
        normalized = self._route_local_path(path).lstrip("/")
        return normalized in {item.lstrip("/") for item in self.route.allowed_write_paths}

    def _audit(self, operation: str, path: str) -> None:
        self.audit_log.append(
            {"route_id": self.route.route_id, "operation": operation, "path": path}
        )


def load_deep_agents_backends_config(path: Path) -> DeepAgentsBackendsConfig:
    """Read and validate a Deep Agents backends YAML file."""
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Deep Agents backends config must be a YAML mapping: {path}")
    return DeepAgentsBackendsConfig.model_validate(raw)


def build_deep_agents_backend(
    config: DeepAgentsBackendsConfig,
    *,
    run_dir: Path,
    hidden_seed_ids: list[int] | None = None,
) -> CompositeBackend:
    """Build a CompositeBackend with policy wrappers for every route."""
    routes = {}
    for route in config.routes:
        if route.backend == "filesystem":
            if route.root is None:
                raise ValueError(f"filesystem route {route.route_id} missing root")
            root = run_dir / route.root
            root.mkdir(parents=True, exist_ok=True)
            backend = FilesystemBackend(root_dir=root)
        else:
            backend = StateBackend()
        routes[route.virtual_prefix] = PolicyWrappedBackend(
            route=route,
            backend=backend,
            hidden_seed_ids=hidden_seed_ids,
        )
    return CompositeBackend(default=StateBackend(), routes=routes)


def candidate_virtual_workspace_backends_config(
    *,
    max_bytes: int = 1_000_000,
) -> DeepAgentsBackendsConfig:
    """Return the in-memory route policy for candidate implementation coding."""
    return DeepAgentsBackendsConfig(
        routes=[
            DeepAgentsBackendRouteConfig(
                route_id="candidate_task",
                virtual_prefix="/task/",
                backend="state",
                mode="read_only",
                max_bytes=max_bytes,
            ),
            DeepAgentsBackendRouteConfig(
                route_id="candidate_workspace",
                virtual_prefix="/workspace/",
                backend="state",
                mode="write_once",
                max_bytes=max_bytes,
                allowed_write_paths=[
                    "candidate.py",
                    "candidate_metadata.json",
                    "notes.md",
                ],
            ),
            DeepAgentsBackendRouteConfig(
                route_id="candidate_context_denied",
                virtual_prefix="/context/",
                backend="state",
                mode="read_only",
                max_bytes=max_bytes,
                allowed_read_globs=[],
            ),
            DeepAgentsBackendRouteConfig(
                route_id="candidate_evidence_denied",
                virtual_prefix="/evidence/",
                backend="state",
                mode="read_only",
                max_bytes=max_bytes,
                allowed_read_globs=[],
            ),
            DeepAgentsBackendRouteConfig(
                route_id="candidate_memories_denied",
                virtual_prefix="/memories/",
                backend="state",
                mode="read_only",
                max_bytes=max_bytes,
                allowed_read_globs=[],
            ),
            DeepAgentsBackendRouteConfig(
                route_id="candidate_scratch_denied",
                virtual_prefix="/scratch/",
                backend="state",
                mode="read_only",
                max_bytes=max_bytes,
                allowed_read_globs=[],
            ),
        ]
    )


def build_candidate_virtual_workspace_backend(
    *,
    hidden_seed_ids: list[int] | None = None,
    max_bytes: int = 1_000_000,
) -> tuple[CompositeBackend, DeepAgentsBackendsConfig]:
    """Build a deny-by-default in-memory backend for candidate coding."""
    config = candidate_virtual_workspace_backends_config(max_bytes=max_bytes)
    backend = build_deep_agents_backend(
        config,
        run_dir=Path("."),
        hidden_seed_ids=hidden_seed_ids,
    )
    return backend, config


def backend_routes_hash(config: DeepAgentsBackendsConfig) -> str:
    """Return a stable hash for trace metadata."""
    payload = config.model_dump(mode="json")
    data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


__all__ = [
    "DeepAgentsBackendRouteConfig",
    "DeepAgentsBackendsConfig",
    "PolicyWrappedBackend",
    "backend_routes_hash",
    "build_candidate_virtual_workspace_backend",
    "build_deep_agents_backend",
    "candidate_virtual_workspace_backends_config",
    "load_deep_agents_backends_config",
]
