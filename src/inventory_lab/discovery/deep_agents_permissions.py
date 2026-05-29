"""Deep Agents permission compilation for discovery workflows.

Deep Agents filesystem permissions protect built-in filesystem tools only.
Custom discovery tools still enforce artifact, redaction, path, mutation, and
seed-visibility policy internally.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from deepagents.middleware.filesystem import FilesystemPermission
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

FilesystemOperation = Literal["read", "write"]
PermissionMode = Literal["allow", "deny"]

DENY_ALL_PATH = "/**"


class DeepAgentsPermissionRuleConfig(BaseModel):
    """One first-match filesystem permission rule."""

    model_config = ConfigDict(extra="forbid")

    operations: list[FilesystemOperation]
    paths: list[str]
    mode: PermissionMode = "allow"
    reason: str

    @field_validator("operations")
    @classmethod
    def operations_not_empty(cls, value: list[FilesystemOperation]) -> list[FilesystemOperation]:
        if not value:
            raise ValueError("permission operations must not be empty")
        if len(set(value)) != len(value):
            raise ValueError("permission operations must be unique")
        return value

    @field_validator("paths")
    @classmethod
    def paths_are_absolute_virtual_paths(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("permission paths must not be empty")
        for path in value:
            if not path.startswith("/"):
                raise ValueError(f"permission path must start with '/': {path}")
            parts = Path(path.replace("\\", "/")).parts
            if ".." in parts or "~" in parts:
                raise ValueError(f"permission path must not contain traversal: {path}")
        return value

    @field_validator("reason")
    @classmethod
    def reason_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("permission reason must not be empty")
        return value


class DeepAgentsPermissionProfileConfig(BaseModel):
    """Explicit permission profile for a supervisor or subagent role."""

    model_config = ConfigDict(extra="forbid")

    description: str
    rules: list[DeepAgentsPermissionRuleConfig]

    @field_validator("description")
    @classmethod
    def description_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("permission profile description must not be empty")
        return value

    @model_validator(mode="after")
    def ends_with_deny_all(self) -> DeepAgentsPermissionProfileConfig:
        require_deny_all_tail(self.rules)
        return self


class DeepAgentsPermissionsConfig(BaseModel):
    """Permission profile registry loaded from configs/discovery/deep_agents."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    profiles: dict[str, DeepAgentsPermissionProfileConfig] = Field(default_factory=dict)

    @field_validator("profiles")
    @classmethod
    def profiles_not_empty(
        cls, value: dict[str, DeepAgentsPermissionProfileConfig]
    ) -> dict[str, DeepAgentsPermissionProfileConfig]:
        if not value:
            raise ValueError("Deep Agents permissions must declare profiles")
        for name in value:
            if not name.strip():
                raise ValueError("permission profile names must not be empty")
        return value


def require_deny_all_tail(rules: list[DeepAgentsPermissionRuleConfig]) -> None:
    """Fail unless the last permission rule explicitly denies all reads/writes."""
    if not rules:
        raise ValueError("permission profile rules must not be empty")
    tail = rules[-1]
    if tail.mode != "deny":
        raise ValueError("permission profile must end with deny-all behavior")
    if set(tail.operations) != {"read", "write"}:
        raise ValueError("deny-all tail must cover read and write operations")
    if tail.paths != [DENY_ALL_PATH]:
        raise ValueError(f"deny-all tail must use {DENY_ALL_PATH!r}")


def load_deep_agents_permissions_config(path: Path) -> DeepAgentsPermissionsConfig:
    """Read and validate a Deep Agents permissions YAML file."""
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Deep Agents permissions config must be a YAML mapping: {path}")
    return DeepAgentsPermissionsConfig.model_validate(raw)


def compile_permission_profile(
    config: DeepAgentsPermissionsConfig,
    profile_name: str,
) -> list[FilesystemPermission]:
    """Compile a named profile into Deep Agents filesystem permissions."""
    try:
        profile = config.profiles[profile_name]
    except KeyError as exc:
        raise ValueError(f"unknown Deep Agents permission profile: {profile_name}") from exc
    require_deny_all_tail(profile.rules)
    return [
        FilesystemPermission(
            operations=list(rule.operations),
            paths=list(rule.paths),
            mode=rule.mode,
        )
        for rule in profile.rules
    ]


def permission_profile_hash(config: DeepAgentsPermissionsConfig, profile_name: str) -> str:
    """Return a stable hash for trace metadata."""
    profile = config.profiles[profile_name]
    payload = profile.model_dump(mode="json")
    data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def assert_candidate_implementation_profile_isolated(
    config: DeepAgentsPermissionsConfig,
    profile_name: str = "candidate_implementation_agent",
) -> None:
    """Validate the production candidate-coding filesystem boundary."""
    compiled = compile_permission_profile(config, profile_name)
    allowed_read_paths: set[str] = set()
    allowed_write_paths: set[str] = set()
    for rule in compiled:
        if rule.mode != "allow":
            continue
        if "read" in rule.operations:
            allowed_read_paths.update(rule.paths)
        if "write" in rule.operations:
            allowed_write_paths.update(rule.paths)

    if allowed_read_paths != {"/task/**"}:
        raise ValueError(
            "candidate_implementation_agent may read only the controlled /task/** route"
        )
    expected_writes = {
        "/workspace/candidate.py",
        "/workspace/candidate_metadata.json",
        "/workspace/notes.md",
    }
    if allowed_write_paths != expected_writes:
        raise ValueError(
            "candidate_implementation_agent may write only candidate.py, "
            "candidate_metadata.json, and notes.md under /workspace"
        )


__all__ = [
    "DENY_ALL_PATH",
    "DeepAgentsPermissionProfileConfig",
    "DeepAgentsPermissionRuleConfig",
    "DeepAgentsPermissionsConfig",
    "assert_candidate_implementation_profile_isolated",
    "compile_permission_profile",
    "load_deep_agents_permissions_config",
    "permission_profile_hash",
    "require_deny_all_tail",
]
