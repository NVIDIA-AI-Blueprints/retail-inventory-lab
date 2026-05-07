"""Optional NAT workflow config and artifact tools for discovery.

The functions in this module are offline orchestration adapters. They read and
write discovery artifacts and NAT trace records, but they do not construct a
simulator, run rollouts, score candidates, or define inventory semantics.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .artifacts import DiscoveryArtifactStore, append_jsonl_artifact
from .models import NatEndpointClass, NatRedactionStatus, NatTraceRecord, NatTraceStatus

NatMode = Literal["disabled", "auto", "enabled"]
NatFallbackMode = Literal["local", "disabled"]
NatTelemetryMode = Literal["metadata_only", "disabled"]
NatWorkflowPurpose = Literal[
    "base_models",
    "suggest",
    "plan_candidates",
    "analyze",
    "promote",
    "discovery_loop",
]
NatPermission = Literal[
    "read_artifacts",
    "write_artifacts",
    "write_trace",
    "write_ideas",
    "write_selector_decisions",
    "write_prompts",
    "write_task_packets",
    "write_reviews",
    "schedule_evaluation",
    "draft_promotion",
    "request_model",
]

_REDACTED_SEED = "[REDACTED_HIDDEN_PROMOTION_SEED]"
_REDACTED_PATH = "[REDACTED_HIDDEN_PATH]"


class NatModelProfile(BaseModel):
    """One NAT LLM profile sourced from config, never from hidden code paths."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    endpoint_class: NatEndpointClass
    endpoint_url: str | None = None
    credential_env: str | None = None
    timeout_sec: float = 60.0
    retries: int = 1
    temperature: float | None = None
    max_tokens: int | None = None

    @field_validator("model_name")
    @classmethod
    def model_name_not_empty(cls, value: str) -> str:
        return _non_empty(value, "model_name")

    @field_validator("credential_env")
    @classmethod
    def credential_env_is_a_name(cls, value: str | None) -> str | None:
        if value is None:
            return value
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("credential_env must not be empty when set")
        lowered = cleaned.lower()
        if lowered.startswith(("sk-", "nvapi-")) or " " in cleaned or "=" in cleaned:
            raise ValueError("credential_env must name an environment variable, not a secret")
        return cleaned

    @field_validator("timeout_sec")
    @classmethod
    def timeout_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("timeout_sec must be positive")
        return value

    @field_validator("retries")
    @classmethod
    def retries_non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("retries must be non-negative")
        return value

    @field_validator("temperature")
    @classmethod
    def temperature_positive_when_set(cls, value: float | None) -> float | None:
        if value is not None and value <= 0:
            raise ValueError("temperature must be positive when configured")
        return value

    @field_validator("max_tokens")
    @classmethod
    def max_tokens_positive_when_set(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError("max_tokens must be positive when configured")
        return value


class NatFunctionConfig(BaseModel):
    """One artifact-bounded NAT function/tool declaration."""

    model_config = ConfigDict(extra="forbid")

    description: str
    permissions: list[NatPermission]
    input_artifact_kinds: list[str] = Field(default_factory=list)
    output_artifact_kinds: list[str] = Field(default_factory=list)

    @field_validator("description")
    @classmethod
    def description_not_empty(cls, value: str) -> str:
        return _non_empty(value, "description")

    @field_validator("permissions")
    @classmethod
    def permissions_not_empty(cls, value: list[NatPermission]) -> list[NatPermission]:
        if not value:
            raise ValueError("function permissions must not be empty")
        return value


class NatWorkflowStep(BaseModel):
    """One step in a config-defined NAT workflow graph."""

    model_config = ConfigDict(extra="forbid")

    name: str
    agent_role: str
    function: str
    llm: str | None = None
    input_artifacts: list[str] = Field(default_factory=list)
    output_artifacts: list[str] = Field(default_factory=list)

    @field_validator("name", "agent_role", "function")
    @classmethod
    def text_fields_not_empty(cls, value: str) -> str:
        return _non_empty(value, "workflow step text field")


class NatWorkflowGraph(BaseModel):
    """Minimal workflow graph shape compatible with NAT-style YAML sections."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["model_profiles", "sequential", "loop"] = "sequential"
    steps: list[NatWorkflowStep] = Field(default_factory=list)


class NatWorkflowConfig(BaseModel):
    """Validated optional NAT workflow config.

    The config shape is intentionally narrow and local-testable. Live NAT API
    calls are delegated to later runtime glue and remain optional.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    name: str
    phase: int = 4
    purpose: NatWorkflowPurpose
    mode: NatMode = "auto"
    llms: dict[str, NatModelProfile] = Field(default_factory=dict)
    functions: dict[str, NatFunctionConfig] = Field(default_factory=dict)
    workflow: NatWorkflowGraph
    input_artifacts: list[str] = Field(default_factory=list)
    output_artifacts: list[str] = Field(default_factory=list)
    trace_dir: Path = Path("nat/traces")
    telemetry_mode: NatTelemetryMode = "metadata_only"
    fallback: NatFallbackMode = "local"
    general: dict[str, Any] = Field(default_factory=dict)
    eval: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def name_not_empty(cls, value: str) -> str:
        return _non_empty(value, "name")

    @field_validator("trace_dir")
    @classmethod
    def trace_dir_relative(cls, value: Path) -> Path:
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("trace_dir must be a relative path without traversal")
        return value

    @model_validator(mode="after")
    def workflow_references_are_valid(self) -> NatWorkflowConfig:
        if self.phase != 4:
            raise ValueError("Phase 4 NAT configs must declare phase: 4")
        if self.mode == "auto" and self.fallback != "local":
            raise ValueError("mode auto requires fallback: local")
        if self.purpose == "base_models":
            if self.workflow.steps:
                raise ValueError("base_models config must not declare workflow steps")
            return self
        if not self.functions:
            raise ValueError("workflow configs must declare at least one function")
        if not self.workflow.steps:
            raise ValueError("workflow configs must declare at least one workflow step")
        for step in self.workflow.steps:
            if step.function not in self.functions:
                raise ValueError(f"workflow step references unknown function: {step.function}")
            if step.llm is not None and step.llm not in self.llms:
                raise ValueError(f"workflow step references unknown llm: {step.llm}")
        if not self.input_artifacts:
            raise ValueError("workflow configs must declare input_artifacts")
        if "nat_trace" not in self.output_artifacts:
            raise ValueError("workflow output_artifacts must include nat_trace")
        return self


def load_nat_workflow_config(path: Path) -> NatWorkflowConfig:
    """Read and validate a NAT workflow YAML file."""
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"NAT workflow config must be a YAML mapping: {path}")
    return NatWorkflowConfig.model_validate(raw)


def validate_nat_permissions(
    config: NatWorkflowConfig,
    required_permissions: Iterable[NatPermission],
) -> None:
    """Fail if the workflow does not grant every required permission."""
    granted: set[NatPermission] = set()
    for function_config in config.functions.values():
        granted.update(function_config.permissions)
    missing = sorted(set(required_permissions) - granted)
    if missing:
        raise ValueError(f"NAT workflow is missing required permission(s): {missing}")


def read_redacted_artifacts(
    store: DiscoveryArtifactStore,
    artifact_paths: Sequence[str | Path],
    *,
    hidden_seed_ids: Iterable[int],
    max_chars: int = 1200,
) -> list[dict[str, Any]]:
    """Read artifact previews with hidden promotion seed/path redaction."""
    summaries: list[dict[str, Any]] = []
    seed_tokens = [str(seed_id) for seed_id in hidden_seed_ids]
    for artifact_path in artifact_paths:
        path = store.path_for(artifact_path)
        text = path.read_text(encoding="utf-8")
        redacted_artifact_id = _redact_hidden_text(str(artifact_path), seed_tokens)
        redacted_path = _redact_hidden_text(str(path), seed_tokens)
        redacted_text = _redact_hidden_text(text, seed_tokens)
        summaries.append(
            {
                "artifact_id": redacted_artifact_id,
                "path": redacted_path,
                "redacted": (
                    redacted_artifact_id != str(artifact_path)
                    or redacted_path != str(path)
                    or redacted_text != text
                ),
                "content_preview": redacted_text[:max_chars],
            }
        )
    return summaries


def create_nat_trace_record(
    config: NatWorkflowConfig,
    *,
    workflow_config_path: Path,
    agent_role: str,
    input_artifact_ids: Sequence[str],
    output_artifact_ids: Sequence[str] = (),
    proposed_command_or_task: str,
    status: NatTraceStatus,
    timestamp: str | None = None,
    model_profile: str | None = None,
    endpoint_class: NatEndpointClass | None = None,
    permissions: Sequence[str] | None = None,
    prompt_hash: str | None = None,
    response_hash: str | None = None,
    redaction_status: NatRedactionStatus = "passed",
    fallback_reason: str | None = None,
    telemetry: Mapping[str, Any] | None = None,
) -> NatTraceRecord:
    """Build a schema-validated NAT trace record from explicit inputs."""
    created_at = timestamp or datetime.now(UTC).isoformat()
    selected_model = model_profile or _first_model_name(config)
    selected_endpoint = endpoint_class or _first_endpoint_class(config)
    selected_permissions = list(permissions or _all_permissions(config))
    hash_payload = {
        "agent_role": agent_role,
        "input_artifact_ids": list(input_artifact_ids),
        "output_artifact_ids": list(output_artifact_ids),
        "proposed_command_or_task": proposed_command_or_task,
        "status": status,
    }
    stable_trace_id = (
        f"nat_trace_{_compact_timestamp(created_at)}_{_stable_hash(hash_payload)[:12]}"
    )
    return NatTraceRecord(
        trace_id=stable_trace_id,
        agent_role=agent_role,
        model_profile=selected_model,
        endpoint_class=selected_endpoint,
        workflow_config_path=str(workflow_config_path),
        input_artifact_ids=list(input_artifact_ids),
        output_artifact_ids=list(output_artifact_ids),
        proposed_command_or_task=proposed_command_or_task,
        permissions=selected_permissions,
        status=status,
        timestamp=created_at,
        prompt_hash=prompt_hash or _stable_hash({"prompt": hash_payload}),
        response_hash=response_hash or _stable_hash({"response": hash_payload}),
        redaction_status=redaction_status,
        fallback_reason=fallback_reason,
        telemetry=dict(telemetry or {}),
    )


def write_nat_trace_record(
    store: DiscoveryArtifactStore,
    config: NatWorkflowConfig,
    record: NatTraceRecord,
    *,
    hidden_seed_ids: Iterable[int] = (),
) -> Path:
    """Append one NAT trace record to the run-local trace log."""
    return append_jsonl_artifact(
        store.path_for(nat_trace_log_path(config)),
        record,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )


def nat_trace_log_path(config: NatWorkflowConfig) -> Path:
    """Return the store-relative JSONL trace log path for a workflow config."""
    return config.trace_dir / f"{config.name}.jsonl"


def _first_model_name(config: NatWorkflowConfig) -> str | None:
    if not config.llms:
        return None
    first_key = sorted(config.llms)[0]
    return config.llms[first_key].model_name


def _first_endpoint_class(config: NatWorkflowConfig) -> NatEndpointClass:
    if not config.llms:
        return "disabled"
    first_key = sorted(config.llms)[0]
    return config.llms[first_key].endpoint_class


def _all_permissions(config: NatWorkflowConfig) -> list[str]:
    granted: set[str] = set()
    for function_config in config.functions.values():
        granted.update(function_config.permissions)
    if not granted:
        granted.update({"read_artifacts", "write_trace"})
    return sorted(granted)


def _stable_hash(payload: Mapping[str, Any]) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _compact_timestamp(value: str) -> str:
    return value.replace("-", "").replace(":", "").replace(".", "").replace("+", "Z")


def _redact_hidden_text(value: str, seed_tokens: Sequence[str]) -> str:
    redacted = value
    for token in seed_tokens:
        redacted = redacted.replace(token, _REDACTED_SEED)
    redacted = redacted.replace("hidden_promotion", _REDACTED_PATH)
    redacted = redacted.replace("hidden_stress", _REDACTED_PATH)
    return redacted


def _non_empty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    return cleaned


__all__ = [
    "NatFallbackMode",
    "NatFunctionConfig",
    "NatMode",
    "NatModelProfile",
    "NatPermission",
    "NatTelemetryMode",
    "NatWorkflowConfig",
    "NatWorkflowGraph",
    "NatWorkflowPurpose",
    "NatWorkflowStep",
    "create_nat_trace_record",
    "load_nat_workflow_config",
    "nat_trace_log_path",
    "read_redacted_artifacts",
    "validate_nat_permissions",
    "write_nat_trace_record",
]
