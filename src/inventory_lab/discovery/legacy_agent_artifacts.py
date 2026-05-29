"""Historical NAT/OpenCode artifact readers.

These helpers are for compatibility tests and migration diagnostics only. They
must not be imported by normal production command execution; live candidate
workspace contract authority lives in ``candidate_workspace_contract.py``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .constants import RUNTIME_NEUTRAL_CODING_PROFILE
from .models import (
    CandidateHarnessManifest,
    CandidateHarnessRunRecord,
    CandidateImplementationProvenance,
    CandidateWorkspaceOutputSummary,
)

LEGACY_OPENCODE_PROVENANCE_ALIASES = {
    "opencode_job_manifest_path": "candidate_harness_manifest_path",
    "opencode_run_record_path": "candidate_harness_run_record_path",
    "output_summary_path": "candidate_workspace_output_summary_path",
}


class NatTraceRecord(BaseModel):
    """Historical trace/audit record for one legacy orchestration action."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    trace_id: str
    agent_role: str
    model_profile: str | None = None
    endpoint_class: str
    workflow_config_path: str
    function_name: str
    input_artifact_ids: list[str]
    output_artifact_ids: list[str] = Field(default_factory=list)
    proposed_command_or_task: str
    permissions: list[str]
    status: str
    timestamp: str
    prompt_hash: str
    response_hash: str
    redaction_status: str
    telemetry: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def required_trace_fields_are_valid(self) -> NatTraceRecord:
        for value in (
            self.trace_id,
            self.agent_role,
            self.workflow_config_path,
            self.function_name,
            self.proposed_command_or_task,
            self.timestamp,
            self.prompt_hash,
            self.response_hash,
        ):
            if not value.strip():
                raise ValueError("historical trace text fields must not be empty")
        if not self.input_artifact_ids:
            raise ValueError("input_artifact_ids must not be empty")
        if not self.permissions:
            raise ValueError("permissions must not be empty")
        return self


def normalize_legacy_candidate_implementation_provenance(
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Map historical OpenCode provenance keys to candidate-harness keys."""
    normalized = dict(payload)
    for legacy_field, current_field in LEGACY_OPENCODE_PROVENANCE_ALIASES.items():
        if legacy_field not in normalized:
            continue
        normalized.setdefault(current_field, normalized[legacy_field])
        normalized.pop(legacy_field)
    return normalized


def read_legacy_candidate_implementation_provenance(
    path: Path | str,
) -> CandidateImplementationProvenance:
    """Read a historical candidate implementation provenance JSON artifact."""
    payload = _read_json_mapping(Path(path))
    return CandidateImplementationProvenance.model_validate(
        normalize_legacy_candidate_implementation_provenance(payload)
    )


def read_legacy_nat_trace_records(path: Path | str) -> list[NatTraceRecord]:
    """Read historical NAT trace records from a JSON or JSONL artifact."""
    return [NatTraceRecord.model_validate(item) for item in _read_record_sequence(Path(path))]


def read_legacy_opencode_job_manifest(path: Path | str) -> CandidateHarnessManifest:
    """Read a historical OpenCode job manifest JSON artifact."""
    return CandidateHarnessManifest.model_validate(
        _normalize_legacy_candidate_harness_artifact(_read_json_mapping(Path(path)))
    )


def read_legacy_opencode_run_record(path: Path | str) -> CandidateHarnessRunRecord:
    """Read a historical OpenCode run record JSON artifact."""
    return CandidateHarnessRunRecord.model_validate(
        _normalize_legacy_candidate_harness_artifact(_read_json_mapping(Path(path)))
    )


def read_legacy_candidate_workspace_output_summary(
    path: Path | str,
) -> CandidateWorkspaceOutputSummary:
    """Read a historical accepted workspace output summary JSON artifact."""
    return CandidateWorkspaceOutputSummary.model_validate(
        _normalize_legacy_candidate_harness_artifact(_read_json_mapping(Path(path)))
    )


def _normalize_legacy_candidate_harness_artifact(payload: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(payload)
    if normalized.get("candidate_harness_runtime") == "opencode_legacy":
        normalized["candidate_harness_runtime"] = "legacy_agent"
    normalized.setdefault("candidate_harness_runtime", "legacy_agent")
    normalized["coding_agent_profile"] = RUNTIME_NEUTRAL_CODING_PROFILE
    if "opencode_session_output_required" in normalized:
        normalized["candidate_session_output_required"] = normalized.pop(
            "opencode_session_output_required"
        )
    if "opencode_session_output_reference" in normalized:
        normalized["candidate_session_output_reference"] = normalized.pop(
            "opencode_session_output_reference"
        )
    if "opencode_session_output_hash" in normalized:
        normalized["candidate_session_output_hash"] = normalized.pop(
            "opencode_session_output_hash"
        )
    output_summary = normalized.get("output_summary")
    if isinstance(output_summary, Mapping):
        normalized["output_summary"] = _normalize_legacy_candidate_harness_artifact(
            output_summary
        )
    return normalized


def _read_record_sequence(path: Path) -> list[Mapping[str, Any]]:
    if path.suffix == ".jsonl":
        return list(_read_jsonl_mappings(path))
    payload = path.read_text(encoding="utf-8")
    parsed = json.loads(payload)
    if isinstance(parsed, list):
        return [_assert_mapping(item, path) for item in parsed]
    return [_assert_mapping(parsed, path)]


def _read_jsonl_mappings(path: Path) -> Iterable[Mapping[str, Any]]:
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parsed = json.loads(line)
        if not isinstance(parsed, dict):
            raise ValueError(f"{path}:{line_number} must contain a JSON object")
        yield parsed


def _read_json_mapping(path: Path) -> Mapping[str, Any]:
    parsed = json.loads(path.read_text(encoding="utf-8"))
    return _assert_mapping(parsed, path)


def _assert_mapping(value: Any, path: Path) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


__all__ = [
    "LEGACY_OPENCODE_PROVENANCE_ALIASES",
    "NatTraceRecord",
    "normalize_legacy_candidate_implementation_provenance",
    "read_legacy_candidate_implementation_provenance",
    "read_legacy_candidate_workspace_output_summary",
    "read_legacy_nat_trace_records",
    "read_legacy_opencode_job_manifest",
    "read_legacy_opencode_run_record",
]
