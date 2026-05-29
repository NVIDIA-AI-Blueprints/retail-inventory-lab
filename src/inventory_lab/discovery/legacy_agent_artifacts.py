"""Historical NAT/OpenCode artifact readers.

These helpers are for compatibility tests and migration diagnostics only. They
must not be imported by normal production command execution; live candidate
workspace contract authority lives in ``candidate_workspace_contract.py``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .models import (
    CandidateImplementationProvenance,
    CandidateWorkspaceOutputSummary,
    NatTraceRecord,
    OpenCodeJobManifest,
    OpenCodeRunRecord,
)

LEGACY_OPENCODE_PROVENANCE_ALIASES = {
    "opencode_job_manifest_path": "candidate_harness_manifest_path",
    "opencode_run_record_path": "candidate_harness_run_record_path",
    "output_summary_path": "candidate_workspace_output_summary_path",
}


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


def read_legacy_opencode_job_manifest(path: Path | str) -> OpenCodeJobManifest:
    """Read a historical OpenCode job manifest JSON artifact."""
    return OpenCodeJobManifest.model_validate(_read_json_mapping(Path(path)))


def read_legacy_opencode_run_record(path: Path | str) -> OpenCodeRunRecord:
    """Read a historical OpenCode run record JSON artifact."""
    return OpenCodeRunRecord.model_validate(_read_json_mapping(Path(path)))


def read_legacy_candidate_workspace_output_summary(
    path: Path | str,
) -> CandidateWorkspaceOutputSummary:
    """Read a historical accepted workspace output summary JSON artifact."""
    return CandidateWorkspaceOutputSummary.model_validate(_read_json_mapping(Path(path)))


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
    "normalize_legacy_candidate_implementation_provenance",
    "read_legacy_candidate_implementation_provenance",
    "read_legacy_candidate_workspace_output_summary",
    "read_legacy_nat_trace_records",
    "read_legacy_opencode_job_manifest",
    "read_legacy_opencode_run_record",
]
