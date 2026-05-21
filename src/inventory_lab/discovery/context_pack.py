"""Bounded context-pack builder for NAT planning.

Context packs are the planning boundary between append-only discovery archives
and agent working context. They cite full artifacts by hash for audit, but NAT
planning reads the compact pack rather than raw idea or candidate archives.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from inventory_lab.config.discovery import DiscoveryContextBudgetConfig

from .artifacts import DiscoveryArtifactStore, assert_no_hidden_seed_leaks
from .evidence_memory import CandidateEvidencePackBuildResult
from .ideas import IdeaCatalogSelection
from .models import (
    DiscoveryCandidateEvidenceRef,
    DiscoveryConsumerContract,
    DiscoveryContextBudgetReport,
    DiscoveryContextPack,
    DiscoveryIdeaCatalogEntry,
    DiscoveryRedactionAudit,
    DiscoverySourceArtifactRef,
)
from .seed_visibility import find_seed_id_leaks

_CONTEXT_PACK_ARTIFACT_ID = Path("context") / "context_pack.json"
_HIDDEN_PATH_MARKERS = ("hidden_promotion", "hidden_stress")


@dataclass(frozen=True)
class DiscoveryContextPackBuildResult:
    """Persisted context pack plus audit metadata for planning."""

    context_pack: DiscoveryContextPack
    context_pack_path: Path
    context_pack_artifact_id: str
    budget_report: dict[str, Any]


def build_and_write_context_pack(
    *,
    run_dir: Path,
    idea_selection: IdeaCatalogSelection,
    candidate_evidence: CandidateEvidencePackBuildResult,
    idea_budget: DiscoveryContextBudgetConfig,
    candidate_evidence_budget: DiscoveryContextBudgetConfig,
    hidden_seed_ids: Iterable[int] = (),
    created_at: str | None = None,
) -> DiscoveryContextPackBuildResult:
    """Build and persist the single NAT planning context pack."""
    hidden = tuple(hidden_seed_ids)
    store = DiscoveryArtifactStore(run_dir)
    idea_entries = _idea_catalog_entries(idea_selection)
    candidate_refs = _candidate_evidence_refs(candidate_evidence)
    source_refs = _source_artifact_refs(
        run_dir=run_dir,
        idea_selection=idea_selection,
        candidate_evidence=candidate_evidence,
    )
    scanned_paths = sorted({ref.path for ref in source_refs})
    payload: dict[str, Any] = {
        "schema_version": 1,
        "context_pack_id": "pending",
        "context_pack_hash": "pending",
        "created_at": created_at or datetime.now(UTC).isoformat(),
        "hash_basis": "canonical_json",
        "source_artifact_refs": [ref.model_dump(mode="json") for ref in source_refs],
        "idea_catalog": [entry.model_dump(mode="json") for entry in idea_entries],
        "candidate_evidence": [ref.model_dump(mode="json") for ref in candidate_refs],
        "budget_report": {
            "idea_catalog": DiscoveryContextBudgetReport.model_validate(
                idea_selection.budget_report
            ).model_dump(mode="json"),
            "candidate_evidence": _candidate_evidence_budget_report(
                candidate_refs,
                raw_source_count=len(candidate_evidence.evidence_pack.sections),
                budget=candidate_evidence_budget,
            ).model_dump(mode="json"),
        },
        "redaction_audit": DiscoveryRedactionAudit(
            scanned_artifact_paths=scanned_paths,
        ).model_dump(mode="json"),
        "consumer_contract": DiscoveryConsumerContract(
            allowed_consumers=[
                "discover-plan-candidates",
                "discover-run-resume-planning",
            ],
            fail_closed_requirements=[
                "missing_context_pack",
                "context_pack_hash_mismatch",
                "failed_redaction_audit",
                "budget_report_gap",
                "selector_id_outside_context_pack",
                "live_index_path_or_hash_mismatch",
            ],
            required_downstream_citation_fields=["context_pack_hash"],
        ).model_dump(mode="json"),
    }
    payload["context_pack_id"] = f"context_pack_{_stable_hash(_pack_id_payload(payload))[:12]}"
    payload = _finalize_context_pack_budget_and_hash(
        payload,
        idea_budget=idea_budget,
        candidate_evidence_budget=candidate_evidence_budget,
        idea_omitted_count=int(idea_selection.budget_report.get("omitted_count", 0)),
        candidate_omitted_count=max(
            0,
            len(candidate_evidence.evidence_pack.sections) - len(candidate_refs),
        ),
    )
    _assert_no_hidden_path_markers(payload)
    assert_no_hidden_seed_leaks(
        payload,
        hidden_seed_ids=hidden,
        artifact_name=_CONTEXT_PACK_ARTIFACT_ID.name,
    )
    pack = DiscoveryContextPack.model_validate(payload)
    path = store.write_json(
        _CONTEXT_PACK_ARTIFACT_ID,
        pack,
        hidden_seed_ids=hidden,
        scan_for_seed_leaks=True,
    )
    return DiscoveryContextPackBuildResult(
        context_pack=pack,
        context_pack_path=path,
        context_pack_artifact_id=_CONTEXT_PACK_ARTIFACT_ID.as_posix(),
        budget_report={
            name: report.model_dump(mode="json")
            for name, report in pack.budget_report.items()
        },
    )


def _idea_catalog_entries(
    idea_selection: IdeaCatalogSelection,
) -> list[DiscoveryIdeaCatalogEntry]:
    return [
        DiscoveryIdeaCatalogEntry(
            idea_id=entry.idea_id,
            lifecycle_status=entry.lifecycle_status,
            catalog_visibility=entry.catalog_visibility,
            inclusion_reason=entry.inclusion_reason,
            omitted_count=0,
            full_record_hash=entry.full_record_hash,
            full_record_path=entry.relative_path.as_posix(),
            compact_summary_hash=entry.compact_summary_hash,
        )
        for entry in idea_selection.entries
    ]


def _candidate_evidence_refs(
    candidate_evidence: CandidateEvidencePackBuildResult,
) -> list[DiscoveryCandidateEvidenceRef]:
    refs: list[DiscoveryCandidateEvidenceRef] = []
    pack = candidate_evidence.evidence_pack
    for section in pack.sections:
        if not section.source_score_hashes and not section.source_record_hashes:
            continue
        refs.append(
            DiscoveryCandidateEvidenceRef(
                evidence_pack_id=pack.evidence_pack_id,
                evidence_pack_hash=pack.evidence_pack_hash,
                section_id=section.section_id,
                section_type=section.section_type,
                inclusion_reason=section.inclusion_reason,
                omitted_count_summary={section.section_id: section.omitted_count},
                source_score_hashes=dict(section.source_score_hashes),
                source_record_hashes=dict(section.source_record_hashes),
            )
        )
    return refs


def _source_artifact_refs(
    *,
    run_dir: Path,
    idea_selection: IdeaCatalogSelection,
    candidate_evidence: CandidateEvidencePackBuildResult,
) -> list[DiscoverySourceArtifactRef]:
    refs: dict[str, DiscoverySourceArtifactRef] = {}
    index_ref = _source_ref_for_path(
        run_dir,
        Path("ideas") / "index.jsonl",
        kind="idea_index",
        candidate_visible=False,
    )
    refs[index_ref.path] = index_ref
    evidence_ref = _source_ref_for_path(
        run_dir,
        Path(candidate_evidence.evidence_pack_artifact_id),
        kind="candidate_evidence_pack",
        candidate_visible=True,
    )
    refs[evidence_ref.path] = evidence_ref
    for entry in idea_selection.entries:
        ref = _source_ref_for_path(
            run_dir,
            entry.relative_path,
            kind="idea_record",
            candidate_visible=True,
            hash_value=entry.full_record_hash,
        )
        refs[ref.path] = ref
    return [refs[key] for key in sorted(refs)]


def _source_ref_for_path(
    run_dir: Path,
    relative_path: Path,
    *,
    kind: str,
    candidate_visible: bool,
    hash_value: str | None = None,
) -> DiscoverySourceArtifactRef:
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"context-pack source path must be run-relative: {relative_path}")
    path = run_dir / relative_path
    if not path.exists():
        raise ValueError(f"context-pack source artifact is missing: {relative_path}")
    digest = hash_value or hashlib.sha256(path.read_bytes()).hexdigest()
    return DiscoverySourceArtifactRef(
        artifact_id=relative_path.as_posix(),
        path=relative_path.as_posix(),
        kind=kind,
        hash=digest,
        candidate_visible=candidate_visible,
        hash_basis="persisted_bytes",
    )


def _candidate_evidence_budget_report(
    refs: list[DiscoveryCandidateEvidenceRef],
    *,
    raw_source_count: int,
    budget: DiscoveryContextBudgetConfig,
) -> DiscoveryContextBudgetReport:
    chars, byte_count = _json_size([ref.model_dump(mode="json") for ref in refs])
    truncation_reason = None
    if len(refs) < raw_source_count:
        truncation_reason = "empty_sections_omitted"
    if chars > budget.max_total_chars:
        truncation_reason = _append_reason(truncation_reason, "max_total_chars")
    if budget.max_bytes is not None and byte_count > budget.max_bytes:
        truncation_reason = _append_reason(truncation_reason, "max_bytes")
    return DiscoveryContextBudgetReport(
        max_items=budget.max_items,
        max_chars_per_item=budget.max_chars_per_item,
        max_total_chars=budget.max_total_chars,
        max_bytes=budget.max_bytes,
        raw_source_count=raw_source_count,
        included_count=len(refs),
        omitted_count=max(0, raw_source_count - len(refs)),
        emitted_chars=chars,
        emitted_bytes=byte_count,
        truncation_reason=truncation_reason,
        inclusion_reason="canonical_candidate_evidence_pack_sections",
    )


def _finalize_context_pack_budget_and_hash(
    payload: dict[str, Any],
    *,
    idea_budget: DiscoveryContextBudgetConfig,
    candidate_evidence_budget: DiscoveryContextBudgetConfig,
    idea_omitted_count: int,
    candidate_omitted_count: int,
) -> dict[str, Any]:
    max_bytes = (
        None
        if idea_budget.max_bytes is None or candidate_evidence_budget.max_bytes is None
        else idea_budget.max_bytes + candidate_evidence_budget.max_bytes
    )
    for _ in range(3):
        chars, byte_count = _json_size(payload)
        truncation_reason = None
        max_total_chars = idea_budget.max_total_chars + candidate_evidence_budget.max_total_chars
        if chars > max_total_chars:
            truncation_reason = "max_total_chars"
        if max_bytes is not None and byte_count > max_bytes:
            truncation_reason = _append_reason(truncation_reason, "max_bytes")
        included_source_count = len(payload["source_artifact_refs"])
        omitted_source_count = idea_omitted_count + candidate_omitted_count
        payload["budget_report"]["context_pack"] = DiscoveryContextBudgetReport(
            max_items=idea_budget.max_items + candidate_evidence_budget.max_items,
            max_chars_per_item=max(
                idea_budget.max_chars_per_item,
                candidate_evidence_budget.max_chars_per_item,
            ),
            max_total_chars=max_total_chars,
            max_bytes=max_bytes,
            raw_source_count=included_source_count + omitted_source_count,
            included_count=included_source_count,
            omitted_count=omitted_source_count,
            emitted_chars=chars,
            emitted_bytes=byte_count,
            truncation_reason=truncation_reason,
            inclusion_reason="bounded_discovery_context_pack",
        ).model_dump(mode="json")
        payload["context_pack_hash"] = _stable_hash(_hash_payload(payload, "context_pack_hash"))
    return payload


def _pack_id_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_artifact_refs": payload["source_artifact_refs"],
        "idea_catalog": payload["idea_catalog"],
        "candidate_evidence": payload["candidate_evidence"],
    }


def _hash_payload(payload: dict[str, Any], hash_field: str) -> dict[str, Any]:
    stable_payload = json.loads(json.dumps(payload, sort_keys=True))
    stable_payload[hash_field] = "pending"
    return stable_payload


def _stable_hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _json_size(payload: Any) -> tuple[int, int]:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return len(text), len(text.encode("utf-8"))


def _append_reason(current: str | None, reason: str) -> str:
    if current is None:
        return reason
    if reason in current.split(","):
        return current
    return f"{current},{reason}"


def _assert_no_hidden_path_markers(payload: dict[str, Any]) -> None:
    leaked = [
        marker
        for marker in _HIDDEN_PATH_MARKERS
        if any(marker in _without_redaction_tokens(value) for value in _string_values(payload))
    ]
    if leaked:
        raise ValueError(f"context pack would leak hidden path marker(s): {leaked}")


def _string_values(payload: Any) -> Iterable[str]:
    if isinstance(payload, dict):
        for value in payload.values():
            yield from _string_values(value)
    elif isinstance(payload, list):
        for value in payload:
            yield from _string_values(value)
    elif isinstance(payload, str):
        yield payload


def _without_redaction_tokens(value: str) -> str:
    return (
        value.replace("<hidden_promotion_seed>", "")
        .replace("[hidden_promotion_seed]", "")
        .replace("[REDACTED_HIDDEN_PATH]", "")
    )


def validate_context_pack_hash(pack: DiscoveryContextPack) -> None:
    """Fail closed if a loaded context pack does not match its canonical hash."""
    payload = pack.model_dump(mode="json")
    expected = _stable_hash(_hash_payload(payload, "context_pack_hash"))
    if pack.context_pack_hash != expected:
        raise ValueError("context_pack_hash mismatch")


def assert_context_pack_redacted(
    pack: DiscoveryContextPack,
    *,
    hidden_seed_ids: Iterable[int],
) -> None:
    """Fail closed if a context pack exposes hidden seed or stress details."""
    rendered = pack.model_dump(mode="json")
    leaked = find_seed_id_leaks(rendered, hidden_seed_ids)
    if leaked:
        raise ValueError(f"context pack would leak hidden promotion seed IDs: {leaked}")
    _assert_no_hidden_path_markers(rendered)


__all__ = [
    "DiscoveryContextPackBuildResult",
    "assert_context_pack_redacted",
    "build_and_write_context_pack",
    "validate_context_pack_hash",
]
