"""Bounded analysis-evidence memory for discovery analysis.

Analysis evidence packs are the analysis boundary between append-only discovery
archives and NAT working context. They summarize candidate attempts and prior
solution-memory records under explicit budgets; they do not score candidates,
run rollouts, select seeds, or alter simulator semantics.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from inventory_lab.config.discovery import DiscoveryContextBudgetConfig

from .artifacts import (
    ArtifactRef,
    DiscoveryArtifactRefError,
    DiscoveryArtifactStore,
    assert_no_hidden_seed_leaks,
    load_json_object_artifact_ref,
    normalize_artifact_ref,
)
from .models import (
    DiscoveryConsumerContract,
    DiscoveryContextBudgetReport,
    DiscoveryEvidencePack,
    DiscoveryEvidenceSection,
    DiscoveryRedactionAudit,
    DiscoverySourceArtifactRef,
    SolutionDatabaseRecord,
)
from .seed_visibility import find_seed_id_leaks
from .solution_db import load_solution_database

_ANALYSIS_EVIDENCE_ARTIFACT_ID = Path("analysis_evidence") / "analysis_evidence_pack.json"
_HIDDEN_PATH_MARKERS = ("hidden_promotion", "hidden_stress")
_HIDDEN_SEED_TOKEN = "[hidden_promotion_seed]"
_HIDDEN_PATH_TOKEN = "[REDACTED_HIDDEN_PATH]"
_KPI_METRIC_KEYS = (
    "fill_rate",
    "service_level",
    "lost_sales",
    "inventory_turns",
    "working_capital",
    "var_95",
    "cvar_95",
)
_ARTIFACT_KIND_KEYS = {
    "score": "score",
    "candidate_record": "candidate_record",
    "review_record": "review_record",
    "evaluation_gate_result": "evaluation_gate_result",
    "evaluation_diagnosis": "evaluation_diagnosis",
    "manifest": "evaluation_manifest",
    "analysis_report": "analysis_report",
    "analysis_markdown": "analysis_markdown",
    "champion_review": "champion_review",
}


@dataclass(frozen=True)
class AnalysisEvidencePackBuildResult:
    """Persisted analysis-evidence pack plus budget metadata."""

    evidence_pack: DiscoveryEvidencePack
    evidence_pack_path: Path
    evidence_pack_artifact_id: str
    budget_report: dict[str, Any]


@dataclass(frozen=True)
class _AnalysisCandidateItem:
    node: Any
    score_payload: dict[str, Any] | None
    record_payload: dict[str, Any] | None
    artifact_refs: tuple[ArtifactRef, ...]
    score_hash: str | None
    record_hash: str | None

    @property
    def node_id(self) -> str:
        return str(getattr(self.node, "node_id", "unknown_candidate"))

    @property
    def sequence(self) -> int:
        value = getattr(self.node, "sequence", 0)
        return int(value) if isinstance(value, int | float) else 0

    @property
    def status(self) -> str:
        return str(getattr(self.node, "status", "unknown"))

    @property
    def primary_metric(self) -> float | None:
        if self.score_payload is not None:
            metric_name = str(self.score_payload.get("primary_metric", "mean_total_cost"))
            metrics = self.score_payload.get("metrics")
            if isinstance(metrics, dict) and isinstance(metrics.get(metric_name), int | float):
                return float(metrics[metric_name])
        value = getattr(self.node, "primary_metric", None)
        return float(value) if isinstance(value, int | float) else None

    @property
    def seed_split(self) -> str | None:
        if self.score_payload is not None and self.score_payload.get("seed_split") is not None:
            return str(self.score_payload["seed_split"])
        return None

    @property
    def failure_category(self) -> str | None:
        if self.score_payload is not None and self.score_payload.get("failure_category"):
            return str(self.score_payload["failure_category"])
        value = getattr(self.node, "failure_category", None)
        return str(value) if value is not None else None


class AnalysisEvidenceMemory:
    """Build bounded evidence packs for NAT analysis."""

    def __init__(
        self,
        *,
        analysis_findings_budget: DiscoveryContextBudgetConfig,
        recent_attempts_budget: DiscoveryContextBudgetConfig,
    ) -> None:
        self.analysis_findings_budget = analysis_findings_budget
        self.recent_attempts_budget = recent_attempts_budget

    def build_and_write(
        self,
        *,
        run_dir: Path,
        nodes: Sequence[Any],
        hidden_seed_ids: Iterable[int] = (),
        created_at: str | None = None,
    ) -> AnalysisEvidencePackBuildResult:
        """Build and persist a bounded analysis-evidence pack."""
        run_dir = Path(run_dir)
        hidden = tuple(hidden_seed_ids)
        store = DiscoveryArtifactStore(run_dir)
        items = [
            item
            for node in nodes
            if (item := self._load_item(run_dir=run_dir, node=node)) is not None
        ]
        solution_records = load_solution_database(run_dir)
        sections, section_reports, included_candidate_ids = self._build_sections(
            items,
            solution_records=solution_records,
        )
        source_refs = self._source_refs(
            run_dir=run_dir,
            items=[item for item in items if item.node_id in included_candidate_ids],
            include_solution_database=bool(solution_records),
            hidden_seed_ids=hidden,
        )
        created = created_at or datetime.now(UTC).isoformat()
        payload: dict[str, Any] = {
            "schema_version": 1,
            "evidence_pack_id": "pending",
            "evidence_pack_hash": "pending",
            "created_at": created,
            "hash_basis": "canonical_json",
            "source_artifact_refs": [ref.model_dump(mode="json") for ref in source_refs],
            "sections": [section.model_dump(mode="json") for section in sections],
            "budget_report": {
                name: report.model_dump(mode="json") for name, report in section_reports.items()
            },
            "redaction_audit": DiscoveryRedactionAudit(
                scanned_artifact_paths=sorted({ref.path for ref in source_refs}),
            ).model_dump(mode="json"),
            "consumer_contract": DiscoveryConsumerContract(
                allowed_consumers=["discover-analyze"],
                fail_closed_requirements=[
                    "missing_analysis_evidence_pack",
                    "analysis_evidence_pack_hash_mismatch",
                    "failed_redaction_audit",
                    "budget_report_gap",
                    "raw_history_artifacts_as_nat_input",
                ],
                required_downstream_citation_fields=["evidence_pack_hash"],
            ).model_dump(mode="json"),
        }
        payload = _redact_hidden_details(payload, hidden)
        pack_id_hash = _stable_hash(_pack_id_payload(payload))[:12]
        payload["evidence_pack_id"] = f"analysis_evidence_{pack_id_hash}"
        payload = self._finalize_pack_budget_and_hash(
            payload,
            raw_source_count=len(items) + len(solution_records),
            included_count=_pack_included_count(payload),
        )
        payload = self._trim_to_pack_budget(
            payload,
            raw_source_count=len(items) + len(solution_records),
        )
        _assert_no_hidden_path_markers(payload)
        assert_no_hidden_seed_leaks(
            payload,
            hidden_seed_ids=hidden,
            artifact_name=_ANALYSIS_EVIDENCE_ARTIFACT_ID.name,
        )
        pack = DiscoveryEvidencePack.model_validate(payload)
        path = store.write_json(
            _ANALYSIS_EVIDENCE_ARTIFACT_ID,
            pack,
            hidden_seed_ids=hidden,
            scan_for_seed_leaks=True,
        )
        return AnalysisEvidencePackBuildResult(
            evidence_pack=pack,
            evidence_pack_path=path,
            evidence_pack_artifact_id=_ANALYSIS_EVIDENCE_ARTIFACT_ID.as_posix(),
            budget_report={
                name: report.model_dump(mode="json")
                for name, report in pack.budget_report.items()
            },
        )

    def _load_item(self, *, run_dir: Path, node: Any) -> _AnalysisCandidateItem | None:
        if getattr(node, "score_path", None) is None:
            return None
        score_payload, score_ref = load_json_object_artifact_ref(
            run_dir,
            getattr(node, "score_path", None),
            kind="score",
            candidate_visible=True,
            forbidden_path_markers=_HIDDEN_PATH_MARKERS,
        )
        seed_split = str(score_payload.get("seed_split")) if score_payload else None
        if not seed_split or seed_split == "None":
            raise ValueError(
                "analysis evidence score artifact missing required seed_split: "
                f"node_id={getattr(node, 'node_id', 'unknown_candidate')!r}"
            )
        candidate_visible = _seed_split_visible(score_payload)
        score_ref = replace(score_ref, candidate_visible=candidate_visible)
        record_payload, record_ref = load_json_object_artifact_ref(
            run_dir,
            getattr(node, "candidate_record_path", None),
            kind="candidate_record",
            candidate_visible=candidate_visible,
            forbidden_path_markers=_HIDDEN_PATH_MARKERS,
        )
        record_ref = replace(record_ref, candidate_visible=candidate_visible)
        refs = self._artifact_refs_for_node(
            run_dir=run_dir,
            node=node,
            score_payload=score_payload,
            record_payload=record_payload,
            initial_refs=(score_ref, record_ref),
        )
        return _AnalysisCandidateItem(
            node=node,
            score_payload=score_payload,
            record_payload=record_payload,
            artifact_refs=tuple(refs),
            score_hash=score_ref.hash,
            record_hash=record_ref.hash,
        )

    def _artifact_refs_for_node(
        self,
        *,
        run_dir: Path,
        node: Any,
        score_payload: dict[str, Any] | None,
        record_payload: dict[str, Any] | None,
        initial_refs: Sequence[ArtifactRef],
    ) -> list[ArtifactRef]:
        raw_paths: list[tuple[str, str, bool]] = []
        candidate_ref = str(getattr(node, "candidate_ref", ""))
        if _looks_like_artifact_path(candidate_ref):
            raw_paths.append(
                (candidate_ref, "candidate_snapshot", _seed_split_visible(score_payload))
            )
        for payload in (score_payload, record_payload):
            artifact_paths = payload.get("artifacts") if isinstance(payload, dict) else None
            if not isinstance(artifact_paths, dict):
                artifact_paths = (
                    payload.get("artifact_paths") if isinstance(payload, dict) else None
                )
            if not isinstance(artifact_paths, dict):
                continue
            for key, value in artifact_paths.items():
                if key == "run_dir" or value is None:
                    continue
                kind = _ARTIFACT_KIND_KEYS.get(str(key), str(key))
                raw_paths.append((str(value), kind, _seed_split_visible(score_payload)))

        refs: dict[str, ArtifactRef] = {f"{ref.kind}:{ref.path}": ref for ref in initial_refs}
        for raw_path, kind, candidate_visible in raw_paths:
            ref = normalize_artifact_ref(
                run_dir,
                raw_path,
                kind=kind,
                candidate_visible=candidate_visible,
                forbidden_path_markers=_HIDDEN_PATH_MARKERS,
            )
            refs.setdefault(f"{ref.kind}:{ref.path}", ref)
        return sorted(refs.values(), key=lambda ref: (ref.path, ref.kind))

    def _source_refs(
        self,
        *,
        run_dir: Path,
        items: Sequence[_AnalysisCandidateItem],
        include_solution_database: bool,
        hidden_seed_ids: tuple[int, ...],
    ) -> list[DiscoverySourceArtifactRef]:
        refs: dict[str, ArtifactRef] = {}
        for path, kind in (
            ("candidate_store.json", "candidate_store"),
            ("run_summary.json", "run_summary"),
            ("experiment_tree.json", "experiment_tree"),
        ):
            ref = _optional_artifact_ref(run_dir, path, kind=kind, candidate_visible=False)
            if ref is not None:
                refs[f"{ref.kind}:{ref.path}"] = ref
        if include_solution_database:
            for path, kind in (
                ("solution_database.jsonl", "solution_database"),
                ("solution_database_index.json", "solution_database_index"),
            ):
                ref = _optional_artifact_ref(run_dir, path, kind=kind, candidate_visible=False)
                if ref is not None:
                    refs[f"{ref.kind}:{ref.path}"] = ref
        for item in items:
            for ref in item.artifact_refs:
                refs.setdefault(f"{ref.kind}:{ref.path}", ref)
        if not refs:
            raise ValueError("analysis evidence pack requires at least one source artifact")
        for ref in refs.values():
            _assert_source_artifact_is_redacted(
                run_dir / ref.path,
                hidden_seed_ids=hidden_seed_ids,
            )
        return [
            DiscoverySourceArtifactRef.model_validate(ref.to_source_ref_payload())
            for ref in sorted(refs.values(), key=lambda ref: (ref.path, ref.kind))
        ]

    def _build_sections(
        self,
        items: Sequence[_AnalysisCandidateItem],
        *,
        solution_records: Sequence[SolutionDatabaseRecord],
    ) -> tuple[list[DiscoveryEvidenceSection], dict[str, DiscoveryContextBudgetReport], set[str]]:
        sections: list[DiscoveryEvidenceSection] = []
        reports: dict[str, DiscoveryContextBudgetReport] = {}
        included_candidate_ids: set[str] = set()

        finding_entries, findings_report = _bounded_entries(
            sorted(solution_records, key=_solution_record_sort_key, reverse=True),
            budget=self.analysis_findings_budget,
            raw_source_count=len(solution_records),
            inclusion_reason="analysis_finding_selected",
            entry_builder=lambda record: _entry_for_solution_record(
                record,
                inclusion_reason="analysis_finding_selected",
            ),
        )
        included_candidate_ids.update(
            str(entry["candidate_id"]) for entry in finding_entries if entry.get("candidate_id")
        )
        sections.append(
            DiscoveryEvidenceSection(
                section_id="analysis_findings",
                section_type="analysis_findings",
                entries=finding_entries,
                inclusion_reason="analysis_finding_selected",
                omitted_count=findings_report.omitted_count,
                source_record_hashes={
                    str(entry["solution_record_id"]): str(entry["record_hash"])
                    for entry in finding_entries
                    if entry.get("solution_record_id") and entry.get("record_hash")
                },
            )
        )
        reports["analysis_findings"] = findings_report

        recent_entries, recent_report = _bounded_entries(
            sorted(items, key=lambda item: (-item.sequence, item.node_id)),
            budget=self.recent_attempts_budget,
            raw_source_count=len(items),
            inclusion_reason="recent_analysis_attempt",
            entry_builder=lambda item: _entry_for_candidate_item(
                item,
                inclusion_reason="recent_analysis_attempt",
            ),
        )
        included_candidate_ids.update(
            str(entry["candidate_id"]) for entry in recent_entries if entry.get("candidate_id")
        )
        sections.append(
            DiscoveryEvidenceSection(
                section_id="recent_attempts",
                section_type="recent_attempts",
                entries=recent_entries,
                inclusion_reason="recent_analysis_attempt",
                omitted_count=recent_report.omitted_count,
                source_score_hashes={
                    str(entry["source_score_path"]): str(entry["source_score_hash"])
                    for entry in recent_entries
                    if entry.get("source_score_path") and entry.get("source_score_hash")
                },
                source_record_hashes={
                    str(entry["source_record_path"]): str(entry["source_record_hash"])
                    for entry in recent_entries
                    if entry.get("source_record_path") and entry.get("source_record_hash")
                },
            )
        )
        reports["recent_attempts"] = recent_report
        return sections, reports, included_candidate_ids

    def _finalize_pack_budget_and_hash(
        self,
        payload: dict[str, Any],
        *,
        raw_source_count: int,
        included_count: int,
    ) -> dict[str, Any]:
        for _ in range(3):
            payload["budget_report"]["analysis_evidence_pack"] = self._pack_budget_report(
                payload,
                raw_source_count=raw_source_count,
                included_count=included_count,
                omitted_count=max(0, raw_source_count - included_count),
            ).model_dump(mode="json")
            payload["evidence_pack_hash"] = _stable_hash(
                _hash_payload(payload, "evidence_pack_hash")
            )
        return payload

    def _pack_budget_report(
        self,
        payload: dict[str, Any],
        *,
        raw_source_count: int,
        included_count: int,
        omitted_count: int,
    ) -> DiscoveryContextBudgetReport:
        chars, byte_count = _json_size(payload)
        max_total_chars = (
            self.analysis_findings_budget.max_total_chars
            + self.recent_attempts_budget.max_total_chars
        )
        max_bytes = (
            None
            if (
                self.analysis_findings_budget.max_bytes is None
                or self.recent_attempts_budget.max_bytes is None
            )
            else self.analysis_findings_budget.max_bytes + self.recent_attempts_budget.max_bytes
        )
        truncation_reason = None
        if included_count < raw_source_count:
            truncation_reason = "section_quotas"
        if chars > max_total_chars:
            truncation_reason = _append_reason(truncation_reason, "max_total_chars")
        if max_bytes is not None and byte_count > max_bytes:
            truncation_reason = _append_reason(truncation_reason, "max_bytes")
        return DiscoveryContextBudgetReport(
            max_items=(
                self.analysis_findings_budget.max_items
                + self.recent_attempts_budget.max_items
            ),
            max_chars_per_item=max(
                self.analysis_findings_budget.max_chars_per_item,
                self.recent_attempts_budget.max_chars_per_item,
            ),
            max_total_chars=max_total_chars,
            max_bytes=max_bytes,
            raw_source_count=raw_source_count,
            included_count=included_count,
            omitted_count=omitted_count,
            emitted_chars=chars,
            emitted_bytes=byte_count,
            truncation_reason=truncation_reason,
            inclusion_reason="bounded_analysis_evidence_pack",
        )

    def _trim_to_pack_budget(
        self,
        payload: dict[str, Any],
        *,
        raw_source_count: int,
    ) -> dict[str, Any]:
        while _pack_exceeds_budget(
            payload,
            self.analysis_findings_budget,
            self.recent_attempts_budget,
        ):
            sections = payload["sections"]
            removable = [
                section
                for section in reversed(sections)
                if isinstance(section.get("entries"), list) and section["entries"]
            ]
            if not removable:
                raise ValueError("analysis evidence pack overhead exceeds configured budget")
            section = removable[0]
            section["entries"].pop()
            section["omitted_count"] = int(section.get("omitted_count", 0)) + 1
            _refresh_section_hashes(section)
            _prune_source_refs_to_entries(payload)
            report = payload["budget_report"][section["section_id"]]
            report["included_count"] = len(section["entries"])
            report["omitted_count"] = int(report.get("omitted_count", 0)) + 1
            report["emitted_chars"] = sum(_json_size(entry)[0] for entry in section["entries"])
            report["emitted_bytes"] = sum(_json_size(entry)[1] for entry in section["entries"])
            reason = report.get("truncation_reason")
            report["truncation_reason"] = (
                f"{reason},pack_size"
                if reason and "pack_size" not in reason
                else "pack_size"
            )
            included_count = _pack_included_count(payload)
            payload = self._finalize_pack_budget_and_hash(
                payload,
                raw_source_count=raw_source_count,
                included_count=included_count,
            )
        return payload


def validate_analysis_evidence_pack_hash(pack: DiscoveryEvidencePack) -> None:
    """Fail closed if a loaded analysis evidence pack hash is inconsistent."""
    payload = pack.model_dump(mode="json")
    expected = _stable_hash(_hash_payload(payload, "evidence_pack_hash"))
    if pack.evidence_pack_hash != expected:
        raise ValueError("analysis evidence pack hash mismatch")


def assert_analysis_evidence_pack_redacted(
    pack: DiscoveryEvidencePack,
    *,
    hidden_seed_ids: Iterable[int],
) -> None:
    """Fail closed if an analysis evidence pack exposes hidden seed or stress details."""
    payload = pack.model_dump(mode="json")
    leaked = find_seed_id_leaks(payload, hidden_seed_ids)
    if leaked:
        raise ValueError(f"analysis evidence pack leaked hidden promotion seed IDs: {leaked}")
    _assert_no_hidden_path_markers(payload)


def _bounded_entries(
    sources: Sequence[Any],
    *,
    budget: DiscoveryContextBudgetConfig,
    raw_source_count: int,
    inclusion_reason: str,
    entry_builder: Any,
) -> tuple[list[dict[str, Any]], DiscoveryContextBudgetReport]:
    entries: list[dict[str, Any]] = []
    emitted_chars = 0
    emitted_bytes = 0
    truncation_reasons: set[str] = set()
    for source in sources:
        if len(entries) >= budget.max_items:
            truncation_reasons.add("max_items")
            break
        entry, reason = _fit_entry_to_budget(
            entry_builder(source),
            max_chars_per_item=budget.max_chars_per_item,
            remaining_chars=budget.max_total_chars - emitted_chars,
            remaining_bytes=None if budget.max_bytes is None else budget.max_bytes - emitted_bytes,
        )
        if entry is None:
            truncation_reasons.add(reason or "max_total_chars")
            break
        if reason is not None:
            truncation_reasons.add(reason)
        entry_chars, entry_bytes = _json_size(entry)
        entries.append(entry)
        emitted_chars += entry_chars
        emitted_bytes += entry_bytes
    omitted_count = max(0, len(sources) - len(entries))
    if emitted_chars >= budget.max_total_chars and len(entries) < len(sources):
        truncation_reasons.add("max_total_chars")
    if (
        budget.max_bytes is not None
        and emitted_bytes >= budget.max_bytes
        and len(entries) < len(sources)
    ):
        truncation_reasons.add("max_bytes")
    report = DiscoveryContextBudgetReport(
        max_items=budget.max_items,
        max_chars_per_item=budget.max_chars_per_item,
        max_total_chars=budget.max_total_chars,
        max_bytes=budget.max_bytes,
        raw_source_count=raw_source_count,
        included_count=len(entries),
        omitted_count=omitted_count,
        emitted_chars=emitted_chars,
        emitted_bytes=emitted_bytes,
        truncation_reason=",".join(sorted(truncation_reasons)) or None,
        inclusion_reason=inclusion_reason,
    )
    return entries, report


def _entry_for_solution_record(
    record: SolutionDatabaseRecord,
    *,
    inclusion_reason: str,
) -> dict[str, Any]:
    return {
        "solution_record_id": record.solution_record_id,
        "candidate_id": record.candidate_id,
        "candidate_status": record.candidate_status,
        "family": record.family,
        "representation": record.representation,
        "hypothesis": _truncate_text(record.hypothesis, 360),
        "diagnosis_summary": _compact_mapping(record.diagnosis_summary),
        "repair_recommendation": _compact_mapping(record.repair_recommendation or {}),
        "failure_category": record.failure_category,
        "interesting_failure_tags": list(record.interesting_failure_tags[:6]),
        "analysis_report_ids": list(record.analysis_report_ids[:4]),
        "promotion_review_id": record.promotion_review_id,
        "human_decision_id": record.human_decision_id,
        "updated_at": record.updated_at,
        "record_hash": record.record_hash,
        "inclusion_reason": inclusion_reason,
    }


def _entry_for_candidate_item(
    item: _AnalysisCandidateItem,
    *,
    inclusion_reason: str,
) -> dict[str, Any]:
    score = item.score_payload or {}
    record = item.record_payload or {}
    baseline_delta, baseline_percent_delta = _baseline_delta(score)
    score_ref = next((ref for ref in item.artifact_refs if ref.kind == "score"), None)
    record_ref = next((ref for ref in item.artifact_refs if ref.kind == "candidate_record"), None)
    artifact_refs = [
        {
            "kind": ref.kind,
            "path": ref.path,
            "hash": ref.hash,
            "hash_basis": ref.hash_basis,
            "candidate_visible": ref.candidate_visible,
        }
        for ref in item.artifact_refs[:6]
    ]
    entry = {
        "candidate_id": item.node_id,
        "candidate_status": item.status,
        "sequence": item.sequence,
        "family": str(record.get("family", getattr(item.node, "family", "unknown"))),
        "representation": str(
            record.get("representation", getattr(item.node, "representation", "unknown"))
        ),
        "mutation_kind": str(getattr(item.node, "mutation_kind", "unknown")),
        "hypothesis": _truncate_text(
            str(record.get("hypothesis", getattr(item.node, "hypothesis", ""))),
            360,
        ),
        "primary_metric": item.primary_metric,
        "kpi_metrics": _kpi_metrics(score),
        "baseline_delta": baseline_delta,
        "baseline_percent_delta": baseline_percent_delta,
        "seed_split": item.seed_split,
        "scenario": score.get("scenario"),
        "failure_category": item.failure_category,
        "failure_reason_summary": _truncate_text(
            str(score.get("failure_reason", getattr(item.node, "failure_reason", "")) or ""),
            240,
        )
        or None,
        "runtime_sec": score.get("runtime_sec", getattr(item.node, "runtime_sec", None)),
        "peak_memory_bytes": score.get(
            "peak_memory_bytes",
            getattr(item.node, "peak_memory_bytes", None),
        ),
        "idea_ids": list(record.get("idea_ids", getattr(item.node, "idea_ids", [])) or [])[:8],
        "selector_decision_id": record.get(
            "selector_decision_id",
            getattr(item.node, "selector_decision_id", None),
        ),
        "inclusion_reason": inclusion_reason,
        "artifact_refs": artifact_refs,
        "source_score_path": score_ref.path if score_ref is not None else None,
        "source_score_hash": item.score_hash,
        "source_record_path": record_ref.path if record_ref is not None else None,
        "source_record_hash": item.record_hash,
    }
    _require_analysis_candidate_anchors(entry)
    return entry


def _fit_entry_to_budget(
    entry: dict[str, Any],
    *,
    max_chars_per_item: int,
    remaining_chars: int,
    remaining_bytes: int | None,
) -> tuple[dict[str, Any] | None, str | None]:
    if remaining_chars <= 0 or (remaining_bytes is not None and remaining_bytes <= 0):
        return None, "max_total_chars" if remaining_chars <= 0 else "max_bytes"
    limit_chars = min(max_chars_per_item, remaining_chars)
    limit_bytes = remaining_bytes
    candidate = dict(entry)
    reason: str | None = None
    for text_limit in (360, 240, 160, 96, 48, 0):
        candidate["hypothesis"] = _truncate_text(str(entry.get("hypothesis") or ""), text_limit)
        if "failure_reason_summary" in candidate:
            failure = entry.get("failure_reason_summary")
            candidate["failure_reason_summary"] = (
                _truncate_text(str(failure), min(160, text_limit)) if failure else None
            )
        chars, byte_count = _json_size(candidate)
        if chars <= limit_chars and (limit_bytes is None or byte_count <= limit_bytes):
            if text_limit < 360:
                reason = "max_chars_per_item"
            return candidate, reason
    if "source_score_path" in candidate:
        compact_keys = (
            "candidate_id",
            "candidate_status",
            "primary_metric",
            "kpi_metrics",
            "baseline_delta",
            "baseline_percent_delta",
            "seed_split",
            "scenario",
            "inclusion_reason",
            "artifact_refs",
            "source_score_path",
            "source_score_hash",
            "source_record_path",
            "source_record_hash",
        )
    else:
        compact_keys = (
            "solution_record_id",
            "candidate_id",
            "candidate_status",
            "representation",
            "failure_category",
            "inclusion_reason",
            "record_hash",
        )
    compact = {key: candidate.get(key) for key in compact_keys if key in candidate}
    if isinstance(compact.get("artifact_refs"), list):
        compact["artifact_refs"] = compact["artifact_refs"][:2]
    chars, byte_count = _json_size(compact)
    if chars <= limit_chars and (limit_bytes is None or byte_count <= limit_bytes):
        return compact, "max_chars_per_item"
    return None, "max_chars_per_item"


def _solution_record_sort_key(record: SolutionDatabaseRecord) -> tuple[str, str]:
    return (record.updated_at, record.solution_record_id)


def _compact_mapping(payload: dict[str, Any]) -> dict[str, Any]:
    allowed = (
        "analysis_report_id",
        "category",
        "repair_route",
        "repair_priority",
        "credible_scientific_improvement",
        "baseline_anchor",
        "route",
        "priority",
        "failure_category",
    )
    return {key: payload[key] for key in allowed if key in payload}


def _refresh_section_hashes(section: dict[str, Any]) -> None:
    entries = section.get("entries", [])
    section["source_score_hashes"] = {
        entry["source_score_path"]: entry["source_score_hash"]
        for entry in entries
        if entry.get("source_score_path") and entry.get("source_score_hash")
    }
    if section.get("section_id") == "analysis_findings":
        section["source_record_hashes"] = {
            entry["solution_record_id"]: entry["record_hash"]
            for entry in entries
            if entry.get("solution_record_id") and entry.get("record_hash")
        }
    else:
        section["source_record_hashes"] = {
            entry["source_record_path"]: entry["source_record_hash"]
            for entry in entries
            if entry.get("source_record_path") and entry.get("source_record_hash")
        }


def _prune_source_refs_to_entries(payload: dict[str, Any]) -> None:
    allowed_paths = {
        str(ref["path"])
        for section in payload.get("sections", [])
        for entry in section.get("entries", [])
        for ref in entry.get("artifact_refs", [])
        if isinstance(ref, dict) and ref.get("path") is not None
    }
    retained_refs = []
    for ref in payload.get("source_artifact_refs", []):
        kind = str(ref.get("kind"))
        path = str(ref.get("path"))
        if kind in {
            "candidate_store",
            "run_summary",
            "experiment_tree",
            "solution_database",
            "solution_database_index",
        } or path in allowed_paths:
            retained_refs.append(ref)
    payload["source_artifact_refs"] = retained_refs
    payload["redaction_audit"]["scanned_artifact_paths"] = sorted(
        {str(ref["path"]) for ref in retained_refs}
    )


def _pack_exceeds_budget(
    payload: dict[str, Any],
    analysis_budget: DiscoveryContextBudgetConfig,
    recent_budget: DiscoveryContextBudgetConfig,
) -> bool:
    chars, byte_count = _json_size(payload)
    max_total_chars = analysis_budget.max_total_chars + recent_budget.max_total_chars
    if chars > max_total_chars:
        return True
    if analysis_budget.max_bytes is None or recent_budget.max_bytes is None:
        return False
    return byte_count > analysis_budget.max_bytes + recent_budget.max_bytes


def _pack_included_count(payload: dict[str, Any]) -> int:
    return sum(
        len(section.get("entries", []))
        for section in payload.get("sections", [])
        if isinstance(section, dict)
    )


def _seed_split_visible(score_payload: dict[str, Any] | None) -> bool:
    if score_payload is None:
        return True
    return score_payload.get("seed_split") in {None, "search", "validation"}


def _baseline_delta(score_payload: dict[str, Any]) -> tuple[float | None, float | None]:
    comparisons = score_payload.get("baseline_comparisons")
    if not isinstance(comparisons, list) or not comparisons:
        return None, None
    configured = [
        comparison
        for comparison in comparisons
        if isinstance(comparison, dict)
        and "trivial" not in str(comparison.get("baseline_id", "")).lower()
    ]
    first = (configured or comparisons)[0]
    if not isinstance(first, dict):
        return None, None
    delta = first.get("delta_mean_total_cost")
    percent = first.get("percent_delta_mean_total_cost")
    return (
        float(delta) if isinstance(delta, int | float) else None,
        float(percent) if isinstance(percent, int | float) else None,
    )


def _kpi_metrics(score_payload: dict[str, Any]) -> dict[str, float]:
    primary = str(score_payload.get("primary_metric", "mean_total_cost"))
    metrics = score_payload.get("metrics")
    if not isinstance(metrics, dict):
        return {}
    kpis: dict[str, float] = {}
    for key, value in metrics.items():
        if key == primary:
            continue
        if key in _KPI_METRIC_KEYS and isinstance(value, int | float):
            kpis[str(key)] = float(value)
    return kpis


def _require_analysis_candidate_anchors(entry: dict[str, Any]) -> None:
    missing: list[str] = []
    for field_name in (
        "primary_metric",
        "baseline_delta",
        "baseline_percent_delta",
        "seed_split",
        "scenario",
        "source_score_path",
        "source_score_hash",
        "source_record_path",
        "source_record_hash",
    ):
        if entry.get(field_name) is None:
            missing.append(field_name)
    if not entry.get("kpi_metrics"):
        missing.append("kpi_metrics")
    refs = entry.get("artifact_refs")
    if not isinstance(refs, list) or not refs:
        missing.append("artifact_refs")
    if missing:
        raise ValueError(
            "analysis evidence entry missing required score/KPI/source anchors: "
            f"candidate_id={entry.get('candidate_id')!r}, missing={missing}"
        )


def _optional_artifact_ref(
    run_dir: Path,
    raw_path: str | Path,
    *,
    kind: str,
    candidate_visible: bool,
) -> ArtifactRef | None:
    try:
        return normalize_artifact_ref(
            run_dir,
            raw_path,
            kind=kind,
            candidate_visible=candidate_visible,
            forbidden_path_markers=_HIDDEN_PATH_MARKERS,
        )
    except DiscoveryArtifactRefError as exc:
        if exc.finding["code"] == "artifact_ref_not_found":
            return None
        raise


def _looks_like_artifact_path(value: str) -> bool:
    if not value or ":" in value:
        return False
    path = Path(value)
    return path.is_absolute() or "/" in value or "\\" in value or path.suffix != ""


def _assert_source_artifact_is_redacted(path: Path, *, hidden_seed_ids: tuple[int, ...]) -> None:
    if not hidden_seed_ids:
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        payload = path.read_text(encoding="utf-8", errors="ignore")
    leaked = find_seed_id_leaks(payload, hidden_seed_ids)
    if leaked:
        raise ValueError(
            "analysis evidence source artifact leaked hidden promotion seed IDs: "
            f"{path}"
        )


def _json_size(payload: Any) -> tuple[int, int]:
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return len(rendered), len(rendered.encode("utf-8"))


def _stable_hash(payload: Any) -> str:
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def _hash_payload(payload: dict[str, Any], hash_field: str) -> dict[str, Any]:
    clone = json.loads(json.dumps(payload, sort_keys=True, default=str))
    clone[hash_field] = "pending"
    return clone


def _pack_id_payload(payload: dict[str, Any]) -> dict[str, Any]:
    clone = _hash_payload(payload, "evidence_pack_hash")
    clone["evidence_pack_id"] = "pending"
    return clone


def _append_reason(current: str | None, reason: str) -> str:
    if current is None:
        return reason
    if reason in current.split(","):
        return current
    return f"{current},{reason}"


def _truncate_text(text: str, limit: int) -> str:
    cleaned = " ".join(text.split())
    if limit <= 0 or len(cleaned) <= limit:
        return cleaned[: max(limit, 0)]
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


def _redact_hidden_details(payload: Any, hidden_seed_ids: Iterable[int]) -> Any:
    if isinstance(payload, dict):
        return {
            key: _redact_hidden_details(value, hidden_seed_ids)
            for key, value in payload.items()
        }
    if isinstance(payload, list):
        return [_redact_hidden_details(value, hidden_seed_ids) for value in payload]
    if isinstance(payload, str):
        redacted = payload
        for seed_id in hidden_seed_ids:
            redacted = redacted.replace(str(seed_id), _HIDDEN_SEED_TOKEN)
        for marker in _HIDDEN_PATH_MARKERS:
            redacted = redacted.replace(marker, _HIDDEN_PATH_TOKEN)
        return redacted
    return payload


def _assert_no_hidden_path_markers(payload: Any) -> None:
    leaked = [
        marker
        for marker in _HIDDEN_PATH_MARKERS
        if any(marker in _without_redaction_tokens(value) for value in _string_values(payload))
    ]
    if leaked:
        raise ValueError(f"analysis evidence pack leaked hidden path marker(s): {leaked}")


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
        .replace(_HIDDEN_SEED_TOKEN, "")
        .replace(_HIDDEN_PATH_TOKEN, "")
    )


__all__ = [
    "AnalysisEvidenceMemory",
    "AnalysisEvidencePackBuildResult",
    "assert_analysis_evidence_pack_redacted",
    "validate_analysis_evidence_pack_hash",
]
