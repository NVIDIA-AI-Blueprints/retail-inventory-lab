"""Bounded candidate-evidence memory for discovery planning.

This module summarizes evaluator-owned artifacts for agent planning. It reads
scores and records as immutable evidence, but it does not score candidates,
run rollouts, select seeds, or alter simulator semantics.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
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
    redact_contract_diagnostic_text,
)
from .seed_visibility import find_seed_id_leaks

_SECTION_ORDER: tuple[tuple[str, str, int, str], ...] = (
    ("elites", "elites", 8, "lowest visible primary metric candidates"),
    (
        "diverse_alternatives",
        "diverse_alternatives",
        8,
        "best visible candidate per diversity niche",
    ),
    ("near_misses", "near_misses", 8, "visible candidates close to the best score"),
    ("failures", "failures", 4, "recent repair-worthy visible failures"),
    ("recent_attempts", "recent_attempts", 4, "most recent visible evaluated attempts"),
)
_HIDDEN_PATH_MARKERS = ("hidden_promotion", "hidden_stress")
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
    "candidate_snapshot": "candidate_snapshot",
    "evaluation_gate_result": "evaluation_gate_result",
    "evaluation_diagnosis": "evaluation_diagnosis",
    "manifest": "evaluation_manifest",
    "review_record": "review_record",
    "training_config_snapshot": "training_config_snapshot",
    "training_curve": "training_curve",
    "training_stage": "training_stage",
}
_OPAQUE_SOURCE_ARTIFACT_KEYS = frozenset(
    {
        # Raw checkpoints are reproducibility payloads, not agent planning context.
        # Structured records retain their path, hash, and selected metric.
        "checkpoint_path",
    }
)
_REPAIR_CONTEXT_SUMMARY_KEYS = frozenset(
    {
        "schema_version",
        "failure_category",
        "diagnostic_kind",
        "gate_name",
        "gate_kind",
        "candidate_latency_ms",
        "baseline_latency_ms",
        "candidate_to_baseline_ratio",
        "max_act_time_ratio",
        "timing_source",
        "device",
        "runtime_sync_policy",
        "runtime_category",
        "gpu_synchronization_evidence",
        "candidate_source_path",
        "owning_contract",
        "redaction",
    }
)


@dataclass(frozen=True)
class CandidateEvidencePackBuildResult:
    """Persisted candidate-evidence pack plus budget metadata."""

    evidence_pack: DiscoveryEvidencePack
    evidence_pack_path: Path
    evidence_pack_artifact_id: str
    budget_report: dict[str, Any]


@dataclass(frozen=True)
class _CandidateEvidenceItem:
    node: Any
    score_payload: dict[str, Any] | None
    record_payload: dict[str, Any] | None
    artifact_refs: tuple[ArtifactRef, ...]
    score_hash: str | None
    record_hash: str | None
    candidate_visible: bool
    exclusion_reason: str | None = None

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


class CandidateEvidenceMemory:
    """Build bounded evidence packs from evaluated runner candidates."""

    def __init__(
        self,
        *,
        budget: DiscoveryContextBudgetConfig,
        candidate_visible_seed_splits: Sequence[str] = ("search", "validation"),
        near_miss_tolerance: float = 0.10,
    ) -> None:
        if near_miss_tolerance < 0:
            raise ValueError("near_miss_tolerance must be non-negative")
        self.budget = budget
        self.candidate_visible_seed_splits = tuple(candidate_visible_seed_splits)
        self.near_miss_tolerance = near_miss_tolerance

    def build_and_write(
        self,
        *,
        run_dir: Path,
        nodes: Sequence[Any],
        hidden_seed_ids: Iterable[int] = (),
        created_at: str | None = None,
    ) -> CandidateEvidencePackBuildResult:
        """Build and persist a bounded candidate-evidence pack."""
        run_dir = Path(run_dir)
        hidden = tuple(hidden_seed_ids)
        store = DiscoveryArtifactStore(run_dir)
        items = [
            item
            for item in (
                self._load_item(run_dir=run_dir, node=node, hidden_seed_ids=hidden)
                for node in nodes
                if bool(getattr(node, "evaluated", False))
            )
            if item is not None
        ]
        visible_items = [item for item in items if item.candidate_visible]
        excluded_counts = Counter(
            item.exclusion_reason
            for item in items
            if not item.candidate_visible and item.exclusion_reason
        )
        sections, section_reports = self._build_sections(
            visible_items,
            raw_source_count=len(items),
            excluded_counts=excluded_counts,
        )
        included_ids = {
            str(entry["candidate_id"]) for section in sections for entry in section.entries
        }
        source_refs = self._source_refs(
            run_dir=run_dir,
            store=store,
            items=[item for item in visible_items if item.node_id in included_ids],
            raw_source_count=len(items),
            hidden_seed_ids=hidden,
        )
        created = created_at or datetime.now(UTC).isoformat()
        scanned_paths = sorted({ref.path for ref in source_refs})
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
                scanned_artifact_paths=scanned_paths,
            ).model_dump(mode="json"),
            "consumer_contract": DiscoveryConsumerContract(
                allowed_consumers=[
                    "discover-plan-candidates",
                    "discover-run-resume-planning",
                    "discover-analyze",
                ],
                fail_closed_requirements=[
                    "missing_evidence_pack",
                    "evidence_pack_hash_mismatch",
                    "failed_redaction_audit",
                    "budget_report_gap",
                    "promotion_evidence_present",
                ],
                required_downstream_citation_fields=["evidence_pack_hash"],
            ).model_dump(mode="json"),
        }
        payload["evidence_pack_id"] = (
            f"candidate_evidence_{_stable_hash(_pack_id_payload(payload))[:12]}"
        )
        payload["budget_report"]["candidate_evidence_pack"] = self._pack_budget_report(
            payload,
            raw_source_count=len(items),
            included_count=len(included_ids),
            omitted_count=max(0, len(items) - len(included_ids)),
        ).model_dump(mode="json")
        payload["evidence_pack_hash"] = _stable_hash(_hash_payload(payload, "evidence_pack_hash"))
        payload["budget_report"]["candidate_evidence_pack"] = self._pack_budget_report(
            payload,
            raw_source_count=len(items),
            included_count=len(included_ids),
            omitted_count=max(0, len(items) - len(included_ids)),
        ).model_dump(mode="json")
        payload["evidence_pack_hash"] = _stable_hash(_hash_payload(payload, "evidence_pack_hash"))

        payload = self._trim_to_pack_budget(payload, raw_source_count=len(items))

        _assert_no_hidden_path_markers(payload)
        assert_no_hidden_seed_leaks(
            payload,
            hidden_seed_ids=hidden,
            artifact_name="candidate_evidence_pack.json",
        )
        pack = DiscoveryEvidencePack.model_validate(payload)
        relative_path = Path("candidate_evidence") / "candidate_evidence_pack.json"
        path = store.write_json(
            relative_path,
            pack,
            hidden_seed_ids=hidden,
            scan_for_seed_leaks=True,
        )
        return CandidateEvidencePackBuildResult(
            evidence_pack=pack,
            evidence_pack_path=path,
            evidence_pack_artifact_id=relative_path.as_posix(),
            budget_report={
                name: report.model_dump(mode="json") for name, report in pack.budget_report.items()
            },
        )

    def _load_item(
        self,
        *,
        run_dir: Path,
        node: Any,
        hidden_seed_ids: tuple[int, ...],
    ) -> _CandidateEvidenceItem | None:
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
                "candidate evidence score artifact missing required seed_split: "
                f"node_id={getattr(node, 'node_id', 'unknown_candidate')!r}"
            )
        candidate_visible = seed_split in self.candidate_visible_seed_splits
        exclusion_reason = None if candidate_visible else f"hidden_seed_split_{seed_split}_excluded"
        if not candidate_visible:
            return _CandidateEvidenceItem(
                node=node,
                score_payload=None,
                record_payload=None,
                artifact_refs=(),
                score_hash=None,
                record_hash=None,
                candidate_visible=False,
                exclusion_reason=exclusion_reason,
            )
        record_payload, record_ref = load_json_object_artifact_ref(
            run_dir,
            getattr(node, "candidate_record_path", None),
            kind="candidate_record",
            candidate_visible=True,
            forbidden_path_markers=_HIDDEN_PATH_MARKERS,
        )
        refs = self._artifact_refs_for_node(
            run_dir=run_dir,
            node=node,
            score_payload=score_payload,
            record_payload=record_payload,
            initial_refs=(score_ref, record_ref),
            hidden_seed_ids=hidden_seed_ids,
        )
        return _CandidateEvidenceItem(
            node=node,
            score_payload=score_payload,
            record_payload=record_payload,
            artifact_refs=tuple(refs),
            score_hash=score_ref.hash,
            record_hash=record_ref.hash,
            candidate_visible=candidate_visible,
            exclusion_reason=exclusion_reason,
        )

    def _artifact_refs_for_node(
        self,
        *,
        run_dir: Path,
        node: Any,
        score_payload: dict[str, Any] | None,
        record_payload: dict[str, Any] | None,
        initial_refs: Sequence[ArtifactRef],
        hidden_seed_ids: tuple[int, ...],
    ) -> list[ArtifactRef]:
        raw_paths: list[tuple[str, str, bool]] = []
        candidate_ref = str(getattr(node, "candidate_ref", ""))
        if _looks_like_artifact_path(candidate_ref):
            raw_paths.append((candidate_ref, "candidate_snapshot", True))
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
                if str(key) in _OPAQUE_SOURCE_ARTIFACT_KEYS:
                    continue
                if str(key).endswith("_dir"):
                    continue
                kind = _ARTIFACT_KIND_KEYS.get(str(key), str(key))
                raw_paths.append((str(value), kind, True))

        refs: dict[str, ArtifactRef] = {f"{ref.kind}:{ref.path}": ref for ref in initial_refs}
        for raw_path, kind, candidate_visible in raw_paths:
            ref = normalize_artifact_ref(
                run_dir,
                raw_path,
                kind=kind,
                candidate_visible=candidate_visible,
                forbidden_path_markers=_HIDDEN_PATH_MARKERS,
            )
            _assert_source_artifact_is_redacted(
                run_dir / ref.path,
                hidden_seed_ids=hidden_seed_ids,
            )
            refs.setdefault(f"{ref.kind}:{ref.path}", ref)
        return sorted(refs.values(), key=lambda ref: (ref.path, ref.kind))

    def _source_refs(
        self,
        *,
        run_dir: Path,
        store: DiscoveryArtifactStore,
        items: Sequence[_CandidateEvidenceItem],
        raw_source_count: int,
        hidden_seed_ids: tuple[int, ...],
    ) -> list[DiscoverySourceArtifactRef]:
        refs: dict[str, ArtifactRef] = {}
        try:
            store_ref = normalize_artifact_ref(
                run_dir,
                "candidate_store.json",
                kind="candidate_store",
                candidate_visible=False,
                forbidden_path_markers=_HIDDEN_PATH_MARKERS,
            )
        except DiscoveryArtifactRefError as exc:
            if exc.finding["code"] != "artifact_ref_not_found":
                raise
            snapshot_relative_path = Path("candidate_evidence") / "candidate_evidence_sources.json"
            store.write_json(
                snapshot_relative_path,
                {
                    "schema_version": 1,
                    "source": "candidate_store",
                    "candidate_store_path": "candidate_store.json",
                    "candidate_store_exists": False,
                    "raw_source_count": raw_source_count,
                },
                hidden_seed_ids=hidden_seed_ids,
                scan_for_seed_leaks=True,
            )
            store_ref = normalize_artifact_ref(
                run_dir,
                snapshot_relative_path,
                kind="candidate_evidence_source_snapshot",
                candidate_visible=False,
                forbidden_path_markers=_HIDDEN_PATH_MARKERS,
            )
        _assert_source_artifact_is_redacted(
            run_dir / store_ref.path,
            hidden_seed_ids=hidden_seed_ids,
        )
        refs[f"{store_ref.kind}:{store_ref.path}"] = store_ref
        for item in items:
            for ref in item.artifact_refs:
                refs.setdefault(f"{ref.kind}:{ref.path}", ref)
        return [
            DiscoverySourceArtifactRef.model_validate(ref.to_source_ref_payload())
            for ref in sorted(refs.values(), key=lambda ref: (ref.path, ref.kind))
        ]

    def _build_sections(
        self,
        items: Sequence[_CandidateEvidenceItem],
        *,
        raw_source_count: int,
        excluded_counts: Counter[str | None],
    ) -> tuple[list[DiscoveryEvidenceSection], dict[str, DiscoveryContextBudgetReport]]:
        quotas = _section_quotas(self.budget.max_items)
        remaining_chars = self.budget.max_total_chars
        remaining_bytes = self.budget.max_bytes
        sections: list[DiscoveryEvidenceSection] = []
        reports: dict[str, DiscoveryContextBudgetReport] = {}
        included_candidate_ids: set[str] = set()
        for section_name, section_type, _, inclusion_reason in _SECTION_ORDER:
            quota = quotas.get(section_name, 0)
            if quota <= 0:
                continue
            candidates = self._section_candidates(
                section_name,
                items,
                included_candidate_ids=included_candidate_ids,
            )
            section_char_cap = max(
                1,
                min(
                    remaining_chars,
                    self.budget.max_total_chars * quota // max(1, self.budget.max_items),
                ),
            )
            section_byte_cap = (
                max(
                    1,
                    min(
                        remaining_bytes,
                        self.budget.max_bytes * quota // max(1, self.budget.max_items),
                    ),
                )
                if remaining_bytes is not None
                else None
            )
            entries, report = self._bounded_entries(
                section_name,
                candidates,
                max_items=quota,
                max_total_chars=section_char_cap,
                max_bytes=section_byte_cap,
                raw_source_count=raw_source_count,
                inclusion_reason=inclusion_reason,
                excluded_counts=excluded_counts,
            )
            included_candidate_ids.update(str(entry["candidate_id"]) for entry in entries)
            section = DiscoveryEvidenceSection(
                section_id=section_name,
                section_type=section_type,  # type: ignore[arg-type]
                entries=entries,
                inclusion_reason=inclusion_reason,
                omitted_count=report.omitted_count,
                source_score_hashes={
                    str(entry["source_score_path"]): str(entry["source_score_hash"])
                    for entry in entries
                    if entry.get("source_score_hash") is not None
                    and entry.get("source_score_path") is not None
                },
                source_record_hashes={
                    str(entry["source_record_path"]): str(entry["source_record_hash"])
                    for entry in entries
                    if entry.get("source_record_hash") is not None
                    and entry.get("source_record_path") is not None
                },
            )
            sections.append(section)
            reports[section_name] = report
            remaining_chars = max(0, remaining_chars - report.emitted_chars)
            if remaining_bytes is not None:
                remaining_bytes = max(0, remaining_bytes - report.emitted_bytes)
        return sections, reports

    def _section_candidates(
        self,
        section_name: str,
        items: Sequence[_CandidateEvidenceItem],
        *,
        included_candidate_ids: set[str],
    ) -> list[_CandidateEvidenceItem]:
        del included_candidate_ids
        if section_name == "elites":
            return sorted(
                [
                    item
                    for item in items
                    if item.status == "passed" and item.primary_metric is not None
                ],
                key=lambda item: (item.primary_metric, item.sequence, item.node_id),
            )
        if section_name == "diverse_alternatives":
            by_niche: dict[str, _CandidateEvidenceItem] = {}
            for item in sorted(items, key=lambda item: _item_rank_key(item)):
                niche = str(
                    getattr(
                        item.node,
                        "diversity_key",
                        getattr(item.node, "representation", "unknown"),
                    )
                )
                by_niche.setdefault(niche, item)
            return [by_niche[key] for key in sorted(by_niche)]
        if section_name == "near_misses":
            passed = [
                item
                for item in items
                if item.status == "passed" and item.primary_metric is not None
            ]
            if not passed:
                return []
            best = min(item.primary_metric for item in passed if item.primary_metric is not None)
            threshold = best * (1.0 + self.near_miss_tolerance)
            return sorted(
                [
                    item
                    for item in passed
                    if item.primary_metric is not None and item.primary_metric <= threshold
                ],
                key=lambda item: (item.primary_metric, item.sequence, item.node_id),
            )
        if section_name == "failures":
            return sorted(
                [item for item in items if item.status == "failed" or item.failure_category],
                key=lambda item: (-item.sequence, item.node_id),
            )
        if section_name == "recent_attempts":
            return sorted(items, key=lambda item: (-item.sequence, item.node_id))
        return []

    def _bounded_entries(
        self,
        section_name: str,
        candidates: Sequence[_CandidateEvidenceItem],
        *,
        max_items: int,
        max_total_chars: int,
        max_bytes: int | None,
        raw_source_count: int,
        inclusion_reason: str,
        excluded_counts: Counter[str | None],
    ) -> tuple[list[dict[str, Any]], DiscoveryContextBudgetReport]:
        entries: list[dict[str, Any]] = []
        emitted_chars = 0
        emitted_bytes = 0
        truncation_reasons: set[str] = set()
        for item in candidates:
            if len(entries) >= max_items:
                truncation_reasons.add("max_items")
                break
            entry, reason = _fit_entry_to_budget(
                _entry_for_item(item, inclusion_reason=inclusion_reason),
                max_chars_per_item=self.budget.max_chars_per_item,
                remaining_chars=max_total_chars - emitted_chars,
                remaining_bytes=None if max_bytes is None else max_bytes - emitted_bytes,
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
        omitted_count = max(0, len(candidates) - len(entries))
        if excluded_counts:
            omitted_count += sum(excluded_counts.values())
        if emitted_chars >= max_total_chars and len(entries) < len(candidates):
            truncation_reasons.add("max_total_chars")
        if max_bytes is not None and emitted_bytes >= max_bytes and len(entries) < len(candidates):
            truncation_reasons.add("max_bytes")
        report = DiscoveryContextBudgetReport(
            max_items=max_items,
            max_chars_per_item=self.budget.max_chars_per_item,
            max_total_chars=max_total_chars,
            max_bytes=max_bytes,
            raw_source_count=raw_source_count,
            included_count=len(entries),
            omitted_count=omitted_count,
            emitted_chars=emitted_chars,
            emitted_bytes=emitted_bytes,
            truncation_reason=",".join(sorted(truncation_reasons)) or None,
            inclusion_reason=inclusion_reason,
        )
        return entries, report

    def _pack_budget_report(
        self,
        payload: dict[str, Any],
        *,
        raw_source_count: int,
        included_count: int,
        omitted_count: int,
    ) -> DiscoveryContextBudgetReport:
        chars, byte_count = _json_size(payload)
        truncation_reason = None
        if included_count < raw_source_count:
            truncation_reason = "section_quotas"
        if chars > self.budget.max_total_chars:
            truncation_reason = (
                f"{truncation_reason},max_total_chars" if truncation_reason else "max_total_chars"
            )
        if self.budget.max_bytes is not None and byte_count > self.budget.max_bytes:
            truncation_reason = (
                f"{truncation_reason},max_bytes" if truncation_reason else "max_bytes"
            )
        return DiscoveryContextBudgetReport(
            max_items=self.budget.max_items,
            max_chars_per_item=self.budget.max_chars_per_item,
            max_total_chars=self.budget.max_total_chars,
            max_bytes=self.budget.max_bytes,
            raw_source_count=raw_source_count,
            included_count=included_count,
            omitted_count=omitted_count,
            emitted_chars=chars,
            emitted_bytes=byte_count,
            truncation_reason=truncation_reason,
            inclusion_reason="bounded_candidate_evidence_pack",
        )

    def _trim_to_pack_budget(
        self,
        payload: dict[str, Any],
        *,
        raw_source_count: int,
    ) -> dict[str, Any]:
        sections = payload["sections"]
        while _json_size(payload)[0] > self.budget.max_total_chars or (
            self.budget.max_bytes is not None and _json_size(payload)[1] > self.budget.max_bytes
        ):
            removable = [
                section
                for section in reversed(sections)
                if isinstance(section.get("entries"), list) and section["entries"]
            ]
            if not removable:
                raise ValueError(
                    "candidate evidence pack overhead exceeds configured char/byte budget"
                )
            section = removable[0]
            section["entries"].pop()
            section["omitted_count"] = int(section.get("omitted_count", 0)) + 1
            section["source_score_hashes"] = {
                entry["source_score_path"]: entry["source_score_hash"]
                for entry in section["entries"]
                if entry.get("source_score_hash") is not None
                and entry.get("source_score_path") is not None
            }
            section["source_record_hashes"] = {
                entry["source_record_path"]: entry["source_record_hash"]
                for entry in section["entries"]
                if entry.get("source_record_hash") is not None
                and entry.get("source_record_path") is not None
            }
            _prune_source_refs_to_entries(payload)
            report = payload["budget_report"][section["section_id"]]
            report["included_count"] = len(section["entries"])
            report["omitted_count"] = int(report.get("omitted_count", 0)) + 1
            report["emitted_chars"] = sum(_json_size(entry)[0] for entry in section["entries"])
            report["emitted_bytes"] = sum(_json_size(entry)[1] for entry in section["entries"])
            reason = report.get("truncation_reason")
            report["truncation_reason"] = (
                f"{reason},pack_size" if reason and "pack_size" not in reason else "pack_size"
            )
            included_count = _pack_included_count(payload)
            payload["budget_report"]["candidate_evidence_pack"] = self._pack_budget_report(
                payload,
                raw_source_count=raw_source_count,
                included_count=included_count,
                omitted_count=max(0, raw_source_count - included_count),
            ).model_dump(mode="json")
            payload["evidence_pack_hash"] = _stable_hash(
                _hash_payload(payload, "evidence_pack_hash")
            )
            payload["budget_report"]["candidate_evidence_pack"] = self._pack_budget_report(
                payload,
                raw_source_count=raw_source_count,
                included_count=included_count,
                omitted_count=max(0, raw_source_count - included_count),
            ).model_dump(mode="json")
            payload["evidence_pack_hash"] = _stable_hash(
                _hash_payload(payload, "evidence_pack_hash")
            )
        return payload


def _section_quotas(max_items: int) -> dict[str, int]:
    names = [name for name, _, _, _ in _SECTION_ORDER]
    if max_items < len(names):
        return {name: 1 for name in names[:max_items]}
    total_weight = sum(weight for _, _, weight, _ in _SECTION_ORDER)
    quotas = {
        name: max(1, (max_items * weight) // total_weight) for name, _, weight, _ in _SECTION_ORDER
    }
    while sum(quotas.values()) < max_items:
        for name, _, _, _ in _SECTION_ORDER:
            quotas[name] += 1
            if sum(quotas.values()) == max_items:
                break
    while sum(quotas.values()) > max_items:
        for name, _, _, _ in reversed(_SECTION_ORDER):
            if quotas[name] > 1:
                quotas[name] -= 1
                if sum(quotas.values()) == max_items:
                    break
    return quotas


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
        if (
            kind in {"candidate_store", "candidate_evidence_source_snapshot"}
            or path in allowed_paths
        ):
            retained_refs.append(ref)
    payload["source_artifact_refs"] = retained_refs
    payload["redaction_audit"]["scanned_artifact_paths"] = sorted(
        {str(ref["path"]) for ref in retained_refs}
    )


def _entry_for_item(
    item: _CandidateEvidenceItem,
    *,
    inclusion_reason: str,
) -> dict[str, Any]:
    score = item.score_payload or {}
    record = item.record_payload or {}
    baseline_delta, baseline_percent_delta = _baseline_delta(score)
    artifact_refs = [
        {
            "kind": ref.kind,
            "path": ref.path,
            "hash": ref.hash,
            "hash_basis": ref.hash_basis,
        }
        for ref in item.artifact_refs
    ]
    score_ref = next((ref for ref in item.artifact_refs if ref.kind == "score"), None)
    record_ref = next(
        (ref for ref in item.artifact_refs if ref.kind == "candidate_record"),
        None,
    )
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
            320,
        )
        or None,
        "repair_context_summary": _repair_context_summary(score),
        "runtime_sec": score.get("runtime_sec", getattr(item.node, "runtime_sec", None)),
        "peak_memory_bytes": score.get(
            "peak_memory_bytes",
            getattr(item.node, "peak_memory_bytes", None),
        ),
        "idea_ids": list(record.get("idea_ids", getattr(item.node, "idea_ids", [])) or []),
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
    _require_candidate_evidence_anchors(entry)
    return entry


def _repair_context_summary(score_payload: dict[str, Any]) -> dict[str, Any] | None:
    context = score_payload.get("repair_context")
    if not isinstance(context, dict):
        for gate in reversed(score_payload.get("gates", []) or []):
            if not isinstance(gate, dict):
                continue
            details = gate.get("details")
            if not isinstance(details, dict):
                continue
            candidate_context = details.get("repair_context")
            if isinstance(candidate_context, dict):
                context = candidate_context
                break
    if not isinstance(context, dict):
        return None

    summary = {
        key: value
        for key, value in context.items()
        if key in _REPAIR_CONTEXT_SUMMARY_KEYS and value is not None
    }
    for optional_key in ("synchronization_evidence", "mechanism_review", "artifact_contract"):
        optional_value = context.get(optional_key)
        if isinstance(optional_value, dict) and optional_value:
            summary[optional_key] = optional_value
    return _redact_repair_context_summary(summary) if summary else None


def _redact_repair_context_summary(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(_redact_repair_context_summary(key)): _redact_repair_context_summary(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_repair_context_summary(item) for item in value]
    if isinstance(value, str):
        return redact_contract_diagnostic_text(value)
    return value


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
        if text_limit == 0:
            candidate["hypothesis"] = ""
            candidate["failure_reason_summary"] = None
        else:
            candidate["hypothesis"] = _truncate_text(str(entry.get("hypothesis") or ""), text_limit)
            failure = entry.get("failure_reason_summary")
            candidate["failure_reason_summary"] = (
                _truncate_text(str(failure), min(160, text_limit)) if failure else None
            )
        chars, byte_count = _json_size(candidate)
        if chars <= limit_chars and (limit_bytes is None or byte_count <= limit_bytes):
            if text_limit < 360:
                reason = "max_chars_per_item"
            return candidate, reason
    compact = {
        "candidate_id": candidate["candidate_id"],
        "candidate_status": candidate["candidate_status"],
        "sequence": candidate["sequence"],
        "representation": candidate["representation"],
        "primary_metric": candidate["primary_metric"],
        "kpi_metrics": candidate["kpi_metrics"],
        "baseline_delta": candidate["baseline_delta"],
        "baseline_percent_delta": candidate["baseline_percent_delta"],
        "seed_split": candidate["seed_split"],
        "scenario": candidate["scenario"],
        "failure_category": candidate["failure_category"],
        "repair_context_summary": candidate.get("repair_context_summary"),
        "inclusion_reason": candidate["inclusion_reason"],
        "artifact_refs": candidate["artifact_refs"][:2],
        "source_score_path": candidate["source_score_path"],
        "source_score_hash": candidate["source_score_hash"],
        "source_record_path": candidate["source_record_path"],
        "source_record_hash": candidate["source_record_hash"],
    }
    chars, byte_count = _json_size(compact)
    if chars <= limit_chars and (limit_bytes is None or byte_count <= limit_bytes):
        return compact, "max_chars_per_item"
    return None, "max_chars_per_item"


def _baseline_delta(score_payload: dict[str, Any]) -> tuple[float | None, float | None]:
    comparisons = score_payload.get("baseline_comparisons")
    if not isinstance(comparisons, list) or not comparisons:
        return None, None
    first = comparisons[0]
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


def _require_candidate_evidence_anchors(entry: dict[str, Any]) -> None:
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
            "candidate evidence entry missing required score/KPI/source anchors: "
            f"candidate_id={entry.get('candidate_id')!r}, missing={missing}"
        )


def _looks_like_artifact_path(value: str) -> bool:
    if not value or ":" in value:
        return False
    path = Path(value)
    return path.is_absolute() or "/" in value or "\\" in value or path.suffix != ""


def _item_rank_key(item: _CandidateEvidenceItem) -> tuple[int, float, int, str]:
    status_rank = 0 if item.status == "passed" and item.failure_category is None else 1
    metric = item.primary_metric if item.primary_metric is not None else float("inf")
    return (status_rank, metric, item.sequence, item.node_id)


def _assert_source_artifact_is_redacted(path: Path, *, hidden_seed_ids: tuple[int, ...]) -> None:
    if not hidden_seed_ids:
        return
    if not path.exists() or path.is_dir():
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        payload = path.read_text(encoding="utf-8", errors="ignore")
    leaked = find_seed_id_leaks(payload, hidden_seed_ids)
    if leaked:
        raise ValueError(
            f"candidate evidence source artifact leaked hidden promotion seed IDs: {path}"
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


def _pack_included_count(payload: dict[str, Any]) -> int:
    return len(
        {
            str(entry["candidate_id"])
            for section in payload.get("sections", [])
            for entry in section.get("entries", [])
            if isinstance(entry, dict) and entry.get("candidate_id") is not None
        }
    )


def _truncate_text(text: str, limit: int) -> str:
    stripped = " ".join(text.split())
    if limit <= 0 or len(stripped) <= limit:
        return stripped[: max(limit, 0)]
    return stripped[: max(0, limit - 3)].rstrip() + "..."


def _assert_no_hidden_path_markers(payload: Any) -> None:
    leaked = [
        marker
        for marker in _HIDDEN_PATH_MARKERS
        if any(marker in _without_redaction_tokens(value) for value in _string_values(payload))
    ]
    if leaked:
        raise ValueError(f"candidate evidence pack leaked hidden path marker(s): {leaked}")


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


__all__ = [
    "CandidateEvidenceMemory",
    "CandidateEvidencePackBuildResult",
]
