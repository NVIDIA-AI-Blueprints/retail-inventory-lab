"""Append-only Phase 4 solution memory helpers.

The solution database is an artifact ledger. It stores candidate attempt
summaries derived from evaluator, review, analysis, and promotion artifacts; it
does not score policies or define simulator semantics.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from inventory_lab.discovery.artifacts import (
    DiscoveryArtifactStore,
    read_jsonl_artifacts,
)
from inventory_lab.discovery.models import SolutionDatabaseRecord

_STALE_SCORE_AUTHORITY_STATUSES = {
    "search_win",
    "validation_win",
    "stress_win",
    "promotion_candidate",
}
_STATIC_FAILURE_CATEGORIES = {
    "static_check_failed",
    "import_failed",
    "invalid_interface",
    "shape_or_device_mismatch",
    "forbidden_side_effect",
    "hidden_seed_access",
    "future_randomness_leakage",
    "semantic_drift",
    "hidden_cpu_sync",
}
_TRIVIAL_BASELINE_MARKERS = ("trivial", "no_order", "no-order")


@dataclass(frozen=True)
class SolutionDatabaseWriteResult:
    """Paths and records written by a solution database append."""

    database_path: Path
    index_path: Path
    appended_records: list[SolutionDatabaseRecord]
    all_records: list[SolutionDatabaseRecord]


def append_solution_database_records(
    run_dir: Path,
    records: Iterable[SolutionDatabaseRecord],
    *,
    hidden_seed_ids: Iterable[int] = (),
) -> SolutionDatabaseWriteResult:
    """Append solution records and refresh the lightweight lookup index."""
    run_dir = Path(run_dir)
    store = DiscoveryArtifactStore(run_dir)
    appended = list(records)
    for record in appended:
        store.append_jsonl(
            "solution_database.jsonl",
            record,
            hidden_seed_ids=hidden_seed_ids,
            scan_for_seed_leaks=True,
        )

    database_path = run_dir / "solution_database.jsonl"
    all_records = load_solution_database(run_dir)
    index_path = write_solution_database_index(
        run_dir,
        all_records,
        hidden_seed_ids=hidden_seed_ids,
    )
    return SolutionDatabaseWriteResult(
        database_path=database_path,
        index_path=index_path,
        appended_records=appended,
        all_records=all_records,
    )


def load_solution_database(run_dir: Path) -> list[SolutionDatabaseRecord]:
    """Load all solution database records for ``run_dir``."""
    path = Path(run_dir) / "solution_database.jsonl"
    if not path.exists():
        return []
    return read_jsonl_artifacts(path, SolutionDatabaseRecord)


def write_solution_database_index(
    run_dir: Path,
    records: list[SolutionDatabaseRecord],
    *,
    hidden_seed_ids: Iterable[int] = (),
) -> Path:
    """Write a derived index for UI and selector lookup.

    The JSONL file remains the append-only source. This index is a replaceable
    cache of latest records and aggregate counts.
    """
    latest_by_candidate: dict[str, SolutionDatabaseRecord] = {}
    for record in records:
        latest_by_candidate[record.candidate_id] = record

    indexed_records = [
        _index_record_with_latest_score_status(run_dir, record) for record in records
    ]
    status_counts = Counter(record["candidate_status"] for record in indexed_records)
    failure_counts = Counter(
        record.failure_category for record in records if record.failure_category is not None
    )
    payload: dict[str, Any] = {
        "schema_version": 1,
        "updated_at": datetime.now(UTC).isoformat(),
        "record_count": len(records),
        "candidate_count": len(latest_by_candidate),
        "status_counts": dict(sorted(status_counts.items())),
        "failure_category_counts": dict(sorted(failure_counts.items())),
        "latest_records": {
            candidate_id: {
                "solution_record_id": record.solution_record_id,
                **_index_record_with_latest_score_status(run_dir, record),
                "updated_at": record.updated_at,
                "analysis_report_ids": record.analysis_report_ids,
                "diagnosis_summary": record.diagnosis_summary,
                "repair_recommendation": record.repair_recommendation,
                "promotion_review_id": record.promotion_review_id,
                "human_decision_id": record.human_decision_id,
            }
            for candidate_id, record in sorted(latest_by_candidate.items())
        },
    }
    store = DiscoveryArtifactStore(run_dir)
    return store.write_json(
        "solution_database_index.json",
        payload,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )


def _index_record_with_latest_score_status(
    run_dir: Path,
    record: SolutionDatabaseRecord,
) -> dict[str, Any]:
    """Return index status fields, superseding stale positive states when needed."""
    deterministic_status = _deterministic_status_from_record_score(run_dir, record)
    if (
        deterministic_status is not None
        and record.candidate_status in _STALE_SCORE_AUTHORITY_STATUSES
        and deterministic_status != record.candidate_status
    ):
        return {
            "candidate_status": deterministic_status,
            "record_candidate_status": record.candidate_status,
            "status_superseded_by_score": True,
            "status_supersession_reason": (
                "latest deterministic score evidence contradicts stored solution-memory status"
            ),
        }
    return {
        "candidate_status": record.candidate_status,
        "record_candidate_status": record.candidate_status,
        "status_superseded_by_score": False,
        "status_supersession_reason": None,
    }


def _deterministic_status_from_record_score(
    run_dir: Path,
    record: SolutionDatabaseRecord,
) -> str | None:
    score_path = _resolve_record_score_path(run_dir, record)
    if score_path is None:
        return None
    try:
        payload = json.loads(score_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    score_status = payload.get("status")
    if score_status == "failed":
        category = payload.get("failure_category")
        return "static_failed" if category in _STATIC_FAILURE_CATEGORIES else "interesting_failure"
    if score_status != "passed":
        return None
    if not _score_payload_better_than_configured_baseline(payload):
        return "valid_but_worse"
    seed_split = payload.get("seed_split")
    if seed_split == "promotion":
        return "promotion_candidate"
    if seed_split == "validation":
        return "validation_win"
    if _score_payload_has_stress_evidence(payload):
        return "stress_win"
    return "search_win"


def _resolve_record_score_path(
    run_dir: Path,
    record: SolutionDatabaseRecord,
) -> Path | None:
    raw_path = record.artifact_paths.get("score")
    if not raw_path:
        return None
    path = Path(raw_path)
    candidates = [path]
    if not path.is_absolute():
        candidates.append(run_dir / path)
        parts = path.parts
        if run_dir.name in parts:
            idx = parts.index(run_dir.name)
            candidates.append(run_dir.joinpath(*parts[idx + 1 :]))
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _score_payload_better_than_configured_baseline(payload: dict[str, Any]) -> bool:
    comparisons = payload.get("baseline_comparisons")
    if not isinstance(comparisons, list):
        return False
    configured = [
        comparison
        for comparison in comparisons
        if isinstance(comparison, dict)
        and not _is_trivial_baseline_id(str(comparison.get("baseline_id", "")))
    ]
    return any(
        isinstance(comparison.get("delta_mean_total_cost"), int | float)
        and float(comparison["delta_mean_total_cost"]) < 0.0
        for comparison in configured
    )


def _is_trivial_baseline_id(baseline_id: str) -> bool:
    normalized = baseline_id.lower()
    return any(marker in normalized for marker in _TRIVIAL_BASELINE_MARKERS)


def _score_payload_has_stress_evidence(payload: dict[str, Any]) -> bool:
    scenario = str(payload.get("scenario", "")).lower()
    if "test_structure_2" in scenario or "ts2" in scenario or "stress" in scenario:
        return True
    gates = payload.get("gates")
    if not isinstance(gates, list):
        return False
    return any(
        isinstance(gate, dict)
        and (
            "ts2" in str(gate.get("name", "")).lower()
            or "stress" in str(gate.get("name", "")).lower()
        )
        for gate in gates
    )


def stable_record_hash(payload: Any) -> str:
    """Return a deterministic hash for solution-memory payloads."""
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    import hashlib

    return hashlib.sha256(data.encode("utf-8")).hexdigest()


__all__ = [
    "SolutionDatabaseWriteResult",
    "append_solution_database_records",
    "load_solution_database",
    "stable_record_hash",
    "write_solution_database_index",
]
