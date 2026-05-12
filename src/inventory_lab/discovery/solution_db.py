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

    status_counts = Counter(record.candidate_status for record in records)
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
                "candidate_status": record.candidate_status,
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
