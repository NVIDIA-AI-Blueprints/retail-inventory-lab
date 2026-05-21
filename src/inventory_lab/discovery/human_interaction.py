"""Explicit human-decision artifacts for discovery promotion review.

Human decisions are persisted as review provenance and solution-memory updates.
They do not execute code, approve simulator-modeling changes, or bypass
promotion evidence requirements.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml

from inventory_lab.discovery.artifacts import DiscoveryArtifactStore
from inventory_lab.discovery.evaluator import load_discovery_config, load_seed_bundle
from inventory_lab.discovery.models import HumanDecisionRecord, SolutionDatabaseRecord
from inventory_lab.discovery.solution_db import (
    SolutionDatabaseWriteResult,
    append_solution_database_records,
    load_solution_database,
    stable_record_hash,
)

HumanDecisionInput = Literal["accepted", "rejected"]


@dataclass(frozen=True)
class HumanDecisionResult:
    """Returned by :func:`record_human_decision`."""

    run_dir: Path
    decision_record: HumanDecisionRecord
    decision_path: Path
    solution_record: SolutionDatabaseRecord
    solution_database: SolutionDatabaseWriteResult


def record_human_decision(
    run_dir: Path,
    *,
    candidate_id: str,
    decision: HumanDecisionInput,
    reviewer: str,
    rationale: str,
) -> HumanDecisionResult:
    """Persist an explicit human accept/reject decision for a candidate."""
    run_dir = Path(run_dir)
    records = load_solution_database(run_dir)
    latest = _latest_solution_record(records, candidate_id)
    if latest is None:
        raise ValueError(
            f"candidate {candidate_id!r} has no solution database record; "
            "run discover-analyze before recording a human decision"
        )
    _validate_decision_prerequisites(latest, decision=decision)

    hidden_seed_ids = _hidden_promotion_seed_ids(run_dir)
    created_at = datetime.now(UTC).isoformat()
    human_decision_id = (
        f"human_decision_{_safe_path_id(candidate_id)}_{stable_record_hash(created_at)[:12]}"
    )
    candidate_status = "human_accepted" if decision == "accepted" else "human_rejected"
    input_artifact_ids = _input_artifact_ids(latest)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "human_decision_id": human_decision_id,
        "created_at": created_at,
        "candidate_id": candidate_id,
        "decision": decision,
        "candidate_status": candidate_status,
        "permission_state": "explicit_human_decision",
        "automation_generated": False,
        "reviewer": reviewer,
        "rationale": rationale,
        "input_artifact_ids": input_artifact_ids,
        "promotion_review_id": latest.promotion_review_id,
        "analysis_report_ids": latest.analysis_report_ids,
        "solution_record_ids": [latest.solution_record_id],
        "seed_redaction": {
            "promotion_seed_ids_visible": False,
            "hidden_stress_paths_visible": False,
        },
        "artifact_paths": {},
        "decision_hash": "pending",
    }
    store = DiscoveryArtifactStore(run_dir)
    relative_path = Path("human_decisions") / f"{human_decision_id}.json"
    decision_path = store.path_for(relative_path)
    payload["artifact_paths"] = {"human_decision": str(decision_path)}
    payload["decision_hash"] = stable_record_hash(
        {key: value for key, value in payload.items() if key != "decision_hash"}
    )
    decision_record = HumanDecisionRecord.model_validate(payload)
    decision_path = store.write_json(
        relative_path,
        decision_record,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )

    solution_record = _solution_record_for_decision(
        latest,
        decision_record=decision_record,
        decision_path=decision_path,
        created_at=created_at,
    )
    solution_database = append_solution_database_records(
        run_dir,
        [solution_record],
        hidden_seed_ids=hidden_seed_ids,
    )
    return HumanDecisionResult(
        run_dir=run_dir,
        decision_record=decision_record,
        decision_path=decision_path,
        solution_record=solution_record,
        solution_database=solution_database,
    )


def _solution_record_for_decision(
    latest: SolutionDatabaseRecord,
    *,
    decision_record: HumanDecisionRecord,
    decision_path: Path,
    created_at: str,
) -> SolutionDatabaseRecord:
    payload = latest.model_dump(mode="json")
    payload.update(
        {
            "solution_record_id": (
                f"solution_{_safe_path_id(latest.candidate_id)}_"
                f"{stable_record_hash(decision_record.decision_hash)[:12]}"
            ),
            "candidate_status": decision_record.candidate_status,
            "updated_at": created_at,
            "human_decision_id": decision_record.human_decision_id,
            "record_hash": "pending",
            "artifact_paths": {
                **latest.artifact_paths,
                "human_decision": str(decision_path),
            },
        }
    )
    payload["record_hash"] = stable_record_hash(
        {key: value for key, value in payload.items() if key != "record_hash"}
    )
    return SolutionDatabaseRecord.model_validate(payload)


def _validate_decision_prerequisites(
    latest: SolutionDatabaseRecord,
    *,
    decision: HumanDecisionInput,
) -> None:
    if decision != "accepted":
        return
    if latest.candidate_status != "promotion_candidate":
        raise ValueError(
            "accepted human decisions require the latest solution record to be "
            "a promotion_candidate"
        )
    if latest.promotion_review_id is None:
        raise ValueError("accepted human decisions require a promotion review artifact reference")


def _latest_solution_record(
    records: list[SolutionDatabaseRecord],
    candidate_id: str,
) -> SolutionDatabaseRecord | None:
    matches = [record for record in records if record.candidate_id == candidate_id]
    if not matches:
        return None
    return matches[-1]


def _input_artifact_ids(record: SolutionDatabaseRecord) -> list[str]:
    ids = [record.solution_record_id, *record.analysis_report_ids]
    ids.extend(path for path in record.artifact_paths.values() if path)
    if record.promotion_review_id is not None:
        ids.append(record.promotion_review_id)
    return sorted(dict.fromkeys(ids))


def _hidden_promotion_seed_ids(run_dir: Path) -> list[int]:
    summary_path = run_dir / "run_summary.json"
    if not summary_path.exists():
        return []
    raw = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("discovery_config"), str):
        return []
    config_path = Path(raw["discovery_config"])
    try:
        discovery_config = load_discovery_config(config_path)
        return load_seed_bundle(discovery_config.seeds.promotion).seed_ids
    except Exception:
        return _hidden_promotion_seed_ids_from_yaml(config_path)


def _hidden_promotion_seed_ids_from_yaml(config_path: Path) -> list[int]:
    if not config_path.exists():
        return []
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return []
    seeds = raw.get("seeds")
    if not isinstance(seeds, dict) or not isinstance(seeds.get("promotion"), str):
        return []
    promotion = Path(seeds["promotion"])
    if not promotion.is_absolute() and not promotion.exists():
        promotion = config_path.parent / promotion
    if not promotion.exists():
        return []
    bundle = yaml.safe_load(promotion.read_text(encoding="utf-8"))
    if not isinstance(bundle, dict) or not isinstance(bundle.get("seed_ids"), list):
        return []
    return [int(seed) for seed in bundle["seed_ids"]]


def _safe_path_id(value: str) -> str:
    safe = "".join(char if char.isalnum() or char in "._-" else "_" for char in value)
    return safe.strip("._") or "candidate"


__all__ = [
    "HumanDecisionInput",
    "HumanDecisionResult",
    "record_human_decision",
]
