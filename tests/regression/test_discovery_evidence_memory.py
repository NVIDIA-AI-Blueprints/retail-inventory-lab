"""Candidate evidence memory artifact-reference integrity tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from inventory_lab.config.discovery import DiscoveryContextBudgetConfig
from inventory_lab.discovery.artifacts import DiscoveryArtifactRefError
from inventory_lab.discovery.evidence_memory import CandidateEvidenceMemory
from inventory_lab.discovery.models import (
    BaselineComparison,
    CandidateBudgets,
    CandidateHashes,
    CandidateRecord,
    DiscoveryScore,
    GateResult,
)
from inventory_lab.discovery.runner import CandidateStore, RunnerNode

NOW = "2026-05-22T00:00:00+00:00"


def test_candidate_evidence_legacy_store_paths_normalize_to_run_relative_refs(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "artifacts" / "discovery" / "legacy_run"
    node = _write_candidate_attempt(run_dir, "candidate_001", path_mode="legacy")
    _write_candidate_store(run_dir, [node])
    store = CandidateStore(run_dir)

    result = _memory().build_and_write(
        run_dir=run_dir,
        nodes=store.nodes,
        hidden_seed_ids=[999_991],
        created_at=NOW,
    )

    pack = result.evidence_pack
    entry = _entry_for_candidate(pack.model_dump(mode="json"), "candidate_001")
    assert entry["source_score_path"] == "evaluations/candidate_001/score.json"
    assert entry["source_record_path"] == "evaluations/candidate_001/candidate_record.json"
    assert entry["source_score_hash"] == _sha256(
        run_dir / "evaluations" / "candidate_001" / "score.json"
    )
    assert entry["source_record_hash"] == _sha256(
        run_dir / "evaluations" / "candidate_001" / "candidate_record.json"
    )
    assert entry["baseline_delta"] == -4.0
    assert entry["baseline_percent_delta"] == -10.0
    assert entry["seed_split"] == "search"
    assert entry["scenario"] == "baseline_structure"
    assert entry["kpi_metrics"]["fill_rate"] == 0.98
    assert all(
        not str(ref["path"]).startswith("artifacts/discovery/")
        for ref in pack.model_dump(mode="json")["source_artifact_refs"]
    )
    assert set(pack.redaction_audit.scanned_artifact_paths) == {
        ref.path for ref in pack.source_artifact_refs
    }


def test_candidate_evidence_run_relative_paths_preserve_hashes(tmp_path: Path) -> None:
    run_dir = tmp_path / "artifacts" / "discovery" / "relative_run"
    node = _write_candidate_attempt(run_dir, "candidate_002", path_mode="relative")

    result = _memory().build_and_write(
        run_dir=run_dir,
        nodes=[node],
        hidden_seed_ids=[],
        created_at=NOW,
    )

    pack = result.evidence_pack
    source_hashes = {ref.path: ref.hash for ref in pack.source_artifact_refs}
    assert source_hashes["evaluations/candidate_002/score.json"] == _sha256(
        run_dir / "evaluations" / "candidate_002" / "score.json"
    )
    assert source_hashes["evaluations/candidate_002/candidate_record.json"] == _sha256(
        run_dir / "evaluations" / "candidate_002" / "candidate_record.json"
    )


def test_candidate_evidence_directory_ref_fails_with_structured_finding(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "artifacts" / "discovery" / "bad_ref_run"
    node = _write_candidate_attempt(run_dir, "candidate_003", path_mode="relative")
    broken = node.model_copy(update={"score_path": "evaluations/candidate_003"})

    with pytest.raises(DiscoveryArtifactRefError) as exc_info:
        _memory().build_and_write(
            run_dir=run_dir,
            nodes=[broken],
            hidden_seed_ids=[],
            created_at=NOW,
        )

    assert exc_info.value.finding["code"] == "artifact_ref_is_directory"
    assert exc_info.value.finding["kind"] == "score"


def test_candidate_evidence_missing_baseline_or_kpi_anchor_fails_closed(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "artifacts" / "discovery" / "missing_anchor_run"
    node = _write_candidate_attempt(run_dir, "candidate_004", path_mode="relative")
    score_path = run_dir / "evaluations" / "candidate_004" / "score.json"
    payload = json.loads(score_path.read_text(encoding="utf-8"))
    payload["baseline_comparisons"] = []
    score_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    with pytest.raises(ValueError, match="missing required score/KPI/source anchors"):
        _memory().build_and_write(
            run_dir=run_dir,
            nodes=[node],
            hidden_seed_ids=[],
            created_at=NOW,
        )


def test_candidate_evidence_excludes_opaque_checkpoint_source_refs(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "artifacts" / "discovery" / "checkpoint_ref_run"
    node = _write_candidate_attempt(
        run_dir,
        "candidate_005",
        path_mode="relative",
        include_checkpoint=True,
    )

    result = _memory().build_and_write(
        run_dir=run_dir,
        nodes=[node],
        hidden_seed_ids=[999_991],
        created_at=NOW,
    )

    pack = result.evidence_pack.model_dump(mode="json")
    entry = _entry_for_candidate(pack, "candidate_005")
    ref_paths = {str(ref["path"]) for ref in pack["source_artifact_refs"]}
    entry_kinds = {str(ref["kind"]) for ref in entry["artifact_refs"]}

    assert "evaluations/candidate_005/checkpoints/checkpoint_000001.pt" not in ref_paths
    assert "checkpoint" not in entry_kinds

    record_path = run_dir / "evaluations" / "candidate_005" / "candidate_record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["artifact_paths"]["checkpoint_path"].endswith("checkpoint_000001.pt")
    assert record["checkpoint_hash"]


def _memory() -> CandidateEvidenceMemory:
    return CandidateEvidenceMemory(
        budget=DiscoveryContextBudgetConfig(
            max_items=8,
            max_chars_per_item=1600,
            max_total_chars=12000,
            max_bytes=64 * 1024,
        )
    )


def _write_candidate_attempt(
    run_dir: Path,
    candidate_id: str,
    *,
    path_mode: str,
    include_checkpoint: bool = False,
) -> RunnerNode:
    output = run_dir / "evaluations" / candidate_id
    output.mkdir(parents=True, exist_ok=True)
    candidate_path = run_dir / "candidates" / f"{candidate_id}.py"
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_path.write_text("CANDIDATE_METADATA = {}\n", encoding="utf-8")
    score_path = output / "score.json"
    record_path = output / "candidate_record.json"
    score_ref = _path_ref(run_dir, score_path, path_mode=path_mode)
    record_ref = _path_ref(run_dir, record_path, path_mode=path_mode)
    candidate_ref = _path_ref(run_dir, candidate_path, path_mode=path_mode)
    checkpoint_ref = None
    checkpoint_hash = None
    if include_checkpoint:
        checkpoint_path = output / "checkpoints" / "checkpoint_000001.pt"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_bytes(b"opaque checkpoint payload references hidden seed 999991")
        checkpoint_ref = _path_ref(run_dir, checkpoint_path, path_mode=path_mode)
        checkpoint_hash = _sha256(checkpoint_path)
    artifact_paths = {"score": score_ref, "candidate_snapshot": candidate_ref}
    if checkpoint_ref is not None:
        artifact_paths["checkpoint_path"] = checkpoint_ref
    record = CandidateRecord(
        candidate_id=f"eval_{candidate_id}",
        family="direct_policy",
        representation="no_order",
        policy_search_representation="no_order",
        hypothesis=f"{candidate_id} hypothesis",
        hashes=CandidateHashes(
            candidate_code=f"code_hash_{candidate_id}",
            candidate_config=f"config_hash_{candidate_id}",
            resolved_config=f"resolved_hash_{candidate_id}",
        ),
        mdp_declaration={},
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy", "candidate_config"],
        budgets=CandidateBudgets(timeout_sec=5, memory_bytes=-1, device="cpu"),
        prompt_summary="Promotion seed IDs are withheld.",
        checkpoint_path=checkpoint_ref,
        checkpoint_hash=checkpoint_hash,
        artifact_paths=artifact_paths,
    )
    score = DiscoveryScore(
        candidate_id=f"eval_{candidate_id}",
        status="passed",
        metrics={"mean_total_cost": 36.0, "fill_rate": 0.98},
        baseline_comparisons=[
            BaselineComparison(
                baseline_id="ss_policy_baseline",
                delta_mean_total_cost=-4.0,
                percent_delta_mean_total_cost=-10.0,
                common_random_numbers=True,
            )
        ],
        seed_split="search",
        scenario="baseline_structure",
        runtime_sec=1.0,
        peak_memory_bytes=1024,
        gates=[
            GateResult(
                name="search",
                runtime_sec=1.0,
                peak_memory_bytes=1024,
                status="passed",
            )
        ],
        hardware={"device": "cpu"},
        artifacts={"score": score_ref, "candidate_record": record_ref},
    )
    record_path.write_text(
        json.dumps(record.model_dump(mode="json"), sort_keys=True),
        encoding="utf-8",
    )
    score_path.write_text(
        json.dumps(score.model_dump(mode="json"), sort_keys=True),
        encoding="utf-8",
    )
    return RunnerNode(
        node_id=candidate_id,
        sequence=1,
        generation=0,
        candidate_ref=candidate_ref,
        source_kind="template",
        family="direct_policy",
        representation="no_order",
        policy_search_representation="no_order",
        mutation_kind="seed",
        diversity_key="no_order",
        hypothesis=f"{candidate_id} hypothesis",
        status="passed",
        primary_metric=36.0,
        evaluator_candidate_id=f"eval_{candidate_id}",
        score_path=score_ref,
        candidate_record_path=record_ref,
        run_dir=_path_ref(run_dir, output, path_mode=path_mode),
        runtime_sec=1.0,
        peak_memory_bytes=1024,
        expected_device="cpu",
    )


def _write_candidate_store(run_dir: Path, nodes: list[RunnerNode]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "candidate_store.json").write_text(
        json.dumps([node.model_dump(mode="json") for node in nodes], sort_keys=True),
        encoding="utf-8",
    )


def _path_ref(run_dir: Path, path: Path, *, path_mode: str) -> str:
    relative = path.relative_to(run_dir).as_posix()
    if path_mode == "legacy":
        return f"artifacts/discovery/{run_dir.name}/{relative}"
    if path_mode == "relative":
        return relative
    raise AssertionError(f"unknown path mode: {path_mode}")


def _entry_for_candidate(pack: dict, candidate_id: str) -> dict:
    for section in pack["sections"]:
        for entry in section["entries"]:
            if entry["candidate_id"] == candidate_id:
                return entry
    raise AssertionError(f"missing evidence entry for {candidate_id}")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
