"""Phase 1 discovery schema and artifact-store tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from inventory_lab.discovery.artifacts import (
    DiscoveryArtifactError,
    DiscoveryArtifactSeedLeakError,
    DiscoveryArtifactStore,
)
from inventory_lab.discovery.models import (
    AnalysisReport,
    BaselineComparison,
    BaselineEvidencePack,
    CandidateBudgets,
    CandidateHashes,
    CandidateRecord,
    CodingTaskPacket,
    DiscoveryScore,
    EvaluationGateResult,
    GateResult,
    IdeaRecord,
    ReviewRecord,
    SelectorDecision,
    SolutionDatabaseRecord,
)
from inventory_lab.discovery.runner import CandidateStore

NOW = "2026-05-06T00:00:00+00:00"


def _baseline_comparison() -> BaselineComparison:
    return BaselineComparison(
        baseline_id="ss_policy_ts1",
        delta_mean_total_cost=-1.0,
        percent_delta_mean_total_cost=-2.5,
        common_random_numbers=True,
    )


def _gate_result() -> GateResult:
    return GateResult(
        name="static_scan",
        runtime_sec=0.0,
        peak_memory_bytes=0,
        status="passed",
        details={"kind": "static_scan"},
    )


def _baseline_pack() -> BaselineEvidencePack:
    return BaselineEvidencePack(
        baseline_pack_id="baseline_pack_001",
        created_at=NOW,
        objective={"primary_metric": "mean_total_cost"},
        constraints={"mutation_surface": ["candidate_policy"]},
        scenario="test_structure_1",
        scenario_config_snapshot_path="baseline/resolved_config.json",
        baseline_policy_ref="configs/policies/ss_policy_ts1.yaml",
        baseline_policy_kind="ss_policy",
        allowed_mutation_surface=["candidate_policy", "candidate_config"],
        evaluation_budget={"num_envs": 2, "episode_horizon": 2},
        seed_split_summaries={"search": {"seed_count": 2}},
        metrics={"mean_total_cost": 10.0},
        component_kpis={"fill_rate": 1.0},
        baseline_comparisons=[_baseline_comparison()],
        gate_results=[_gate_result()],
        hardware={"device": "cpu"},
        commands=[{"argv": ["inventory-lab", "discover-baseline"]}],
        artifact_paths={"score": "baseline/score.json"},
        baseline_policy_hash="hash-baseline",
        resolved_config_hash="hash-config",
        score_hash="hash-score",
        pack_hash="hash-pack",
        known_limitations=["TS1 baseline calibration pending."],
    )


def _idea_record(*, mechanism: str = "reduce downstream stockout risk") -> IdeaRecord:
    return IdeaRecord(
        idea_id="idea_001",
        created_at=NOW,
        source="baseline_pack_001",
        mechanism=mechanism,
        expected_kpi_impact={"mean_total_cost": "decrease"},
        novelty_diversity_tag="policy_representation",
        risk="medium",
        mutation_surface=["candidate_policy"],
        prior_evidence_artifact_ids=["baseline_pack_001"],
        evaluation_cost_estimate={"gate": "search"},
        status="proposed",
        idea_hash="hash-idea",
    )


def _task_packet() -> CodingTaskPacket:
    return CodingTaskPacket(
        task_packet_id="task_001",
        created_at=NOW,
        prompt_id="prompt_001",
        idea_ids=["idea_001"],
        selector_decision_id="selector_001",
        baseline_pack_id="baseline_pack_001",
        allowed_mutation_surface=["candidate_policy"],
        candidate_api_contract={"action_shape": "(B, |F|)"},
        candidate_metadata_template={"family": "direct_policy"},
        expected_outputs={"candidate_file": "candidate.py"},
        artifact_output_dir="candidates/candidate_001",
        review_gate_requirements={"static_scan": True},
        evaluation_plan={"gate": "tiny_invariant_rollout"},
        governance_constraints={"no_simulator_semantic_changes": True},
        task_packet_hash="hash-task",
        prompt_hash="hash-prompt",
        input_artifact_hashes={"baseline_pack_001": "hash-pack"},
    )


def _review_record() -> ReviewRecord:
    return ReviewRecord(
        review_id="review_001",
        created_at=NOW,
        candidate_id="candidate_001",
        task_packet_id="task_001",
        review_status="accepted",
        check_results={"static_scan": "passed"},
        failure_categories=[],
        candidate_metadata_complete=True,
        no_simulator_semantic_changes=True,
        no_evaluator_loopholes=True,
        no_hidden_seed_access=True,
        no_hidden_cpu_sync=True,
        side_effect_boundary_status="candidate_artifact_dir_only",
        reviewed_artifact_paths={"candidate": "candidates/candidate.py"},
        candidate_code_hash="hash-code",
        candidate_config_hash="hash-config",
        metadata_hash="hash-metadata",
        review_hash="hash-review",
    )


def _gate_artifact() -> EvaluationGateResult:
    return EvaluationGateResult(
        gate_result_id="gate_001",
        candidate_id="candidate_001",
        gate_name="tiny_invariant_rollout",
        gate_kind="toy_invariant_rollout",
        status="passed",
        seed_split="search",
        scenario="baseline_structure",
        primary_metric="mean_total_cost",
        metrics={"mean_total_cost": 9.0},
        component_kpis={"fill_rate": 1.0},
        baseline_comparisons=[_baseline_comparison()],
        runtime_sec=0.1,
        peak_memory_bytes=0,
        hardware={"device": "cpu"},
        artifact_paths={"score": "evaluations/candidate_001/score.json"},
        gate_config_hash="hash-gate",
        resolved_config_hash="hash-config",
        score_hash="hash-score",
        candidate_record_hash="hash-record",
        common_random_numbers=True,
    )


def _analysis_report() -> AnalysisReport:
    return AnalysisReport(
        analysis_report_id="analysis_001",
        created_at=NOW,
        candidate_id="candidate_001",
        hypothesis="candidate improves ordering timing",
        implementation_summary="candidate-local policy change only",
        mdp_effects_declaration={"declared_changes": []},
        baseline_comparison={"delta_mean_total_cost": -1.0},
        kpi_movement={"fill_rate": "unchanged"},
        statistical_reproducibility_notes="search split only",
        guardrail_status="passed",
        runtime_memory={"runtime_sec": 0.1, "peak_memory_bytes": 0},
        failure_modes=[],
        mechanism_plausibility="plausible",
        candidate_status="search_win",
        credible_scientific_improvement=False,
        artifact_citations=["gate_001"],
        analysis_hash="hash-analysis",
        input_score_hashes={"gate_001": "hash-score"},
        input_review_hash="hash-review",
        candidate_record_hash="hash-record",
    )


def _solution_record() -> SolutionDatabaseRecord:
    return SolutionDatabaseRecord(
        solution_record_id="solution_001",
        candidate_id="candidate_001",
        candidate_status="search_win",
        family="direct_policy",
        representation="centralized_mlp",
        hypothesis="candidate improves ordering timing",
        idea_ids=["idea_001"],
        lineage={"parent_ids": []},
        prompt_ids=["prompt_001"],
        task_packet_id="task_001",
        review_record_ids=["review_001"],
        evaluation_gate_result_ids=["gate_001"],
        analysis_report_ids=["analysis_001"],
        code_config_hashes={"candidate_code": "hash-code"},
        artifact_paths={"candidate": "candidates/candidate.py"},
        seed_redacted_summary={"promotion_seed_ids_visible": False},
        created_at=NOW,
        updated_at=NOW,
        record_hash="hash-solution",
    )


def _selector_decision() -> SelectorDecision:
    return SelectorDecision(
        selector_decision_id="selector_001",
        created_at=NOW,
        input_artifact_ids=["baseline_pack_001"],
        candidate_pool_snapshot_id="pool_001",
        exploration_weight=0.4,
        exploitation_weight=0.6,
        selected_idea_ids=["idea_001"],
        selected_candidate_ids=[],
        rationale="select one low-cost policy idea",
        diversity_coverage={"policy_representation": 1},
        pareto_context={},
        near_miss_context={},
        interesting_failure_context={},
        user_preferences={},
        next_actions=["write_task_packet"],
        input_pool_hash="hash-pool",
        decision_hash="hash-decision",
    )


def test_phase1_records_round_trip_through_json_store(tmp_path: Path) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    records = [
        ("baseline/baseline_evidence_pack.json", _baseline_pack(), BaselineEvidencePack),
        ("ideas/idea_001.json", _idea_record(), IdeaRecord),
        ("task_packets/task_001.json", _task_packet(), CodingTaskPacket),
        ("reviews/review_001.json", _review_record(), ReviewRecord),
        ("evaluations/candidate_001/gates/gate_001.json", _gate_artifact(), EvaluationGateResult),
        ("analysis/candidate_001/analysis_report.json", _analysis_report(), AnalysisReport),
        ("selector/selector_decision_001.json", _selector_decision(), SelectorDecision),
    ]

    for relative_path, record, model_type in records:
        store.write_json(relative_path, record, scan_for_seed_leaks=True, hidden_seed_ids=[999991])
        loaded = store.read_json(relative_path, model_type)
        assert loaded.model_dump(mode="json") == record.model_dump(mode="json")


def test_solution_database_jsonl_round_trip_and_seed_scan(tmp_path: Path) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    record = _solution_record()

    store.append_jsonl(
        "solution_database.jsonl",
        record,
        scan_for_seed_leaks=True,
        hidden_seed_ids=[999991],
    )

    loaded = store.read_jsonl("solution_database.jsonl", SolutionDatabaseRecord)
    assert [item.model_dump(mode="json") for item in loaded] == [record.model_dump(mode="json")]


def test_solution_database_preserves_failed_and_rejected_candidates(tmp_path: Path) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    review_rejected = _solution_record().model_copy(
        update={
            "solution_record_id": "solution_review_rejected",
            "candidate_id": "candidate_review_rejected",
            "candidate_status": "review_rejected",
            "failure_category": "static_check_failed",
            "record_hash": "hash-review-rejected",
        }
    )
    static_failed = _solution_record().model_copy(
        update={
            "solution_record_id": "solution_static_failed",
            "candidate_id": "candidate_static_failed",
            "candidate_status": "static_failed",
            "failure_category": "hidden_cpu_sync",
            "record_hash": "hash-static-failed",
        }
    )

    store.append_jsonl("solution_database.jsonl", review_rejected)
    store.append_jsonl("solution_database.jsonl", static_failed)

    loaded = store.read_jsonl("solution_database.jsonl", SolutionDatabaseRecord)
    assert [record.candidate_status for record in loaded] == [
        "review_rejected",
        "static_failed",
    ]
    assert [record.failure_category for record in loaded] == [
        "static_check_failed",
        "hidden_cpu_sync",
    ]


def test_ideas_remain_separate_from_candidate_records() -> None:
    payload = _idea_record().model_dump(mode="json")
    payload["candidate_id"] = "candidate_001"

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        IdeaRecord.model_validate(payload)


def test_artifact_store_rejects_hidden_seed_leaks(tmp_path: Path) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    leaking = _idea_record(mechanism="uses hidden promotion seed 999991")

    with pytest.raises(DiscoveryArtifactSeedLeakError, match="999991"):
        store.write_json(
            "ideas/idea_001.json",
            leaking,
            scan_for_seed_leaks=True,
            hidden_seed_ids=[999991],
        )

    assert not (tmp_path / "ideas" / "idea_001.json").exists()


def test_artifact_store_rejects_escape_paths(tmp_path: Path) -> None:
    store = DiscoveryArtifactStore(tmp_path)

    with pytest.raises(DiscoveryArtifactError, match="relative"):
        store.write_json("../escape.json", _idea_record())


def test_phase1_models_forbid_unknown_fields() -> None:
    payload = _idea_record().model_dump(mode="json")
    payload["unexpected"] = "not allowed"

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        IdeaRecord.model_validate(payload)


def test_existing_score_record_and_runner_artifacts_still_load(tmp_path: Path) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    score = DiscoveryScore(
        candidate_id="candidate_001",
        status="passed",
        metrics={"mean_total_cost": 0.0},
        seed_split="search",
        scenario="baseline_structure",
        runtime_sec=0.0,
        peak_memory_bytes=0,
    )
    candidate_record = CandidateRecord(
        candidate_id="candidate_001",
        family="direct_policy",
        representation="no_order",
        policy_search_representation="direct_policy",
        hypothesis="compatibility record",
        hashes=CandidateHashes(
            candidate_code="hash-code",
            candidate_config="hash-config",
            resolved_config="hash-resolved",
        ),
        mdp_declaration={},
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy"],
        budgets=CandidateBudgets(timeout_sec=5, memory_bytes=-1, device="cpu"),
        prompt_summary="Promotion seed IDs are withheld.",
    )

    store.write_json("evaluations/candidate_001/score.json", score)
    store.write_json("evaluations/candidate_001/candidate_record.json", candidate_record)

    assert store.read_json("evaluations/candidate_001/score.json", DiscoveryScore) == score
    assert (
        store.read_json("evaluations/candidate_001/candidate_record.json", CandidateRecord)
        == candidate_record
    )

    candidate_store_payload = [
        {
            "schema_version": 1,
            "node_id": "node_001",
            "sequence": 0,
            "generation": 0,
            "candidate_ref": "builtin:no_order",
            "source_kind": "builtin",
            "family": "direct_policy",
            "representation": "no_order",
            "policy_search_representation": "direct_policy",
            "mutation_kind": "seed",
            "parent_ids": [],
            "diversity_key": "direct_policy:no_order",
            "hypothesis": "compatibility node",
            "status": "generated",
        }
    ]
    (tmp_path / "candidate_store.json").write_text(
        json.dumps(candidate_store_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    candidate_store = CandidateStore(tmp_path)
    assert candidate_store.nodes[0].node_id == "node_001"
