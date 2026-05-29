"""Phase 1 discovery schema and artifact-store tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from inventory_lab.discovery.analysis import generate_final_findings_report
from inventory_lab.discovery.artifacts import (
    DiscoveryArtifactError,
    DiscoveryArtifactSeedLeakError,
    DiscoveryArtifactStore,
)
from inventory_lab.discovery.constants import (
    REQUIRED_REVIEW_AGENT_PROFILE,
    RUNTIME_NEUTRAL_CODING_PROFILE,
)
from inventory_lab.discovery.models import (
    AnalysisReport,
    BaselineComparison,
    BaselineEvidencePack,
    CandidateBudgets,
    CandidateHarnessManifest,
    CandidateHarnessRunRecord,
    CandidateHashes,
    CandidateRecord,
    CandidateWorkspaceOutputSummary,
    CodingTaskPacket,
    DiscoveryCandidateEvidenceRef,
    DiscoveryConsumerContract,
    DiscoveryContextBudgetReport,
    DiscoveryContextPack,
    DiscoveryEvidencePack,
    DiscoveryEvidenceSection,
    DiscoveryIdeaCatalogEntry,
    DiscoveryRedactionAudit,
    DiscoveryScore,
    DiscoverySourceArtifactRef,
    EvaluationGateResult,
    GateResult,
    IdeaRecord,
    ReviewRecord,
    SelectorDecision,
    SolutionDatabaseRecord,
)
from inventory_lab.discovery.runner import CandidateStore
from tests.regression.test_discovery_analysis import _analysis_run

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


def _source_artifact_ref() -> DiscoverySourceArtifactRef:
    return DiscoverySourceArtifactRef(
        artifact_id="ideas/index.jsonl",
        path="ideas/index.jsonl",
        kind="idea_index",
        hash="hash-index",
        candidate_visible=True,
        hash_basis="persisted_bytes",
    )


def _context_budget_report() -> DiscoveryContextBudgetReport:
    return DiscoveryContextBudgetReport(
        max_items=4,
        max_chars_per_item=512,
        max_total_chars=2048,
        max_bytes=4096,
        raw_source_count=5,
        included_count=4,
        omitted_count=1,
        emitted_chars=1200,
        emitted_bytes=1300,
        truncation_reason="max_items",
        inclusion_reason="top active idea summaries",
    )


def _redaction_audit() -> DiscoveryRedactionAudit:
    return DiscoveryRedactionAudit(
        hidden_seed_ids_absent=True,
        hidden_stress_paths_absent=True,
        promotion_per_seed_traces_absent=True,
        scanned_artifact_paths=["ideas/index.jsonl"],
    )


def test_final_findings_report_redaction_audit_blocks_leaky_source_artifacts(
    tmp_path: Path,
) -> None:
    run_dir = _analysis_run(tmp_path)
    summary_path = run_dir / "run_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["credential_probe"] = "Authorization: Bearer abcdefghijklmnop"
    summary["hidden_seed_probe"] = "promotion seed 999991"
    summary["hidden_stress_probe"] = "configs/hidden_stress/private.yaml"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    result = generate_final_findings_report(Path(summary["discovery_config"]), run_dir)

    assert result.report.classification == "blocked_artifact_contract"
    assert result.report.redaction_audit.status == "failed"
    assert result.report.redaction_audit.credentials_absent is False
    assert result.report.redaction_audit.hidden_seed_ids_absent is False
    assert result.report.redaction_audit.hidden_stress_paths_absent is False
    assert {finding["category"] for finding in result.report.redaction_audit.findings} >= {
        "credential_leak",
        "hidden_seed_leak",
        "hidden_path_leak",
    }
    serialized = result.report_path.read_text(encoding="utf-8")
    assert "abcdefghijklmnop" not in serialized
    assert "999991" not in serialized
    assert "hidden_stress/private" not in serialized


def _consumer_contract(*, citation_field: str) -> DiscoveryConsumerContract:
    return DiscoveryConsumerContract(
        allowed_consumers=["discover-plan-candidates", "discover-analyze"],
        fail_closed_requirements=[
            "reject missing context artifact",
            "reject failed redaction audit",
        ],
        required_downstream_citation_fields=[citation_field],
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
        expected_outputs={
            "candidate_file": "candidate.py",
            "candidate_metadata_file": "candidate_metadata.json",
        },
        artifact_output_dir="candidates/candidate_001",
        review_gate_requirements={"static_scan": True},
        evaluation_plan={"gate": "tiny_invariant_rollout"},
        governance_constraints={"no_simulator_semantic_changes": True},
        task_packet_hash="hash-task",
        prompt_hash="hash-prompt",
        input_artifact_hashes={"baseline_pack_001": "hash-pack"},
    )


def test_coding_task_packet_requires_context_pack_hash_citation() -> None:
    payload = _task_packet().model_dump(mode="json")
    payload["context_pack_ref"] = {
        "context_pack_artifact_id": "context/context_pack.json",
        "context_pack_id": "context_pack_001",
        "context_pack_hash": "hash-context-pack",
    }
    payload["input_artifact_hashes"] = {
        "context/context_pack.json": "persisted-file-byte-hash",
    }

    with pytest.raises(ValidationError, match="input_artifact_hashes must cite"):
        CodingTaskPacket.model_validate(payload)


def _candidate_harness_required_output_paths() -> dict[str, str]:
    return {
        "candidate_module": "candidate.py",
        "candidate_metadata": "candidate_metadata.json",
        "run_log": "run/candidate_harness.log",
        "file_hash_manifest": "run/file_hashes.json",
    }


def _candidate_harness_output_summary() -> CandidateWorkspaceOutputSummary:
    required_paths = _candidate_harness_required_output_paths()
    accepted_paths = [
        required_paths["candidate_module"],
        required_paths["candidate_metadata"],
        required_paths["run_log"],
        required_paths["file_hash_manifest"],
        "notes.md",
    ]
    return CandidateWorkspaceOutputSummary(
        output_summary_id="workspace_outputs_001",
        task_packet_id="task_001",
        prompt_hash="hash-prompt",
        input_artifact_hashes={"task_packets/task_001.json": "hash-task"},
        coding_agent_profile=RUNTIME_NEUTRAL_CODING_PROFILE,
        run_dir="artifacts/discovery/run_001",
        workspace_path="artifacts/discovery/run_001/workspaces/task_001",
        timeout_sec=300,
        command_template_hash="hash-command-template",
        redaction_status="passed",
        candidate_module_path=required_paths["candidate_module"],
        candidate_metadata_path=required_paths["candidate_metadata"],
        run_log_path=required_paths["run_log"],
        file_hash_manifest_path=required_paths["file_hash_manifest"],
        candidate_session_output_reference="candidate_harness/session_001.json",
        candidate_session_output_hash="hash-session-output",
        validation_intent={
            "review": "inventory-lab discover-review",
            "evaluation": "inventory-lab discover-evaluate",
        },
        accepted_output_paths=accepted_paths,
        output_hashes={
            required_paths["candidate_module"]: "hash-candidate",
            required_paths["candidate_metadata"]: "hash-metadata",
            required_paths["run_log"]: "hash-run-log",
            required_paths["file_hash_manifest"]: "hash-file-manifest",
            "notes.md": "hash-notes",
        },
        agent_runtime="deep_agents",
        graph_id="candidate_graph_001",
        backend_routes_hash="hash-backend-routes",
        permission_profile_hash="hash-permission-profile",
        virtual_workspace=True,
        filesystem_tool_access="built_in_filesystem_only",
    )


def _candidate_harness_manifest() -> CandidateHarnessManifest:
    required_paths = _candidate_harness_required_output_paths()
    return CandidateHarnessManifest(
        manifest_id="candidate_harness_job_001",
        created_at=NOW,
        task_packet_id="task_001",
        prompt_hash="hash-prompt",
        input_artifact_hashes={"task_packets/task_001.json": "hash-task"},
        coding_agent_profile=RUNTIME_NEUTRAL_CODING_PROFILE,
        run_dir="artifacts/discovery/run_001",
        workspace_path="artifacts/discovery/run_001/workspaces/task_001",
        timeout_sec=300,
        command_template_hash="hash-command-template",
        redaction_status="passed",
        required_outputs=required_paths,
        allowed_output_paths=[*required_paths.values(), "notes.md"],
        output_hashes={"prompt.md": "hash-prompt-artifact"},
        validation_intent={
            "review": "inventory-lab discover-review",
            "evaluation": "inventory-lab discover-evaluate",
        },
        agent_runtime="deep_agents",
        graph_id="candidate_graph_001",
        backend_routes_hash="hash-backend-routes",
        permission_profile_hash="hash-permission-profile",
        virtual_workspace=True,
        filesystem_tool_access="built_in_filesystem_only",
    )


def _candidate_harness_run_record() -> CandidateHarnessRunRecord:
    summary = _candidate_harness_output_summary()
    return CandidateHarnessRunRecord(
        run_record_id="candidate_harness_run_001",
        manifest_id="candidate_harness_job_001",
        task_packet_id=summary.task_packet_id,
        prompt_hash=summary.prompt_hash,
        input_artifact_hashes=summary.input_artifact_hashes,
        coding_agent_profile=summary.coding_agent_profile,
        run_dir=summary.run_dir,
        workspace_path=summary.workspace_path,
        timeout_sec=summary.timeout_sec,
        command_template_hash=summary.command_template_hash,
        redaction_status=summary.redaction_status,
        status="succeeded",
        started_at=NOW,
        completed_at=NOW,
        exit_code=0,
        run_log_path=summary.run_log_path,
        file_hash_manifest_path=summary.file_hash_manifest_path,
        candidate_session_output_reference=summary.candidate_session_output_reference,
        candidate_session_output_hash=summary.candidate_session_output_hash,
        validation_intent=summary.validation_intent,
        accepted_output_paths=summary.accepted_output_paths,
        output_hashes=summary.output_hashes,
        output_summary=summary,
        agent_runtime=summary.agent_runtime,
        graph_id=summary.graph_id,
        backend_routes_hash=summary.backend_routes_hash,
        permission_profile_hash=summary.permission_profile_hash,
        virtual_workspace=summary.virtual_workspace,
        filesystem_tool_access=summary.filesystem_tool_access,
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
        review_agent_profile=REQUIRED_REVIEW_AGENT_PROFILE,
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
        (
            "candidate_harness/jobs/candidate_harness_job_001.json",
            _candidate_harness_manifest(),
            CandidateHarnessManifest,
        ),
        (
            "candidate_harness/runs/candidate_harness_run_001.json",
            _candidate_harness_run_record(),
            CandidateHarnessRunRecord,
        ),
        (
            "candidate_harness/runs/candidate_harness_run_001_outputs.json",
            _candidate_harness_output_summary(),
            CandidateWorkspaceOutputSummary,
        ),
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


def test_discovery_evidence_pack_schema_is_hash_addressed_budgeted_and_redacted() -> None:
    section = DiscoveryEvidenceSection(
        section_id="elites",
        section_type="elites",
        entries=[{"candidate_id": "candidate_001", "summary": "lower cost"}],
        inclusion_reason="best search score",
        source_score_hashes={"evaluations/candidate_001/score.json": "hash-score"},
        source_record_hashes={"candidates/candidate_001.json": "hash-record"},
    )

    pack = DiscoveryEvidencePack(
        evidence_pack_id="evidence_pack_001",
        evidence_pack_hash="hash-evidence-pack",
        created_at=NOW,
        source_artifact_refs=[_source_artifact_ref()],
        sections=[section],
        budget_report={"elites": _context_budget_report()},
        redaction_audit=_redaction_audit(),
        consumer_contract=_consumer_contract(citation_field="evidence_pack_hash"),
    )

    assert pack.schema_version == 1
    assert pack.hash_basis == "canonical_json"
    assert pack.redaction_audit.hidden_seed_ids_absent is True
    assert pack.budget_report["elites"].omitted_count == 1


def test_discovery_evidence_pack_requires_downstream_hash_citation() -> None:
    payload = {
        "evidence_pack_id": "evidence_pack_001",
        "evidence_pack_hash": "hash-evidence-pack",
        "created_at": NOW,
        "source_artifact_refs": [_source_artifact_ref().model_dump(mode="json")],
        "sections": [
            DiscoveryEvidenceSection(
                section_id="failures",
                section_type="failures",
                entries=[],
                inclusion_reason="interesting failures",
            ).model_dump(mode="json")
        ],
        "budget_report": {"failures": _context_budget_report().model_dump(mode="json")},
        "redaction_audit": _redaction_audit().model_dump(mode="json"),
        "consumer_contract": _consumer_contract(citation_field="context_pack_hash").model_dump(
            mode="json"
        ),
    }

    with pytest.raises(ValidationError, match="evidence_pack_hash citation"):
        DiscoveryEvidencePack.model_validate(payload)


def test_discovery_context_pack_schema_is_hash_addressed_budgeted_and_redacted() -> None:
    pack = DiscoveryContextPack(
        context_pack_id="context_pack_001",
        context_pack_hash="hash-context-pack",
        created_at=NOW,
        source_artifact_refs=[_source_artifact_ref()],
        idea_catalog=[
            DiscoveryIdeaCatalogEntry(
                idea_id="idea_001",
                lifecycle_status="proposed",
                catalog_visibility="active",
                inclusion_reason="active idea from live index",
                omitted_count=0,
                full_record_hash="hash-idea",
                full_record_path="ideas/idea_001.json",
                compact_summary_hash="hash-idea-summary",
            )
        ],
        candidate_evidence=[
            DiscoveryCandidateEvidenceRef(
                evidence_pack_id="evidence_pack_001",
                evidence_pack_hash="hash-evidence-pack",
                section_id="elites",
                section_type="elites",
                inclusion_reason="strongest candidate evidence",
                omitted_count_summary={"elites": 0},
                source_score_hashes={"evaluations/candidate_001/score.json": "hash-score"},
                source_record_hashes={"candidates/candidate_001.json": "hash-record"},
            )
        ],
        budget_report={"idea_catalog": _context_budget_report()},
        redaction_audit=_redaction_audit(),
        consumer_contract=_consumer_contract(citation_field="context_pack_hash"),
    )

    assert pack.schema_version == 1
    assert pack.hash_basis == "canonical_json"
    assert pack.idea_catalog[0].catalog_visibility == "active"
    assert pack.candidate_evidence[0].evidence_pack_hash == "hash-evidence-pack"


def test_discovery_context_pack_fails_closed_on_redaction_or_citation_gaps() -> None:
    payload = DiscoveryContextPack(
        context_pack_id="context_pack_001",
        context_pack_hash="hash-context-pack",
        created_at=NOW,
        source_artifact_refs=[_source_artifact_ref()],
        idea_catalog=[
            DiscoveryIdeaCatalogEntry(
                idea_id="idea_001",
                lifecycle_status="proposed",
                catalog_visibility="active",
                inclusion_reason="active idea from live index",
                omitted_count=0,
                full_record_hash="hash-idea",
                full_record_path="ideas/idea_001.json",
                compact_summary_hash="hash-idea-summary",
            )
        ],
        budget_report={"idea_catalog": _context_budget_report()},
        redaction_audit=_redaction_audit(),
        consumer_contract=_consumer_contract(citation_field="context_pack_hash"),
    ).model_dump(mode="json")

    missing_hash_citation = dict(payload)
    missing_hash_citation["consumer_contract"] = _consumer_contract(
        citation_field="evidence_pack_hash"
    ).model_dump(mode="json")
    with pytest.raises(ValidationError, match="context_pack_hash citation"):
        DiscoveryContextPack.model_validate(missing_hash_citation)

    failed_redaction = dict(payload)
    failed_redaction["redaction_audit"] = dict(payload["redaction_audit"])
    failed_redaction["redaction_audit"]["hidden_seed_ids_absent"] = False
    with pytest.raises(ValidationError):
        DiscoveryContextPack.model_validate(failed_redaction)


def test_candidate_harness_manifest_requires_redacted_allowlisted_outputs() -> None:
    failed_redaction = _candidate_harness_manifest().model_dump(mode="json")
    failed_redaction["redaction_status"] = "failed"
    with pytest.raises(ValidationError, match="redaction_status='failed'"):
        CandidateHarnessManifest.model_validate(failed_redaction)

    missing_output = _candidate_harness_manifest().model_dump(mode="json")
    del missing_output["required_outputs"]["candidate_metadata"]
    with pytest.raises(ValidationError, match="required_outputs missing keys"):
        CandidateHarnessManifest.model_validate(missing_output)

    pre_run_manifest = _candidate_harness_manifest().model_dump(mode="json")
    pre_run_manifest["redaction_status"] = "not_scanned"
    pre_run_manifest["output_hashes"] = {}
    validated_pre_run = CandidateHarnessManifest.model_validate(pre_run_manifest)
    assert validated_pre_run.redaction_status == "not_scanned"
    assert validated_pre_run.output_hashes == {}

    pre_run_claiming_passed = _candidate_harness_manifest().model_dump(mode="json")
    pre_run_claiming_passed["output_hashes"] = {}
    with pytest.raises(ValidationError, match="pre-run candidate harness manifests"):
        CandidateHarnessManifest.model_validate(pre_run_claiming_passed)

    unscanned_finalized_manifest = _candidate_harness_manifest().model_dump(mode="json")
    unscanned_finalized_manifest["redaction_status"] = "not_scanned"
    with pytest.raises(ValidationError, match="finalized candidate harness manifests"):
        CandidateHarnessManifest.model_validate(unscanned_finalized_manifest)

    escape_path = _candidate_harness_manifest().model_dump(mode="json")
    escape_path["allowed_output_paths"].append("../escape.py")
    with pytest.raises(ValidationError, match="relative artifact path"):
        CandidateHarnessManifest.model_validate(escape_path)

    bad_profile = _candidate_harness_manifest().model_dump(mode="json")
    bad_profile["coding_agent_profile"] = "gpt-5.5"
    with pytest.raises(ValidationError, match="coding_agent_profile"):
        CandidateHarnessManifest.model_validate(bad_profile)


def test_review_record_requires_required_review_agent_profile() -> None:
    payload = _review_record().model_dump(mode="json")
    assert payload["review_agent_profile"] == REQUIRED_REVIEW_AGENT_PROFILE

    payload["review_agent_profile"] = "gpt-5.5"
    with pytest.raises(ValidationError, match="review_agent_profile"):
        ReviewRecord.model_validate(payload)


def test_candidate_harness_output_summary_requires_hashes_for_required_outputs() -> None:
    payload = _candidate_harness_output_summary().model_dump(mode="json")
    del payload["output_hashes"][payload["candidate_module_path"]]

    with pytest.raises(ValidationError, match="missing hash"):
        CandidateWorkspaceOutputSummary.model_validate(payload)


def test_candidate_harness_run_record_success_requires_matching_output_summary() -> None:
    missing_summary = _candidate_harness_run_record().model_dump(mode="json")
    missing_summary["output_summary"] = None
    with pytest.raises(ValidationError, match="require output_summary"):
        CandidateHarnessRunRecord.model_validate(missing_summary)

    mismatched_summary = _candidate_harness_run_record().model_dump(mode="json")
    mismatched_summary["output_summary"]["task_packet_id"] = "task_other"
    with pytest.raises(ValidationError, match="output_summary does not match"):
        CandidateHarnessRunRecord.model_validate(mismatched_summary)


def test_candidate_harness_artifacts_scan_for_hidden_seed_leaks(tmp_path: Path) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    leaking = _candidate_harness_manifest().model_copy(
        update={"validation_intent": {"summary": "do not expose hidden seed 999991"}}
    )

    with pytest.raises(DiscoveryArtifactSeedLeakError, match="999991"):
        store.write_json(
            "candidate_harness/jobs/candidate_harness_job_001.json",
            leaking,
            scan_for_seed_leaks=True,
            hidden_seed_ids=[999991],
        )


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
