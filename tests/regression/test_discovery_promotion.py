"""Champion promotion package and human-gate tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from inventory_lab.discovery.agent_runtime import AgentWorkflowExecutionResult
from inventory_lab.discovery.analysis import generate_final_findings_report
from inventory_lab.discovery.experiment_tree import ExperimentTreeNode, ExperimentTreeStore
from inventory_lab.discovery.models import (
    AnalysisReport,
    CandidateBudgets,
    CandidateHashes,
    CandidateRecord,
    SolutionDatabaseRecord,
)
from inventory_lab.discovery.promotion import (
    AgentArtifactRef,
    PromotionArtifactPreflightError,
    PromotionArtifactStaleError,
    _promotion_agent_input_artifact_refs,
    _promotion_artifact_ref_findings,
    _promotion_input_artifact_ids,
    build_champion_promotion_package,
    collect_agent_promotion_result,
    load_champion_promotion_artifact,
)
from inventory_lab.discovery.runner import CandidateStore, RunnerNode
from inventory_lab.discovery.selector import (
    PromotionEligibilitySelectionError,
    select_promotion_review_candidate,
    select_ts2_finalist_candidate,
)
from tests.regression.deep_agents_fixtures import MockAgentExecutor


def _write_yaml(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _seed_bundle(
    tmp_path: Path,
    *,
    name: str,
    split: str,
    visible: bool,
    seeds: list[int],
) -> Path:
    return _write_yaml(
        tmp_path / f"{name}.yaml",
        {
            "name": name,
            "split": split,
            "candidate_visible": visible,
            "common_random_numbers": True,
            "deterministic_stream_replay": True,
            "seed_ids": seeds,
            "num_envs": 1,
            "episode_horizon": 1,
        },
    )


def _discovery_config(tmp_path: Path) -> Path:
    search = _seed_bundle(
        tmp_path,
        name="search_test",
        split="search",
        visible=True,
        seeds=[11],
    )
    validation = _seed_bundle(
        tmp_path,
        name="validation_test",
        split="validation",
        visible=True,
        seeds=[33],
    )
    promotion = _seed_bundle(
        tmp_path,
        name="hidden_promotion_test",
        split="promotion",
        visible=False,
        seeds=[999_991, 999_992],
    )
    return _write_yaml(
        tmp_path / "discovery_promotion.yaml",
        {
            "name": "discovery_promotion_test",
            "schema_version": 1,
            "artifact_root": "artifacts/discovery",
            "target": {
                "scenario": "baseline_structure",
                "experiment": "configs/experiments/baseline_experiment.yaml",
                "primary_metric": "mean_total_cost",
            },
            "candidate": {
                "family": "direct_policy",
                "representations": ["no_order"],
                "action_shape": "(B, 37)",
                "allowed_imports": ["torch"],
                "mutation_scope": ["candidate_policy", "candidate_config"],
            },
            "seeds": {
                "search": str(search),
                "validation": str(validation),
                "promotion": str(promotion),
                "common_random_numbers": True,
            },
            "gates": [
                {
                    "name": "static_scan",
                    "seed_split": "search",
                    "budget": {
                        "timeout_sec": 5,
                        "memory_bytes": -1,
                        "device": "cpu",
                    },
                },
                {
                    "name": "held_out_promotion",
                    "kind": "held_out_promotion",
                    "seed_split": "promotion",
                    "budget": {
                        "timeout_sec": 60,
                        "memory_bytes": -1,
                        "device": "cpu",
                        "num_envs": 1,
                        "episode_horizon": 1,
                    },
                },
            ],
        },
    )


def test_promotion_package_writes_blocked_state_for_missing_promotion_stage_evidence(
    tmp_path: Path,
) -> None:
    run_dir, candidate_id = _promotion_run(tmp_path, held_out=False)
    executor = _NoStartAgentExecutor()

    result = build_champion_promotion_package(
        run_dir,
        candidate_node_id=candidate_id,
        agent_executor=executor,
    )

    assert executor.called is False
    assert result.agent_result is None
    assert result.artifact.status == "blocked"
    assert result.artifact.approval_status == "not_approved"
    assert {finding.category for finding in result.artifact.blocker_findings} >= {
        "promotion_input_missing_promotion_stage_evidence",
        "missing_promotion_stage_evidence",
    }


def test_promotion_package_writes_review_ready_pr_body(tmp_path: Path) -> None:
    run_dir, candidate_id = _promotion_run(tmp_path, held_out=True)

    result = build_champion_promotion_package(
        run_dir,
        candidate_node_id=candidate_id,
        validation_commands=[
            "uv run python -m pytest tests/regression/test_discovery_promotion.py"
        ],
        risks=["Operator must verify champion artifact paths before opening the PR."],
        agent_executor=MockAgentExecutor(),
    )

    assert result.output_dir == run_dir / candidate_id
    assert result.agent_result is not None
    assert result.agent_result.output_artifact_ids == [
        f"{candidate_id}/promotion_draft.json",
        "agent_trace",
    ]
    promotion_trace_refs = result.agent_result.traces[0].telemetry["promotion_input_artifacts"]
    assert [ref["artifact_id"] for ref in promotion_trace_refs] == (
        result.agent_result.traces[0].input_artifact_ids
    )
    assert all(not Path(ref["artifact_id"]).is_absolute() for ref in promotion_trace_refs)
    assert all(ref["hash"] and len(ref["hash"]) == 64 for ref in promotion_trace_refs)
    assert all(ref["hash_basis"] == "persisted_bytes" for ref in promotion_trace_refs)
    assert all(ref["candidate_visible"] is False for ref in promotion_trace_refs)
    assert result.artifact.status == "needs_human_review"
    review = json.loads(result.review_artifact_path.read_text(encoding="utf-8"))
    assert review["human_review_required"] is True
    assert review["human_decision_required"] is True
    assert review["approval_authority"] == "explicit_human_decision_only"
    assert review["automation_approval_allowed"] is False
    assert review["promotion_contract_version"] == "promotion_artifact_contract.v1"
    assert len(review["producer_state_hash"]) == 64
    assert review["deterministic_status"] == "needs_human_review"
    assert review["promotion_criteria_status"] == "passed"
    assert review["approval_status"] == "human_review_pending"
    assert review["selector_preflight"]["eligible"] is True
    assert review["blocker_findings"] == []
    assert review["source_score_paths"] == [f"evaluations/{candidate_id}/score.json"]
    assert review["source_artifact_refs"]
    assert all(not Path(ref["path"]).is_absolute() for ref in review["source_artifact_refs"])
    assert all(ref["hash"] and len(ref["hash"]) == 64 for ref in review["source_artifact_refs"])
    assert review["kpi_deltas"]["ss_policy_baseline.delta_mean_total_cost"] == -5.0
    assert review["seed_policy"]["held_out_promotion_evidence_present"] is True
    assert review["mdp_effects"]["declared_changes"] == []
    assert load_champion_promotion_artifact(result.review_artifact_path) == result.artifact

    pr_body = result.pr_body_path.read_text(encoding="utf-8")
    for section in (
        "Algorithm Summary",
        "MDP Effects",
        "Evidence And Seed Policy",
        "Baselines And KPIs",
        "Runtime And Memory",
        "Ablations And Replication",
        "Validation Commands",
        "Failure Modes And Risks",
    ):
        assert section in pr_body
    assert "delta_mean_total_cost=-5.0" in pr_body
    assert "Human decision required before acceptance: yes" in pr_body
    assert "Automation approval allowed: no" in pr_body
    assert "Promotion seed IDs: hidden and redacted" in pr_body
    assert "999991" not in pr_body


def test_allow_blocked_path_keeps_worse_candidate_ineligible_with_deterministic_state(
    tmp_path: Path,
) -> None:
    run_dir, candidate_id = _promotion_run(
        tmp_path,
        held_out=True,
        configured_baseline_delta=12.5,
    )
    executor = _NoStartAgentExecutor()

    result = build_champion_promotion_package(
        run_dir,
        candidate_node_id=candidate_id,
        agent_executor=executor,
    )

    assert executor.called is False
    assert result.agent_result is None
    assert result.artifact.status == "blocked"
    assert result.artifact.deterministic_status == "blocked"
    assert result.artifact.promotion_criteria_status == "blocked"
    assert result.artifact.approval_status == "not_approved"
    assert result.artifact.selector_preflight["eligible"] is False
    assert result.artifact.source_score_paths == [f"evaluations/{candidate_id}/score.json"]
    assert result.artifact.kpi_deltas["ss_policy_baseline.delta_mean_total_cost"] == 12.5
    assert {finding.category for finding in result.artifact.blocker_findings} >= {
        "promotion_input_missing_held_out_baseline_improvement",
        "missing_held_out_baseline_improvement",
    }
    review = json.loads(result.review_artifact_path.read_text(encoding="utf-8"))
    assert review["status"] == "blocked"
    assert review["blocker_findings"]
    assert review["source_artifact_refs"]
    assert all(ref["hash"] and len(ref["hash"]) == 64 for ref in review["source_artifact_refs"])
    with pytest.raises(PromotionEligibilitySelectionError):
        select_promotion_review_candidate(run_dir)


def test_final_findings_report_reports_blocked_promotion_package_status(
    tmp_path: Path,
) -> None:
    run_dir, candidate_id = _promotion_run(
        tmp_path,
        held_out=True,
        configured_baseline_delta=12.5,
    )
    package = build_champion_promotion_package(
        run_dir,
        candidate_node_id=candidate_id,
        agent_executor=_NoStartAgentExecutor(),
    )
    config_path = Path(
        json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))["discovery_config"]
    )

    result = generate_final_findings_report(config_path, run_dir)

    assert package.artifact.status == "blocked"
    assert result.report.promotion_package.status == "blocked"
    assert result.report.promotion_package.candidate_node_id == candidate_id
    assert {ref.kind for ref in result.report.promotion_package.artifact_refs} >= {
        "champion_review",
        "champion_pr",
    }


def test_pre_contract_champion_review_is_quarantined_on_load(tmp_path: Path) -> None:
    review_path = tmp_path / "champion_review.json"
    review_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "needs_human_review",
                "candidate_node_id": "candidate_stale",
                "promotion_findings": [],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    with pytest.raises(PromotionArtifactStaleError):
        load_champion_promotion_artifact(review_path, quarantine_stale=True)

    assert not review_path.exists()
    assert (tmp_path / "champion_review.json.stale").exists()


def test_promotion_package_blocks_missing_trivial_policy_comparison(
    tmp_path: Path,
) -> None:
    run_dir, candidate_id = _promotion_run(
        tmp_path,
        held_out=True,
        include_trivial_baseline=False,
    )
    executor = _NoStartAgentExecutor()

    result = build_champion_promotion_package(
        run_dir,
        candidate_node_id=candidate_id,
        agent_executor=executor,
    )

    assert executor.called is False
    assert result.artifact.status == "blocked"
    assert {finding.category for finding in result.artifact.blocker_findings} >= {
        "promotion_input_missing_trivial_policy_comparison",
        "missing_trivial_policy_comparison",
    }


def test_promotion_package_reconstructs_status_when_agent_contradicts_gates(
    tmp_path: Path,
) -> None:
    run_dir, candidate_id = _promotion_run(
        tmp_path,
        held_out=True,
        include_trivial_baseline=False,
    )
    output_dir = run_dir / candidate_id
    output_dir.mkdir(parents=True, exist_ok=True)
    review_path = output_dir / "champion_review.json"
    pr_path = output_dir / "champion_pr.md"
    malicious = {
        "schema_version": 1,
        "status": "needs_human_review",
        "candidate_node_id": candidate_id,
        "evaluator_candidate_id": "eval_champion",
        "run_dir": str(run_dir),
        "output_dir": str(output_dir),
        "algorithm_summary": {
            "candidate_ref": "builtin:no_order",
            "family": "direct_policy",
            "representation": "no_order",
            "hypothesis": "promotion malicious agent fixture",
        },
        "mdp_effects": {
            "summary": "candidate metadata declares no MDP changes",
            "declared_changes": [],
            "declaration": {},
        },
        "seed_policy": {
            "evidence_seed_splits": ["promotion"],
            "promotion_seed_ids_hidden": True,
            "promotion_seed_ids_redacted_from_package": True,
            "held_out_promotion_evidence_present": True,
        },
        "kpi_decomposition": {"mean_total_cost": 95.0, "fill_rate": 0.99},
        "baseline_comparisons": [_baseline(common_random_numbers=True, reason=None)],
        "runtime_memory": {"total_runtime_sec": 1.0, "max_peak_memory_bytes": 2048},
        "evidence": [],
        "validation_commands": ["uv run python -m ruff check src/ tests/"],
        "failure_modes": [],
        "risks": ["Human review is required before merge or policy promotion."],
        "promotion_findings": [],
        "automated_review": {"status": "needs_human_review", "findings": []},
        "source_artifacts": {"candidate_store": str(run_dir / "candidate_store.json")},
    }
    review_path.write_text(
        json.dumps(malicious, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    draft_path = run_dir / candidate_id / "promotion_draft.json"
    draft_path.write_text(
        json.dumps(
            {
                "review_summary": "agent claims this is ready, but repo gates disagree.",
                "risk_wording": ["agent prose is not promotion authority."],
                "pr_body_markdown": "# Draft\n\nagent prose-only draft.",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    pr_path.write_text("# Stale agent PR\n", encoding="utf-8")
    agent_result = AgentWorkflowExecutionResult(
        workflow_config_path=Path("configs/discovery/deep_agents/promote.yaml"),
        run_dir=run_dir,
        output_artifact_ids=[f"{candidate_id}/promotion_draft.json", "agent_trace"],
        traces=[],
        trace_path=run_dir / "agent_trace.jsonl",
    )

    result = collect_agent_promotion_result(
        run_dir,
        candidate_node_id=candidate_id,
        output_dir=output_dir,
        agent_result=agent_result,
    )

    assert result.artifact.status == "blocked"
    assert {finding.category for finding in result.artifact.promotion_findings} >= {
        "missing_trivial_policy_comparison"
    }
    final_review = json.loads(review_path.read_text(encoding="utf-8"))
    assert final_review["status"] == "blocked"
    assert final_review["source_artifacts"] != malicious["source_artifacts"]
    assert final_review["drafting_prose"]["review_summary"].startswith("agent claims")
    assert sorted(path.name for path in output_dir.glob("champion_review.json.stale*"))


def test_promotion_package_blocks_non_crn_baseline_without_reason(tmp_path: Path) -> None:
    run_dir, candidate_id = _promotion_run(
        tmp_path,
        held_out=True,
        common_random_numbers=False,
    )
    executor = _NoStartAgentExecutor()

    result = build_champion_promotion_package(
        run_dir,
        candidate_node_id=candidate_id,
        agent_executor=executor,
    )

    assert executor.called is False
    assert result.artifact.status == "blocked"
    assert {finding.category for finding in result.artifact.blocker_findings} >= {
        "promotion_input_missing_common_random_numbers",
        "promotion_input_missing_held_out_baseline_improvement",
    }


def test_promotion_package_allows_documented_non_crn_baseline_reason(
    tmp_path: Path,
) -> None:
    run_dir, candidate_id = _promotion_run(
        tmp_path,
        held_out=True,
        common_random_numbers=False,
        baseline_reason="stress scenario intentionally resamples demand parameters",
    )

    result = build_champion_promotion_package(
        run_dir,
        candidate_node_id=candidate_id,
        agent_executor=MockAgentExecutor(),
    )

    assert result.artifact.status == "needs_human_review"
    assert not result.artifact.promotion_findings


def test_promotion_package_requires_run_summary_for_hidden_seed_redaction(
    tmp_path: Path,
) -> None:
    run_dir, candidate_id = _promotion_run(tmp_path, held_out=True)
    (run_dir / "run_summary.json").unlink()

    with pytest.raises(PromotionArtifactPreflightError) as exc_info:
        build_champion_promotion_package(
            run_dir,
            candidate_node_id=candidate_id,
            agent_executor=MockAgentExecutor(),
        )

    assert {finding.category for finding in exc_info.value.findings} >= {
        "promotion_input_missing_redaction_context"
    }


def test_promotion_final_reconstructed_artifact_rejects_agent_seed_leak(
    tmp_path: Path,
) -> None:
    run_dir, candidate_id = _promotion_run(tmp_path, held_out=True)
    output_dir = run_dir / candidate_id
    output_dir.mkdir(parents=True, exist_ok=True)
    draft_path = run_dir / candidate_id / "promotion_draft.json"
    draft_path.write_text(
        json.dumps(
            {
                "review_summary": "Draft summary without hidden IDs.",
                "risk_wording": [],
                "pr_body_markdown": "This leaked hidden seed 999991 in final prose.",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    agent_result = AgentWorkflowExecutionResult(
        workflow_config_path=Path("configs/discovery/deep_agents/promote.yaml"),
        run_dir=run_dir,
        output_artifact_ids=[f"{candidate_id}/promotion_draft.json", "agent_trace"],
        traces=[],
        trace_path=run_dir / "agent_trace.jsonl",
    )

    with pytest.raises(ValueError, match="leaked hidden promotion seed IDs"):
        collect_agent_promotion_result(
            run_dir,
            candidate_node_id=candidate_id,
            output_dir=output_dir,
            agent_result=agent_result,
        )


def test_promotion_agent_input_artifacts_are_readable_files(tmp_path: Path) -> None:
    run_dir, candidate_id = _promotion_run(tmp_path, held_out=True)
    candidate_eval_dir = run_dir / "evaluations" / candidate_id

    artifact_ids = _promotion_input_artifact_ids(run_dir, candidate_id)

    assert str(candidate_eval_dir) not in artifact_ids
    assert str(candidate_eval_dir.relative_to(run_dir)) not in artifact_ids
    assert artifact_ids
    assert all(not Path(artifact_id).is_absolute() for artifact_id in artifact_ids)
    assert all((run_dir / artifact_id).is_file() for artifact_id in artifact_ids)


def test_promotion_agent_preflight_rejects_missing_file_before_startup(
    tmp_path: Path,
) -> None:
    run_dir, candidate_id = _promotion_run(tmp_path, held_out=True)
    candidate = CandidateStore(run_dir).get(candidate_id)
    assert candidate is not None and candidate.score_path is not None
    Path(candidate.score_path).unlink()
    executor = _NoStartAgentExecutor()

    with pytest.raises(PromotionArtifactPreflightError) as exc_info:
        build_champion_promotion_package(
            run_dir,
            candidate_node_id=candidate_id,
            agent_executor=executor,
        )

    assert executor.called is False
    assert {finding.category for finding in exc_info.value.findings} == {
        "promotion_input_missing_file"
    }


def test_promotion_agent_preflight_rejects_directory_before_startup(
    tmp_path: Path,
) -> None:
    run_dir, candidate_id = _promotion_run(tmp_path, held_out=True)
    analysis_dir = run_dir / "analysis" / candidate_id
    (analysis_dir / "nested").mkdir(parents=True)
    executor = _NoStartAgentExecutor()

    with pytest.raises(PromotionArtifactPreflightError) as exc_info:
        build_champion_promotion_package(
            run_dir,
            candidate_node_id=candidate_id,
            agent_executor=executor,
        )

    assert executor.called is False
    assert {finding.category for finding in exc_info.value.findings} == {
        "promotion_input_directory_input"
    }


def test_promotion_agent_preflight_reports_hash_mismatch(tmp_path: Path) -> None:
    run_dir, candidate_id = _promotion_run(tmp_path, held_out=True)
    refs = _promotion_agent_input_artifact_refs(run_dir, candidate_id)
    tampered = AgentArtifactRef.model_validate(
        {**refs[0].model_dump(mode="json"), "hash": "0" * 64}
    )

    findings = _promotion_artifact_ref_findings(run_dir, [tampered])

    assert [finding.category for finding in findings] == ["promotion_input_hash_mismatch"]


def test_promotion_agent_preflight_rejects_non_promotion_score_metadata(
    tmp_path: Path,
) -> None:
    run_dir, candidate_id = _promotion_run(tmp_path, held_out=True)
    candidate = CandidateStore(run_dir).get(candidate_id)
    assert candidate is not None and candidate.score_path is not None
    score_path = Path(candidate.score_path)
    score = json.loads(score_path.read_text(encoding="utf-8"))
    score["seed_split"] = "search"
    score_path.write_text(json.dumps(score, indent=2, sort_keys=True), encoding="utf-8")
    executor = _NoStartAgentExecutor()

    result = build_champion_promotion_package(
        run_dir,
        candidate_node_id=candidate_id,
        agent_executor=executor,
    )

    assert executor.called is False
    assert result.artifact.status == "blocked"
    assert {finding.category for finding in result.artifact.blocker_findings} >= {
        "promotion_input_non_promotion_score_metadata"
    }


def test_promotion_review_selector_rejects_search_and_validation_candidates(
    tmp_path: Path,
) -> None:
    run_dir, eligible_id = _promotion_run(tmp_path, held_out=True)
    _append_candidate_attempt(run_dir, "candidate_search_only", seed_split="search")
    _append_candidate_attempt(run_dir, "candidate_validation_only", seed_split="validation")

    result = select_promotion_review_candidate(run_dir)

    assert result.selected_candidate_id == eligible_id
    rejected = {candidate.candidate_node_id: candidate for candidate in result.rejected_candidates}
    assert {reason.category for reason in rejected["candidate_search_only"].rejection_reasons} >= {
        "non_promotion_score_metadata"
    }
    assert {
        reason.category for reason in rejected["candidate_validation_only"].rejection_reasons
    } >= {"non_promotion_score_metadata"}
    for candidate in rejected.values():
        cited_paths = {
            path for reason in candidate.rejection_reasons for path in reason.artifact_refs
        }
        assert any(path.endswith("score.json") for path in cited_paths)
        assert "experiment_tree.json" in cited_paths


def test_promotion_review_selector_is_independent_of_candidate_store_order(
    tmp_path: Path,
) -> None:
    run_dir, eligible_id = _promotion_run(tmp_path, held_out=True)
    _append_candidate_attempt(run_dir, "candidate_validation_only", seed_split="validation")
    store_path = run_dir / "candidate_store.json"
    original = json.loads(store_path.read_text(encoding="utf-8"))
    store_path.write_text(
        json.dumps(list(reversed(original)), indent=2, sort_keys=True),
        encoding="utf-8",
    )

    result = select_promotion_review_candidate(run_dir)

    assert result.selected_candidate_id == eligible_id


def test_ts2_finalist_selector_uses_artifact_backed_candidate_ref(tmp_path: Path) -> None:
    run_dir = tmp_path / "ts2_finalist"
    trainable_path = run_dir / "candidates" / "trainable" / "candidate.py"
    smoke_path = run_dir / "candidates" / "smoke" / "candidate.py"
    trainable_path.parent.mkdir(parents=True)
    smoke_path.parent.mkdir(parents=True)
    trainable_path.write_text("CANDIDATE_METADATA = {}\n", encoding="utf-8")
    smoke_path.write_text("CANDIDATE_METADATA = {}\n", encoding="utf-8")
    store = CandidateStore(run_dir)
    store.upsert(
        RunnerNode(
            node_id="builtin_no_order",
            sequence=0,
            generation=0,
            candidate_ref="builtin:no_order",
            source_kind="builtin",
            family="direct_policy",
            representation="no_order",
            policy_search_representation="no_order",
            mutation_kind="seed",
            diversity_key="no_order",
            hypothesis="builtin should not be selected for TS2 finalist",
            status="passed",
            primary_metric=1.0,
        )
    )
    store.upsert(
        RunnerNode(
            node_id="smoke_probe",
            sequence=1,
            generation=0,
            candidate_ref=str(smoke_path),
            source_kind="template",
            family="direct_policy",
            representation="action_scale_probe",
            policy_search_representation="action_scale_probe",
            implementation_mechanism="action_scale_probe",
            mutation_kind="seed",
            diversity_key="action_scale_probe",
            hypothesis="smoke probe",
            status="passed",
            primary_metric=2.0,
        )
    )
    store.upsert(
        RunnerNode(
            node_id="trainable_candidate",
            sequence=2,
            generation=0,
            candidate_ref=str(trainable_path),
            source_kind="trainable",
            family="trainable_policy",
            representation="centralized_mlp",
            policy_search_representation="centralized_mlp",
            implementation_mechanism="trained_checkpoint",
            mutation_kind="trainable.ts1_ranking_training",
            diversity_key="trainable_policy:centralized_mlp",
            hypothesis="checkpoint-backed finalist",
            status="passed",
            primary_metric=10.0,
        )
    )

    result = select_ts2_finalist_candidate(run_dir)

    assert result.selected_candidate_id == "trainable_candidate"
    assert result.selected_candidate_ref == str(trainable_path)
    assert "builtin_no_order" not in result.rejected_candidate_ids


def test_promotion_review_selector_fails_closed_for_ambiguous_candidates(
    tmp_path: Path,
) -> None:
    run_dir, _ = _promotion_run(tmp_path, held_out=True)
    ambiguous_id = "candidate_second_champion"
    _append_candidate_attempt(
        run_dir,
        ambiguous_id,
        seed_split="promotion",
        held_out=True,
        with_analysis=True,
        with_solution_memory=True,
    )

    with pytest.raises(PromotionEligibilitySelectionError, match="ambiguous"):
        select_promotion_review_candidate(run_dir)


def test_promotion_review_selector_fails_closed_when_no_candidate_is_eligible(
    tmp_path: Path,
) -> None:
    run_dir, _ = _promotion_run(tmp_path, held_out=False)

    with pytest.raises(PromotionEligibilitySelectionError, match="no promotion-reviewed"):
        select_promotion_review_candidate(run_dir)


def test_promotion_preflight_reports_missing_analysis_before_agent(
    tmp_path: Path,
) -> None:
    run_dir, candidate_id = _promotion_run(
        tmp_path,
        held_out=True,
        with_analysis=False,
        with_solution_memory=False,
    )
    executor = _NoStartAgentExecutor()

    result = build_champion_promotion_package(
        run_dir,
        candidate_node_id=candidate_id,
        agent_executor=executor,
    )

    assert executor.called is False
    assert result.artifact.status == "blocked"
    assert {finding.category for finding in result.artifact.blocker_findings} >= {
        "promotion_input_missing_analysis_record",
        "promotion_input_missing_solution_memory_record",
    }


def test_promotion_review_selector_rejects_analysis_that_is_not_credible(
    tmp_path: Path,
) -> None:
    run_dir, candidate_id = _promotion_run(tmp_path, held_out=True)
    analysis_path = run_dir / "analysis" / candidate_id / "analysis_report.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    analysis["candidate_status"] = "promotion_candidate"
    analysis["credible_scientific_improvement"] = False
    analysis_path.write_text(json.dumps(analysis, indent=2, sort_keys=True), encoding="utf-8")
    executor = _NoStartAgentExecutor()

    with pytest.raises(PromotionEligibilitySelectionError) as select_exc:
        select_promotion_review_candidate(run_dir)

    assert {
        reason.category
        for candidate in select_exc.value.candidates
        if candidate.candidate_node_id == candidate_id
        for reason in candidate.rejection_reasons
    } >= {"analysis_not_credible_scientific_improvement"}

    result = build_champion_promotion_package(
        run_dir,
        candidate_node_id=candidate_id,
        agent_executor=executor,
    )

    assert executor.called is False
    assert result.artifact.status == "blocked"
    assert {finding.category for finding in result.artifact.blocker_findings} >= {
        "promotion_input_analysis_not_credible_scientific_improvement"
    }


class _NoStartAgentExecutor:
    def __init__(self) -> None:
        self.called = False

    def run(self, *args: object, **kwargs: object) -> AgentWorkflowExecutionResult:
        self.called = True
        raise AssertionError("agent executor should not start after preflight failure")


def _promotion_run(
    tmp_path: Path,
    *,
    held_out: bool,
    common_random_numbers: bool = True,
    baseline_reason: str | None = None,
    include_trivial_baseline: bool = True,
    configured_baseline_delta: float = -5.0,
    with_analysis: bool = True,
    with_solution_memory: bool = True,
) -> tuple[Path, str]:
    run_dir = tmp_path / "run"
    candidate_id = "candidate_champion"
    config_path = _discovery_config(tmp_path)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_summary.json").write_text(
        json.dumps({"discovery_config": str(config_path)}),
        encoding="utf-8",
    )
    record_path = _write_candidate_record(run_dir, candidate_id)
    _write_candidate_store(
        run_dir,
        candidate_id,
        record_path,
        held_out=held_out,
        configured_baseline_delta=configured_baseline_delta,
    )
    _write_experiment_tree(
        run_dir,
        candidate_id,
        held_out=held_out,
        common_random_numbers=common_random_numbers,
        baseline_reason=baseline_reason,
        include_trivial_baseline=include_trivial_baseline,
        configured_baseline_delta=configured_baseline_delta,
    )
    if with_analysis:
        _write_analysis_and_solution_memory(
            run_dir,
            candidate_id,
            record_path=record_path,
            with_solution_memory=with_solution_memory,
        )
    return run_dir, candidate_id


def _append_candidate_attempt(
    run_dir: Path,
    candidate_id: str,
    *,
    seed_split: str,
    held_out: bool = False,
    with_analysis: bool = False,
    with_solution_memory: bool = False,
    configured_baseline_delta: float = -5.0,
) -> None:
    record_path = _write_candidate_record(run_dir, candidate_id)
    _write_candidate_store(
        run_dir,
        candidate_id,
        record_path,
        held_out=held_out,
        seed_split=seed_split,
        resume=True,
        configured_baseline_delta=configured_baseline_delta,
    )
    _write_experiment_tree(
        run_dir,
        candidate_id,
        held_out=held_out,
        common_random_numbers=True,
        baseline_reason=None,
        include_trivial_baseline=True,
        seed_split=seed_split,
        resume=True,
        configured_baseline_delta=configured_baseline_delta,
    )
    if with_analysis:
        _write_analysis_and_solution_memory(
            run_dir,
            candidate_id,
            record_path=record_path,
            with_solution_memory=with_solution_memory,
        )


def _write_candidate_record(run_dir: Path, candidate_id: str) -> Path:
    output = run_dir / "evaluations" / candidate_id
    output.mkdir(parents=True, exist_ok=True)
    record = CandidateRecord(
        candidate_id="eval_champion",
        family="direct_policy",
        representation="no_order",
        policy_search_representation="no_order",
        hypothesis="promotion champion fixture",
        hashes=CandidateHashes(
            candidate_code="candidate_hash",
            candidate_config="config_hash",
            resolved_config="resolved_hash",
        ),
        mdp_declaration={
            "state_variables": {"reads": ["inventory", "pipeline", "time"], "changes": []},
            "decision_variables": {"reads": ["actions"], "changes": []},
            "exogenous_information": {"reads": ["demand", "lead_time"], "changes": []},
            "transition_function": {"reads": [], "changes": []},
            "objective_function": {"final_metric": "mean_total_cost", "changes": []},
        },
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy", "candidate_config"],
        budgets=CandidateBudgets(timeout_sec=5, memory_bytes=-1, device="cpu"),
        prompt_summary="Promotion seed IDs are withheld.",
        artifact_paths={"run_dir": str(output)},
    )
    path = output / "candidate_record.json"
    path.write_text(
        json.dumps(record.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def _write_candidate_store(
    run_dir: Path,
    candidate_id: str,
    record_path: Path,
    *,
    held_out: bool,
    seed_split: str | None = None,
    resume: bool = False,
    configured_baseline_delta: float = -5.0,
) -> None:
    actual_seed_split = seed_split or ("promotion" if held_out else "validation")
    score_path = record_path.parent / "score.json"
    score_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "candidate_id": "eval_champion",
                "status": "passed",
                "primary_metric": "mean_total_cost",
                "metrics": {
                    "mean_total_cost": 95.0,
                    "fill_rate": 0.99,
                    "service_level": 0.98,
                },
                "baseline_comparisons": _baseline_comparisons(
                    common_random_numbers=True,
                    reason=None,
                    include_trivial_baseline=True,
                    configured_baseline_delta=configured_baseline_delta,
                ),
                "seed_split": actual_seed_split,
                "scenario": "baseline_structure",
                "failure_category": None,
                "failure_reason": None,
                "runtime_sec": 1.0,
                "peak_memory_bytes": 2048,
                "gates": [],
                "hardware": {},
                "artifacts": {},
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    store = CandidateStore(run_dir, resume=resume)
    store.upsert(
        RunnerNode(
            node_id=candidate_id,
            sequence=0,
            generation=0,
            candidate_ref="builtin:no_order",
            source_kind="builtin",
            family="direct_policy",
            representation="no_order",
            policy_search_representation="no_order",
            mutation_kind="seed",
            diversity_key="no_order",
            hypothesis="promotion champion fixture",
            status="passed",
            primary_metric=95.0,
            evaluator_candidate_id="eval_champion",
            score_path=str(score_path),
            candidate_record_path=str(record_path),
            run_dir=str(record_path.parent),
            prompt_summary="Promotion seed IDs are withheld.",
            runtime_sec=1.0,
            peak_memory_bytes=1024,
            expected_device="cpu",
        )
    )


def _write_experiment_tree(
    run_dir: Path,
    candidate_id: str,
    *,
    held_out: bool,
    common_random_numbers: bool,
    baseline_reason: str | None,
    include_trivial_baseline: bool,
    seed_split: str | None = None,
    resume: bool = False,
    configured_baseline_delta: float = -5.0,
) -> None:
    store = ExperimentTreeStore(run_dir, resume=resume)
    for node_type in ("viability", "main_run", "ablation", "replication", "aggregation"):
        node_seed_split = seed_split or (
            "promotion" if held_out and node_type == "aggregation" else "validation"
        )
        store.upsert(
            ExperimentTreeNode(
                node_id=f"exp_{node_type}_{candidate_id}",
                node_type=node_type,
                status="passed",
                candidate_node_id=candidate_id,
                evaluator_candidate_id="eval_champion",
                candidate_ref="builtin:no_order",
                hypothesis=f"{node_type} evidence fixture",
                command=(
                    "inventory-lab discover-evaluate configs/discovery/baseline.yaml "
                    "--candidate builtin:no_order"
                ),
                gate_name=(
                    "held_out_promotion" if node_seed_split == "promotion" else "validation"
                ),
                seed_split=node_seed_split,
                scenario="baseline_structure",
                metrics={
                    "mean_total_cost": 95.0,
                    "fill_rate": 0.99,
                    "service_level": 0.98,
                },
                baseline_comparisons=_baseline_comparisons(
                    common_random_numbers=common_random_numbers,
                    reason=baseline_reason,
                    include_trivial_baseline=include_trivial_baseline,
                    configured_baseline_delta=configured_baseline_delta,
                ),
                kpi_guardrails={"fill_rate": {"status": "preserved"}}
                if node_seed_split == "promotion"
                else {},
                runtime_sec=1.0,
                peak_memory_bytes=2048,
                artifact_paths={"score": str(run_dir / "score.json")},
            )
        )


def _write_analysis_and_solution_memory(
    run_dir: Path,
    candidate_id: str,
    *,
    record_path: Path,
    with_solution_memory: bool,
) -> None:
    analysis_dir = run_dir / "analysis" / candidate_id
    analysis_dir.mkdir(parents=True, exist_ok=True)
    score_path = record_path.parent / "score.json"
    analysis = AnalysisReport(
        analysis_report_id=f"analysis_{candidate_id}",
        created_at="2026-05-22T00:00:00+00:00",
        candidate_id=candidate_id,
        hypothesis="promotion champion fixture",
        implementation_summary="Built-in candidate promotion fixture.",
        mdp_effects_declaration={
            "state_variables": {"changes": []},
            "decision_variables": {"changes": []},
            "exogenous_information": {"changes": []},
            "transition_function": {"changes": []},
            "objective_function": {"changes": []},
        },
        baseline_comparison={
            "status": "present",
            "better_than_baseline": True,
            "configured_baseline_comparisons": [_baseline(common_random_numbers=True, reason=None)],
            "trivial_policy_comparisons": [_trivial_baseline()],
        },
        kpi_movement={
            "status": "passed",
            "primary_metric": "mean_total_cost",
            "primary_metric_value": 95.0,
            "metrics": {"fill_rate": 0.99, "service_level": 0.98},
        },
        statistical_reproducibility_notes="Promotion evidence is artifact-backed.",
        guardrail_status="preserved",
        runtime_memory={"runtime_sec": 1.0, "peak_memory_bytes": 2048},
        mechanism_plausibility="Fixture mechanism is plausible for tests.",
        candidate_status="promotion_candidate",
        credible_scientific_improvement=True,
        artifact_citations=[
            "candidate_store.json",
            "experiment_tree.json",
            str(score_path),
        ],
        analysis_hash="analysis_hash",
        input_score_hashes={str(score_path): "score_hash"},
        input_review_hash="review_hash",
        candidate_record_hash="candidate_record_hash",
    )
    analysis_path = analysis_dir / "analysis_report.json"
    markdown_path = analysis_dir / "report.md"
    analysis_path.write_text(
        json.dumps(analysis.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    markdown_path.write_text("# Analysis\n\nPromotion fixture.\n", encoding="utf-8")
    if not with_solution_memory:
        return
    record = SolutionDatabaseRecord(
        solution_record_id=f"solution_{candidate_id}",
        candidate_id=candidate_id,
        candidate_status="promotion_candidate",
        family="direct_policy",
        representation="no_order",
        hypothesis="promotion champion fixture",
        lineage={"parent_ids": [], "mutation_kind": "seed"},
        task_packet_id="legacy_direct_evaluate",
        analysis_report_ids=[analysis.analysis_report_id],
        code_config_hashes={
            "candidate_code_hash": "candidate_hash",
            "candidate_config_hash": "config_hash",
            "resolved_config_hash": "resolved_hash",
        },
        artifact_paths={
            "score": str(score_path),
            "candidate_record": str(record_path),
            "analysis_report": str(analysis_path),
            "analysis_markdown": str(markdown_path),
        },
        seed_redacted_summary={"promotion_seed_ids_hidden": True},
        created_at="2026-05-22T00:00:00+00:00",
        updated_at="2026-05-22T00:00:00+00:00",
        record_hash="solution_record_hash",
    )
    database_path = run_dir / "solution_database.jsonl"
    with database_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record.model_dump(mode="json"), sort_keys=True) + "\n")


def _baseline(
    *,
    common_random_numbers: bool,
    reason: str | None,
    configured_baseline_delta: float = -5.0,
) -> dict[str, object]:
    baseline: dict[str, object] = {
        "baseline_id": "ss_policy_baseline",
        "delta_mean_total_cost": configured_baseline_delta,
        "percent_delta_mean_total_cost": configured_baseline_delta,
        "common_random_numbers": common_random_numbers,
    }
    if reason is not None:
        baseline["reason"] = reason
    return baseline


def _baseline_comparisons(
    *,
    common_random_numbers: bool,
    reason: str | None,
    include_trivial_baseline: bool,
    configured_baseline_delta: float = -5.0,
) -> list[dict[str, object]]:
    comparisons = [
        _baseline(
            common_random_numbers=common_random_numbers,
            reason=reason,
            configured_baseline_delta=configured_baseline_delta,
        )
    ]
    if include_trivial_baseline:
        comparisons.append(_trivial_baseline())
    return comparisons


def _trivial_baseline() -> dict[str, object]:
    return {
        "baseline_id": "trivial_no_order",
        "delta_mean_total_cost": 0.0,
        "percent_delta_mean_total_cost": 0.0,
        "common_random_numbers": True,
    }
