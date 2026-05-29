"""Regression coverage for discovery candidate selectors."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from inventory_lab.discovery.models import (
    BaselineComparison,
    CandidateBudgets,
    CandidateHashes,
    CandidateImplementationProvenance,
    CandidateLineage,
    CandidateRecord,
    DiscoveryScore,
    GateResult,
)
from inventory_lab.discovery.selector import resolve_ts2_pass_through_candidates


def test_ts2_pass_through_resolver_selects_artifact_backed_ts1_passing_nn(
    tmp_path: Path,
) -> None:
    candidate_path = tmp_path / "candidates" / "candidate_a.py"
    candidate_path.parent.mkdir(parents=True)
    candidate_path.write_text("# candidate snapshot\n", encoding="utf-8")
    score_path = tmp_path / "evaluations" / "candidate_a" / "score.json"
    record_path = tmp_path / "evaluations" / "candidate_a" / "candidate_record.json"
    score_path.parent.mkdir(parents=True)
    _write_score(score_path, candidate_id="eval_candidate_a", status="passed")
    _write_record(record_path, run_dir=tmp_path, candidate_id="eval_candidate_a")
    _write_candidate_store(
        tmp_path,
        [
            _candidate_node(
                "candidate_a",
                candidate_ref="candidates/candidate_a.py",
                score_path="evaluations/candidate_a/score.json",
                candidate_record_path="evaluations/candidate_a/candidate_record.json",
            ),
            _candidate_node(
                "candidate_missing_score",
                candidate_ref="candidates/candidate_a.py",
                score_path=None,
                candidate_record_path="evaluations/candidate_a/candidate_record.json",
            ),
        ],
    )

    resolution = resolve_ts2_pass_through_candidates(tmp_path)

    assert resolution.selected_count == 1
    assert resolution.excluded_count == 1
    selected = [
        candidate for candidate in resolution.candidates if candidate.resolver_status == "selected"
    ]
    excluded = [
        candidate for candidate in resolution.candidates if candidate.resolver_status == "excluded"
    ]
    assert selected[0].node_id == "candidate_a"
    assert selected[0].candidate_ref_for_cli == str(tmp_path / "candidates" / "candidate_a.py")
    assert selected[0].ts1_scenario == "test_structure_1"
    assert selected[0].baseline_comparison_ids == ["ss_policy_ts1", "trivial_no_order"]
    assert excluded[0].node_id == "candidate_missing_score"
    assert excluded[0].exclusion_reason == "missing_score_artifact"
    diagnostic = excluded[0].diagnostics[0]
    assert diagnostic.missing_or_invalid_field == "candidate_store[].score_path"
    assert diagnostic.producer == "discover-evaluate TS1 score artifact"
    assert diagnostic.consumer == "inventory-lab discover-ts2-pass-through"
    assert diagnostic.owner == "TS2 pass-through artifact contract"
    assert diagnostic.classification_impact == "blocked_artifact_contract"
    assert diagnostic.path_or_command.endswith("evaluations/candidate_missing_score/score.json")


def test_ts2_pass_through_resolver_excludes_non_terminal_ts1_score(tmp_path: Path) -> None:
    candidate_path = tmp_path / "candidates" / "candidate_a.py"
    candidate_path.parent.mkdir(parents=True)
    candidate_path.write_text("# candidate snapshot\n", encoding="utf-8")
    score_path = tmp_path / "evaluations" / "candidate_a" / "score.json"
    record_path = tmp_path / "evaluations" / "candidate_a" / "candidate_record.json"
    score_path.parent.mkdir(parents=True)
    _write_score(
        score_path,
        candidate_id="eval_candidate_a",
        status="passed",
        scenario="baseline_structure",
    )
    _write_record(record_path, run_dir=tmp_path, candidate_id="eval_candidate_a")
    _write_candidate_store(
        tmp_path,
        [
            _candidate_node(
                "candidate_a",
                candidate_ref="candidates/candidate_a.py",
                score_path="evaluations/candidate_a/score.json",
                candidate_record_path="evaluations/candidate_a/candidate_record.json",
            )
        ],
    )

    resolution = resolve_ts2_pass_through_candidates(tmp_path)

    assert resolution.selected_count == 0
    assert resolution.excluded_count == 1
    assert resolution.candidates[0].exclusion_reason == "non_ts1_terminal_score"
    assert resolution.candidates[0].diagnostics[0].missing_or_invalid_field == (
        "DiscoveryScore.gates.ts1_search_ranking"
    )


def test_ts2_pass_through_resolver_distinguishes_candidate_ineligibility(
    tmp_path: Path,
) -> None:
    candidate_path = tmp_path / "candidates" / "candidate_a.py"
    candidate_path.parent.mkdir(parents=True)
    candidate_path.write_text("# candidate snapshot\n", encoding="utf-8")
    score_path = tmp_path / "evaluations" / "candidate_a" / "score.json"
    record_path = tmp_path / "evaluations" / "candidate_a" / "candidate_record.json"
    score_path.parent.mkdir(parents=True)
    _write_score(score_path, candidate_id="eval_candidate_a", status="failed")
    _write_record(record_path, run_dir=tmp_path, candidate_id="eval_candidate_a")
    _write_candidate_store(
        tmp_path,
        [
            _candidate_node(
                "candidate_a",
                candidate_ref="candidates/candidate_a.py",
                score_path="evaluations/candidate_a/score.json",
                candidate_record_path="evaluations/candidate_a/candidate_record.json",
            )
        ],
    )

    resolution = resolve_ts2_pass_through_candidates(tmp_path)

    candidate = resolution.candidates[0]
    assert candidate.exclusion_reason == "non_passing_ts1_score"
    assert candidate.diagnostics[0].classification_impact == "none"
    assert candidate.diagnostics[0].redacted_remediation_hint.startswith("Candidate did not pass")


def _candidate_node(
    node_id: str,
    *,
    candidate_ref: str,
    score_path: str | None,
    candidate_record_path: str | None,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "node_id": node_id,
        "sequence": 0,
        "generation": 0,
        "candidate_ref": candidate_ref,
        "source_kind": "agent_candidate",
        "family": "direct_policy",
        "representation": "centralized_mlp",
        "policy_search_representation": "centralized_mlp",
        "action_format": "raw_representation",
        "implementation_mechanism": "agent_candidate",
        "mutation_kind": "seed",
        "diversity_key": "centralized_mlp",
        "hypothesis": "artifact-backed neural candidate",
        "status": "passed",
        "primary_metric": 10.0,
        "score_path": score_path,
        "candidate_record_path": candidate_record_path,
    }


def _write_candidate_store(run_dir: Path, nodes: list[dict[str, object]]) -> None:
    (run_dir / "candidate_store.json").write_text(
        json.dumps(nodes, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_score(
    path: Path,
    *,
    candidate_id: str,
    status: str,
    scenario: str = "test_structure_1",
) -> None:
    score = DiscoveryScore(
        candidate_id=candidate_id,
        status=status,  # type: ignore[arg-type]
        metrics={"mean_total_cost": 10.0},
        baseline_comparisons=[
            BaselineComparison(
                baseline_id="ss_policy_ts1",
                delta_mean_total_cost=-1.0,
                percent_delta_mean_total_cost=-10.0,
                common_random_numbers=True,
            ),
            BaselineComparison(
                baseline_id="trivial_no_order",
                delta_mean_total_cost=-5.0,
                percent_delta_mean_total_cost=-50.0,
                common_random_numbers=True,
            ),
        ],
        seed_split="search",
        scenario=scenario,
        runtime_sec=1.0,
        peak_memory_bytes=128,
        gates=[
            GateResult(
                name="ts1_search_ranking",
                runtime_sec=1.0,
                peak_memory_bytes=128,
                status="passed",
                details={"kind": "ts1_search_ranking"},
            )
        ],
    )
    path.write_text(json.dumps(score.model_dump(mode="json"), sort_keys=True), encoding="utf-8")


def _write_record(path: Path, *, run_dir: Path, candidate_id: str) -> None:
    implementation_provenance = _write_agent_candidate_harness_fixture(run_dir, path.parent.name)
    record = CandidateRecord(
        candidate_id=candidate_id,
        family="direct_policy",
        representation="centralized_mlp",
        policy_search_representation="centralized_mlp",
        action_format="raw_representation",
        implementation_mechanism="agent_candidate",
        hypothesis="artifact-backed neural candidate",
        lineage=CandidateLineage(),
        hashes=CandidateHashes(
            candidate_code="code_hash",
            candidate_config="config_hash",
            resolved_config="resolved_hash",
        ),
        mdp_declaration={},
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy"],
        budgets=CandidateBudgets(timeout_sec=5, memory_bytes=-1, device="cpu"),
        implementation_provenance=implementation_provenance,
        prompt_summary="Scenario test_structure_1; promotion seed IDs withheld.",
    )
    path.write_text(json.dumps(record.model_dump(mode="json"), sort_keys=True), encoding="utf-8")


def _write_agent_candidate_harness_fixture(
    run_dir: Path,
    node_id: str,
) -> CandidateImplementationProvenance:
    manifest_path = run_dir / "deep_agents" / "jobs" / f"{node_id}_manifest.json"
    run_record_path = run_dir / "deep_agents" / "runs" / f"{node_id}_run.json"
    output_summary_path = run_dir / "deep_agents" / "runs" / f"{node_id}_outputs.json"
    review_path = run_dir / "reviews" / f"review_{node_id}.json"
    for artifact_path in (manifest_path, run_record_path, output_summary_path, review_path):
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.write_text(
            json.dumps({"artifact_id": artifact_path.stem, "schema_version": 1}, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
    return CandidateImplementationProvenance(
        task_packet_hash="task_hash",
        prompt_hash="prompt_hash",
        source_diff_hash="diff_hash",
        output_summary_hash=hashlib.sha256(output_summary_path.read_bytes()).hexdigest(),
        review_status="accepted",
        accepted_rejected_reason="review accepted",
        candidate_harness_manifest_path=manifest_path.relative_to(run_dir).as_posix(),
        candidate_harness_run_record_path=run_record_path.relative_to(run_dir).as_posix(),
        candidate_workspace_output_summary_path=(
            output_summary_path.relative_to(run_dir).as_posix()
        ),
        review_record_path=review_path.relative_to(run_dir).as_posix(),
    )
