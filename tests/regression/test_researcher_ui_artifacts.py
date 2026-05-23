"""Researcher UI artifact reference normalization regressions."""

from __future__ import annotations

import json
from pathlib import Path

from inventory_lab.researcher_ui.artifact_browser import load_discovery_run


def test_artifact_browser_resolves_legacy_candidate_store_and_score_refs(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "artifacts" / "discovery" / "ui_legacy_run"
    output = run_dir / "evaluations" / "candidate_001"
    output.mkdir(parents=True)
    score_path = output / "score.json"
    record_path = output / "candidate_record.json"
    score_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "candidate_id": "eval_candidate_001",
                "status": "passed",
                "primary_metric": "mean_total_cost",
                "metrics": {"mean_total_cost": 10.0, "fill_rate": 0.99},
                "baseline_comparisons": [
                    {
                        "baseline_id": "ss_policy_baseline",
                        "delta_mean_total_cost": -2.0,
                        "percent_delta_mean_total_cost": -20.0,
                        "common_random_numbers": True,
                    }
                ],
                "seed_split": "search",
                "scenario": "baseline_structure",
                "failure_category": None,
                "failure_reason": None,
                "runtime_sec": 1.0,
                "peak_memory_bytes": 1024,
                "gates": [],
                "hardware": {"device": "cpu"},
                "artifacts": {
                    "candidate_record": _legacy_ref(run_dir, record_path),
                    "score": _legacy_ref(run_dir, score_path),
                },
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    record_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "candidate_id": "eval_candidate_001",
                "family": "direct_policy",
                "representation": "no_order",
                "policy_search_representation": "no_order",
                "action_format": "simulator_action",
                "implementation_mechanism": "builtin_policy",
                "hypothesis": "browser legacy path regression",
                "lineage": {"parent_ids": [], "mutation_kind": "seed"},
                "hashes": {
                    "candidate_code": "code_hash",
                    "candidate_config": "config_hash",
                    "resolved_config": "resolved_hash",
                },
                "mdp_declaration": {},
                "allowed_imports": ["torch"],
                "mutation_scope": ["candidate_policy"],
                "budgets": {"timeout_sec": 5, "memory_bytes": -1, "device": "cpu"},
                "prompt_summary": "Promotion seed IDs are withheld.",
                "artifact_paths": {"score": _legacy_ref(run_dir, score_path)},
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (run_dir / "candidate_store.json").write_text(
        json.dumps(
            [
                {
                    "schema_version": 1,
                    "node_id": "candidate_001",
                    "sequence": 0,
                    "generation": 0,
                    "candidate_ref": "builtin:no_order",
                    "source_kind": "builtin",
                    "family": "direct_policy",
                    "representation": "no_order",
                    "policy_search_representation": "no_order",
                    "action_format": "simulator_action",
                    "implementation_mechanism": "builtin_policy",
                    "mutation_kind": "seed",
                    "parent_ids": [],
                    "diversity_key": "no_order",
                    "hypothesis": "browser legacy path regression",
                    "status": "passed",
                    "primary_metric": 10.0,
                    "evaluator_candidate_id": "eval_candidate_001",
                    "score_path": _legacy_ref(run_dir, score_path),
                    "candidate_record_path": _legacy_ref(run_dir, record_path),
                    "run_dir": _legacy_ref(run_dir, output),
                }
            ],
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    run = load_discovery_run(run_dir)

    assert len(run.candidates) == 1
    candidate = run.candidates[0]
    assert candidate.node_id == "candidate_001"
    assert candidate.record is not None
    assert candidate.record.name == "evaluations/candidate_001/candidate_record.json"
    assert candidate.artifact_paths == (
        "evaluations/candidate_001/candidate_record.json",
        "evaluations/candidate_001/score.json",
    )


def test_artifact_browser_normalizes_promotion_source_artifacts(tmp_path: Path) -> None:
    run_dir = tmp_path / "artifacts" / "discovery" / "ui_promotion_run"
    review_path = run_dir / "candidate_001" / "champion_review.json"
    score_path = run_dir / "evaluations" / "candidate_001" / "score.json"
    score_path.parent.mkdir(parents=True)
    score_path.write_text("{}", encoding="utf-8")
    review_path.parent.mkdir(parents=True)
    review_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "blocked",
                "human_review_required": True,
                "candidate_node_id": "candidate_001",
                "source_artifacts": {"score": _legacy_ref(run_dir, score_path)},
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    run = load_discovery_run(run_dir)

    assert len(run.promotion_packages) == 1
    assert run.promotion_packages[0].source_artifacts == (
        ("score", "evaluations/candidate_001/score.json"),
    )


def _legacy_ref(run_dir: Path, path: Path) -> str:
    return f"artifacts/discovery/{run_dir.name}/{path.relative_to(run_dir).as_posix()}"
