"""Read-only artifact browser tests with synthetic artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from inventory_lab.researcher_ui.app import create_app, get_cached_state
from inventory_lab.researcher_ui.artifact_browser import (
    artifact_payload_for_display,
    load_browser_state,
    load_discovery_run,
    load_evaluation_run,
    split_candidate_groups,
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _score_payload(
    *,
    candidate_id: str,
    status: str,
    seed_split: str,
    failure_category: str | None = None,
    failure_reason: str | None = None,
) -> dict:
    return {
        "schema_version": 1,
        "candidate_id": candidate_id,
        "status": status,
        "primary_metric": "mean_total_cost",
        "metrics": {
            "mean_total_cost": 10.0,
            "std_total_cost": 1.0,
            "fill_rate": 0.9,
            "service_level": 0.8,
            "var_95": 12.0,
            "cvar_95": 13.0,
        },
        "baseline_comparisons": [
            {
                "baseline_id": "ss_policy_ts1",
                "delta_mean_total_cost": -1.0,
                "percent_delta_mean_total_cost": -0.1,
                "common_random_numbers": True,
            }
        ],
        "seed_split": seed_split,
        "scenario": "test_structure_1",
        "failure_category": failure_category,
        "failure_reason": failure_reason,
        "runtime_sec": 1.5,
        "peak_memory_bytes": 1024,
        "gates": [
            {
                "name": "tiny_invariant_rollout",
                "runtime_sec": 1.0,
                "peak_memory_bytes": 1024,
                "status": status,
                "details": {},
            }
        ],
        "hardware": {"device": "cpu"},
        "artifacts": {},
    }


def _record_payload(candidate_id: str, *, representation: str = "centralized_mlp") -> dict:
    return {
        "schema_version": 1,
        "candidate_id": candidate_id,
        "family": "direct_policy",
        "representation": representation,
        "policy_search_representation": representation,
        "hypothesis": "synthetic read-only candidate",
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
        "prompt_summary": "Scenario test_structure_1; promotion seeds withheld.",
        "artifact_paths": {},
    }


def _write_discovery_run(root: Path) -> Path:
    run_dir = root / "discovery" / "run-001"
    _write_json(
        run_dir / "candidate_store.json",
        [
            {
                "schema_version": 1,
                "node_id": "node_search",
                "sequence": 0,
                "generation": 0,
                "candidate_ref": "builtin:no_order",
                "source_kind": "builtin",
                "family": "direct_policy",
                "representation": "centralized_mlp",
                "policy_search_representation": "centralized_mlp",
                "mutation_kind": "seed",
                "parent_ids": [],
                "diversity_key": "centralized_mlp",
                "hypothesis": "search candidate",
                "status": "passed",
                "evaluator_candidate_id": "candidate_search",
                "score_path": str(run_dir / "evaluations/node_search/score.json"),
                "candidate_record_path": str(
                    run_dir / "evaluations/node_search/candidate_record.json"
                ),
            },
            {
                "schema_version": 1,
                "node_id": "node_promotion",
                "sequence": 1,
                "generation": 0,
                "candidate_ref": "builtin:base_stock",
                "source_kind": "builtin",
                "family": "direct_policy",
                "representation": "gnn_policy",
                "policy_search_representation": "gnn_policy",
                "mutation_kind": "seed",
                "parent_ids": [],
                "diversity_key": "gnn_policy",
                "hypothesis": "promotion candidate",
                "status": "failed",
                "failure_category": "timeout",
                "failure_reason": "synthetic timeout",
                "evaluator_candidate_id": "candidate_promotion",
                "score_path": str(run_dir / "evaluations/node_promotion/score.json"),
                "candidate_record_path": str(
                    run_dir / "evaluations/node_promotion/candidate_record.json"
                ),
            },
        ],
    )
    _write_json(
        run_dir / "run_summary.json",
        {
            "schema_version": 1,
            "run_dir": str(run_dir),
            "evaluated_count": 2,
            "passed_count": 1,
            "failed_count": 1,
        },
    )
    _write_json(
        run_dir / "throughput_summary.json",
        {"schema_version": 1, "failure_categories": {"timeout": 1}},
    )
    _write_json(
        run_dir / "experiment_tree.json",
        {"schema_version": 1, "nodes": []},
    )
    _write_json(
        run_dir / "automated_review.json",
        {
            "schema_version": 1,
            "status": "needs_human_review",
            "human_review_required": True,
            "findings": [],
            "reviewed_node_ids": [],
        },
    )
    (run_dir / "journal.jsonl").write_text(
        json.dumps({"event_type": "runner_started", "payload": {}}) + "\n",
        encoding="utf-8",
    )

    search_dir = run_dir / "evaluations" / "node_search"
    _write_json(search_dir / "score.json", _score_payload(
        candidate_id="candidate_search",
        status="passed",
        seed_split="search",
    ))
    _write_json(search_dir / "candidate_record.json", _record_payload("candidate_search"))

    promotion_score = _score_payload(
        candidate_id="candidate_promotion",
        status="failed",
        seed_split="promotion",
        failure_category="timeout",
        failure_reason="candidate referenced hidden seed 999991",
    )
    promotion_score["artifacts"] = {
        "seed_bundle": "hidden_promotion_test",
        "trace": "artifacts/discovery/run-001/hidden_promotion/999991.pt",
    }
    promotion_score["gates"][0]["details"] = {
        "seed_ids": [999991, 999992],
        "hidden_stress_paths": ["configs/stress/hidden_promotion_999991.yaml"],
    }
    promotion_dir = run_dir / "evaluations" / "node_promotion"
    _write_json(promotion_dir / "score.json", promotion_score)
    _write_json(
        promotion_dir / "candidate_record.json",
        _record_payload("candidate_promotion", representation="gnn_policy"),
    )
    return run_dir


def test_discovery_browser_groups_candidates_and_redacts_promotion(tmp_path: Path) -> None:
    run_dir = _write_discovery_run(tmp_path)

    run = load_discovery_run(run_dir)

    assert run.status_counts == {"failed": 1, "passed": 1}
    assert run.seed_split_counts == {"promotion": 1, "search": 1}
    assert run.failure_categories == {"timeout": 1}

    groups = split_candidate_groups(run)
    assert len(groups["search"]) == 1
    assert len(groups["promotion"]) == 1

    promotion = groups["promotion"][0]
    assert promotion.score is not None
    payload = artifact_payload_for_display(promotion.score)
    assert "promotion" in payload
    assert "999991" not in payload
    assert "999992" not in payload
    assert "hidden_promotion_test" not in payload
    assert promotion.score.redacted


def test_browser_loader_is_read_only(tmp_path: Path) -> None:
    run_dir = _write_discovery_run(tmp_path)
    before = {
        path.relative_to(run_dir).as_posix(): path.read_bytes()
        for path in sorted(run_dir.rglob("*"))
        if path.is_file()
    }

    state = load_browser_state(tmp_path)

    after = {
        path.relative_to(run_dir).as_posix(): path.read_bytes()
        for path in sorted(run_dir.rglob("*"))
        if path.is_file()
    }
    assert len(state.runs) == 1
    assert before == after


def test_missing_discovery_artifacts_warn_without_breaking(tmp_path: Path) -> None:
    run_dir = tmp_path / "discovery" / "legacy"
    _write_json(run_dir / "candidate_001" / "score.json", _score_payload(
        candidate_id="candidate_001",
        status="passed",
        seed_split="search",
    ))

    run = load_discovery_run(run_dir)

    assert len(run.candidates) == 1
    assert any("No top-level discovery artifacts" in issue.message for issue in run.issues)


def test_evaluation_run_missing_dashboard_files_warns(tmp_path: Path) -> None:
    run_dir = tmp_path / "eval_runs" / "experiment" / "20260505_120000"
    _write_json(run_dir / "summary.json", {"experiment_name": "experiment"})

    run = load_evaluation_run(run_dir)

    assert run.status_counts == {"incomplete": 1}
    assert any("Missing dashboard artifacts" in issue.message for issue in run.issues)


def test_evaluation_run_dashboard_ready(tmp_path: Path) -> None:
    run_dir = tmp_path / "eval_runs" / "experiment" / "20260505_120000"
    _write_json(run_dir / "summary.json", {"experiment_name": "experiment"})
    pd.DataFrame({"episode_id": [0], "total_cost": [1.0]}).to_parquet(
        run_dir / "episodes.parquet",
        index=False,
    )
    pd.DataFrame({"episode_id": [0], "node_idx": [0], "sku_idx": [0]}).to_parquet(
        run_dir / "node_sku_kpis.parquet",
        index=False,
    )

    run = load_evaluation_run(run_dir)

    assert run.status_counts == {"dashboard_ready": 1}
    assert run.dashboard_command == ("uv", "run", "inventory-lab", "dashboard", str(run_dir))
    assert not [issue for issue in run.issues if issue.severity == "warning"]


def test_evaluation_run_dashboard_command_includes_context_dir(tmp_path: Path) -> None:
    run_dir = tmp_path / "eval_runs" / "experiment" / "20260505_120000"
    _write_json(run_dir / "summary.json", {"experiment_name": "experiment"})
    pd.DataFrame({"episode_id": [0], "total_cost": [1.0]}).to_parquet(
        run_dir / "episodes.parquet",
        index=False,
    )
    pd.DataFrame({"episode_id": [0], "node_idx": [0], "sku_idx": [0]}).to_parquet(
        run_dir / "node_sku_kpis.parquet",
        index=False,
    )
    _write_json(
        run_dir / "score.json",
        _score_payload(candidate_id="candidate_001", status="passed", seed_split="validation"),
    )

    run = load_evaluation_run(run_dir)

    assert run.dashboard_command == (
        "uv",
        "run",
        "inventory-lab",
        "dashboard",
        str(run_dir),
        "--context-dir",
        str(run_dir),
    )


def test_artifact_browser_app_caches_discovered_runs(tmp_path: Path) -> None:
    _write_discovery_run(tmp_path)

    app = create_app(tmp_path)
    state = get_cached_state()

    assert app.layout is not None
    assert len(state.runs) == 1
    assert state.runs[0].kind == "discovery"
