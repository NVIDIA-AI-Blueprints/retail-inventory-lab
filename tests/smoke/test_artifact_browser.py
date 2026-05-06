"""Read-only artifact browser tests with synthetic artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from inventory_lab.researcher_ui.app import create_app, get_cached_state
from inventory_lab.researcher_ui.artifact_browser import (
    artifact_payload_for_display,
    candidate_leaderboard,
    candidate_triage_labels,
    experiment_nodes_by_type,
    load_browser_state,
    load_discovery_run,
    load_evaluation_run,
    representation_families,
    split_candidate_groups,
    ts1_limitation_messages,
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _score_payload(
    *,
    candidate_id: str,
    status: str,
    seed_split: str,
    mean_total_cost: float = 10.0,
    runtime_sec: float = 1.5,
    peak_memory_bytes: int = 1024,
    failure_category: str | None = None,
    failure_reason: str | None = None,
) -> dict:
    return {
        "schema_version": 1,
        "candidate_id": candidate_id,
        "status": status,
        "primary_metric": "mean_total_cost",
        "metrics": {
            "mean_total_cost": mean_total_cost,
            "std_total_cost": 1.0,
            "fill_rate": 0.9,
            "service_level": 0.8,
            "var_95": mean_total_cost + 2.0,
            "cvar_95": mean_total_cost + 3.0,
        },
        "baseline_comparisons": [
            {
                "baseline_id": "ss_policy_ts1",
                "delta_mean_total_cost": mean_total_cost - 12.0,
                "percent_delta_mean_total_cost": ((mean_total_cost - 12.0) / 12.0) * 100.0,
                "common_random_numbers": True,
            }
        ],
        "seed_split": seed_split,
        "scenario": "test_structure_1",
        "failure_category": failure_category,
        "failure_reason": failure_reason,
        "runtime_sec": runtime_sec,
        "peak_memory_bytes": peak_memory_bytes,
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


def _record_payload(
    candidate_id: str,
    *,
    representation: str = "centralized_mlp",
    parent_ids: list[str] | None = None,
    mutation_kind: str = "seed",
) -> dict:
    return {
        "schema_version": 1,
        "candidate_id": candidate_id,
        "family": "direct_policy",
        "representation": representation,
        "policy_search_representation": representation,
        "hypothesis": "synthetic read-only candidate",
        "lineage": {"parent_ids": parent_ids or [], "mutation_kind": mutation_kind},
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


def _champion_review_payload(
    *,
    candidate_node_id: str = "node_repair",
    evaluator_candidate_id: str = "candidate_repair",
    held_out: bool = True,
    baselines: bool = True,
    kpis: bool = True,
    ts1_risk_label: bool = True,
) -> dict:
    evidence_split = "promotion" if held_out else "validation"
    baseline_comparisons = (
        [
            {
                "baseline_id": "ss_policy_ts1",
                "delta_mean_total_cost": -4.0,
                "percent_delta_mean_total_cost": -33.3,
                "common_random_numbers": True,
            }
        ]
        if baselines
        else []
    )
    risks = ["Human review is required before merge or policy promotion."]
    if ts1_risk_label:
        risks.append(
            "TS1 representation-ranking claims remain limited by documented "
            "baseline calibration and pipeline-observation readiness unless "
            "explicitly accepted."
        )
    return {
        "schema_version": 1,
        "status": "needs_human_review" if held_out and baselines else "blocked",
        "human_review_required": True,
        "candidate_node_id": candidate_node_id,
        "evaluator_candidate_id": evaluator_candidate_id,
        "run_dir": "artifacts/discovery/run-001",
        "output_dir": f"artifacts/discovery/run-001/{candidate_node_id}",
        "algorithm_summary": {
            "candidate_ref": "mutation:repair",
            "family": "direct_policy",
            "representation": "decentralized_mlp",
            "hypothesis": "synthetic champion package",
        },
        "mdp_effects": {
            "summary": "candidate metadata declares no MDP changes",
            "declared_changes": [],
            "declaration": {
                "state_variables": {"reads": ["inventory", "pipeline", "time"], "changes": []},
                "decision_variables": {"reads": ["actions"], "changes": []},
                "exogenous_information": {"reads": ["demand", "lead_time"], "changes": []},
                "transition_function": {"reads": [], "changes": []},
                "objective_function": {"final_metric": "mean_total_cost", "changes": []},
            },
        },
        "seed_policy": {
            "evidence_seed_splits": [evidence_split],
            "promotion_seed_ids_hidden": True,
            "promotion_seed_ids_redacted_from_package": True,
            "held_out_promotion_evidence_present": held_out,
            "hidden_seed_ids": [999991, 999992],
        },
        "kpi_decomposition": (
            {
                "mean_total_cost": 8.0,
                "fill_rate": 0.95,
                "service_level": 0.9,
            }
            if kpis
            else {}
        ),
        "baseline_comparisons": baseline_comparisons,
        "runtime_memory": {
            "total_runtime_sec": 3.5,
            "max_peak_memory_bytes": 4096,
            "by_node": [
                {
                    "node_id": "exp_aggregation_node_repair",
                    "node_type": "aggregation",
                    "runtime_sec": 3.5,
                    "peak_memory_bytes": 4096,
                }
            ],
        },
        "evidence": [
            {
                "node_id": "exp_ablation_node_repair",
                "node_type": "ablation",
                "status": "passed",
                "seed_split": "validation",
                "scenario": "test_structure_1",
                "metrics": {"mean_total_cost": 9.0},
                "baseline_comparisons": baseline_comparisons,
                "artifact_paths": {"score": "evaluations/node_repair/score.json"},
            },
            {
                "node_id": "exp_replication_node_repair",
                "node_type": "replication",
                "status": "passed" if held_out else "blocked",
                "seed_split": evidence_split,
                "scenario": "test_structure_1",
                "metrics": {"mean_total_cost": 8.5},
                "baseline_comparisons": baseline_comparisons,
                "artifact_paths": {"score": "evaluations/node_repair/score.json"},
            },
            {
                "node_id": "exp_aggregation_node_repair",
                "node_type": "aggregation",
                "status": "passed" if held_out else "blocked",
                "seed_split": evidence_split,
                "scenario": "test_structure_1",
                "metrics": {"mean_total_cost": 8.0},
                "baseline_comparisons": baseline_comparisons,
                "kpi_guardrails": {"fill_rate": {"status": "preserved"}},
                "runtime_sec": 3.5,
                "peak_memory_bytes": 4096,
                "artifact_paths": {
                    "score": "artifacts/discovery/run-001/hidden_promotion/999991.pt"
                },
            },
        ],
        "validation_commands": [
            'uv run python -m pytest -m "not gpu and not slow"',
            "uv run python -m ruff check src/ tests/",
        ],
        "failure_modes": ["Promotion seed 999991 remains hidden from review text."],
        "risks": risks,
        "promotion_findings": (
            []
            if held_out and baselines and kpis
            else [
                {
                    "severity": "error",
                    "category": "missing_held_out_evidence",
                    "message": "held-out promotion evidence is incomplete",
                }
            ]
        ),
        "automated_review": {"status": "needs_human_review", "findings": []},
        "source_artifacts": {
            "score": "evaluations/node_repair/score.json",
            "candidate_record": "evaluations/node_repair/candidate_record.json",
            "hidden_trace": "artifacts/discovery/run-001/hidden_promotion/999991.pt",
        },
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
            {
                "schema_version": 1,
                "node_id": "node_repair",
                "sequence": 2,
                "generation": 1,
                "candidate_ref": "mutation:repair",
                "source_kind": "mutation",
                "family": "direct_policy",
                "representation": "decentralized_mlp",
                "policy_search_representation": "decentralized_mlp",
                "mutation_kind": "repair",
                "parent_ids": ["node_search"],
                "diversity_key": "decentralized_mlp",
                "hypothesis": "repaired candidate",
                "status": "passed",
                "evaluator_candidate_id": "candidate_repair",
                "score_path": str(run_dir / "evaluations/node_repair/score.json"),
                "candidate_record_path": str(
                    run_dir / "evaluations/node_repair/candidate_record.json"
                ),
                "runtime_sec": 0.75,
                "peak_memory_bytes": 2048,
            },
        ],
    )
    _write_json(
        run_dir / "run_summary.json",
        {
            "schema_version": 1,
            "run_dir": str(run_dir),
            "evaluated_count": 3,
            "passed_count": 2,
            "failed_count": 1,
        },
    )
    _write_json(
        run_dir / "throughput_summary.json",
        {"schema_version": 1, "failure_categories": {"timeout": 1}},
    )
    _write_json(
        run_dir / "experiment_tree.json",
        {
            "schema_version": 1,
            "nodes": [
                {
                    "schema_version": 1,
                    "node_id": "exp_viability_node_search",
                    "node_type": "viability",
                    "status": "passed",
                    "candidate_node_id": "node_search",
                    "evaluator_candidate_id": "candidate_search",
                    "hypothesis": "synthetic viability evidence",
                    "command": (
                        "inventory-lab discover-evaluate "
                        "config.yaml --candidate builtin:no_order"
                    ),
                    "seed_split": "search",
                    "scenario": "test_structure_1",
                    "gate_name": "tiny_invariant_rollout",
                    "metrics": {"mean_total_cost": 12.0},
                    "baseline_comparisons": [
                        {
                            "baseline_id": "ss_policy_ts1",
                            "delta_mean_total_cost": 0.0,
                            "percent_delta_mean_total_cost": 0.0,
                            "common_random_numbers": True,
                        }
                    ],
                    "artifact_paths": {
                        "score": str(run_dir / "evaluations/node_search/score.json")
                    },
                    "runtime_sec": 1.0,
                    "peak_memory_bytes": 1024,
                },
                {
                    "schema_version": 1,
                    "node_id": "exp_main_run_node_search",
                    "node_type": "main_run",
                    "status": "blocked",
                    "candidate_node_id": "node_search",
                    "evaluator_candidate_id": "candidate_search",
                    "parent_node_ids": ["exp_viability_node_search"],
                    "hypothesis": "synthetic blocked follow-up",
                    "command": "inventory-lab discover-run config.yaml",
                    "seed_split": "validation",
                    "scenario": "test_structure_1",
                    "gate_name": "ts1_validation_ranking",
                    "metrics": {"mean_total_cost": 11.0},
                    "baseline_comparisons": [
                        {
                            "baseline_id": "ss_policy_ts1",
                            "delta_mean_total_cost": -1.0,
                            "percent_delta_mean_total_cost": -8.3,
                            "common_random_numbers": True,
                        }
                    ],
                    "artifact_paths": {
                        "score": str(run_dir / "evaluations/node_search/score.json")
                    },
                    "runtime_sec": 1.0,
                    "peak_memory_bytes": 1024,
                },
                {
                    "schema_version": 1,
                    "node_id": "exp_aggregation_node_repair",
                    "node_type": "aggregation",
                    "status": "passed",
                    "candidate_node_id": "node_repair",
                    "evaluator_candidate_id": "candidate_repair",
                    "parent_node_ids": ["exp_viability_node_search"],
                    "hypothesis": "synthetic aggregation evidence",
                    "command": "inventory-lab discover-run config.yaml --resume",
                    "seed_split": "validation",
                    "scenario": "test_structure_1",
                    "gate_name": "ts1_validation_ranking",
                    "metrics": {"mean_total_cost": 8.0},
                    "baseline_comparisons": [
                        {
                            "baseline_id": "ss_policy_ts1",
                            "delta_mean_total_cost": -4.0,
                            "percent_delta_mean_total_cost": -33.3,
                            "common_random_numbers": True,
                        }
                    ],
                    "artifact_paths": {
                        "score": str(run_dir / "evaluations/node_repair/score.json")
                    },
                    "runtime_sec": 0.75,
                    "peak_memory_bytes": 2048,
                },
            ],
        },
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
    journal_events = (
        {"event_type": "runner_started", "payload": {}},
        {
            "event_type": "candidate_generated",
            "payload": {
                "node_id": "node_repair",
                "candidate_ref": "mutation:repair",
                "representation": "decentralized_mlp",
                "mutation_kind": "repair",
                "parent_ids": ["node_search"],
            },
        },
        {
            "event_type": "candidate_evaluation_started",
            "payload": {
                "node_id": "node_repair",
                "candidate_ref": "mutation:repair",
                "evaluation_dir": str(run_dir / "evaluations/node_repair"),
            },
        },
        {
            "event_type": "candidate_evaluated",
            "payload": {
                "node_id": "node_repair",
                "status": "passed",
                "primary_metric": 8.0,
                "failure_category": None,
                "score_path": str(run_dir / "evaluations/node_repair/score.json"),
            },
        },
    )
    (run_dir / "journal.jsonl").write_text(
        "\n".join(json.dumps(event) for event in journal_events) + "\n",
        encoding="utf-8",
    )

    search_dir = run_dir / "evaluations" / "node_search"
    _write_json(search_dir / "score.json", _score_payload(
        candidate_id="candidate_search",
        status="passed",
        seed_split="search",
        mean_total_cost=12.0,
    ))
    _write_json(search_dir / "candidate_record.json", _record_payload("candidate_search"))

    promotion_score = _score_payload(
        candidate_id="candidate_promotion",
        status="failed",
        seed_split="promotion",
        mean_total_cost=15.0,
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

    repair_dir = run_dir / "evaluations" / "node_repair"
    _write_json(
        repair_dir / "score.json",
        _score_payload(
            candidate_id="candidate_repair",
            status="passed",
            seed_split="validation",
            mean_total_cost=8.0,
            runtime_sec=0.75,
            peak_memory_bytes=2048,
        ),
    )
    _write_json(
        repair_dir / "candidate_record.json",
        _record_payload(
            "candidate_repair",
            representation="decentralized_mlp",
            parent_ids=["node_search"],
            mutation_kind="repair",
        ),
    )
    promotion_package_dir = run_dir / "node_repair"
    _write_json(
        promotion_package_dir / "champion_review.json",
        _champion_review_payload(),
    )
    (promotion_package_dir / "champion_pr.md").write_text(
        "\n".join(
            [
                "# Champion Promotion: node_repair",
                "",
                "Promotion seed IDs: hidden and redacted.",
                "Hidden trace path: artifacts/discovery/run-001/hidden_promotion/999991.pt",
            ]
        ),
        encoding="utf-8",
    )
    return run_dir


def test_discovery_browser_groups_candidates_and_redacts_promotion(tmp_path: Path) -> None:
    run_dir = _write_discovery_run(tmp_path)

    run = load_discovery_run(run_dir)

    assert run.status_counts == {"failed": 1, "passed": 2}
    assert run.seed_split_counts == {"promotion": 1, "search": 1, "validation": 1}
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


def test_promotion_review_room_loads_complete_package_and_redacts_hidden_seed_details(
    tmp_path: Path,
) -> None:
    run_dir = _write_discovery_run(tmp_path)

    run = load_discovery_run(run_dir)

    assert len(run.promotion_packages) == 1
    package = run.promotion_packages[0]
    checklist = {item.label: item.status for item in package.checklist}
    rendered = json.dumps(
        {
            "review": package.review.content,
            "pr": package.pr_draft.content if package.pr_draft else None,
            "source_artifacts": package.source_artifacts,
        },
        sort_keys=True,
    )

    assert package.candidate_node_id == "node_repair"
    assert package.status == "needs_human_review"
    assert package.human_review_required is True
    assert checklist["Held-Out Evidence"] == "ready"
    assert checklist["Baseline Comparisons"] == "ready"
    assert checklist["KPI Decomposition"] == "ready"
    assert checklist["TS1 Readiness Label"] == "warning"
    assert package.baseline_comparisons[0]["baseline_id"] == "ss_policy_ts1"
    assert ("mean_total_cost", 8.0) in package.kpi_decomposition
    assert "999991" not in rendered
    assert "999992" not in rendered
    assert "hidden_promotion" not in rendered
    assert package.review.redacted
    assert package.pr_draft is not None and package.pr_draft.redacted


def test_promotion_review_room_flags_incomplete_package(tmp_path: Path) -> None:
    run_dir = _write_discovery_run(tmp_path)
    incomplete_dir = run_dir / "node_incomplete"
    _write_json(
        incomplete_dir / "champion_review.json",
        _champion_review_payload(
            candidate_node_id="node_incomplete",
            evaluator_candidate_id="candidate_incomplete",
            held_out=False,
            baselines=False,
            kpis=False,
            ts1_risk_label=False,
        ),
    )

    run = load_discovery_run(run_dir)
    package = next(
        package
        for package in run.promotion_packages
        if package.candidate_node_id == "node_incomplete"
    )
    checklist = {item.label: item for item in package.checklist}

    assert checklist["PR Draft"].status == "blocked"
    assert checklist["Held-Out Evidence"].status == "blocked"
    assert checklist["Baseline Comparisons"].status == "blocked"
    assert checklist["KPI Decomposition"].status == "blocked"
    assert checklist["Promotion Findings"].status == "blocked"
    assert checklist["TS1 Readiness Label"].status == "warning"
    assert "missing" in checklist["TS1 Readiness Label"].message


def test_discovery_workbench_sorts_filters_and_labels_ts1_limitations(
    tmp_path: Path,
) -> None:
    run_dir = _write_discovery_run(tmp_path)

    run = load_discovery_run(run_dir)

    assert representation_families(run) == (
        "centralized_mlp",
        "decentralized_mlp",
        "gnn_policy",
    )
    assert [candidate.candidate_id for candidate in candidate_leaderboard(run)] == [
        "candidate_repair",
        "candidate_search",
        "candidate_promotion",
    ]
    gnn_candidates = candidate_leaderboard(run, representation="gnn_policy")
    assert [candidate.candidate_id for candidate in gnn_candidates] == [
        "candidate_promotion"
    ]
    assert gnn_candidates[0].status == "failed"
    assert gnn_candidates[0].failure_category == "timeout"

    limitations = ts1_limitation_messages(run)
    assert limitations
    assert "representation-ranking claims remain limited" in limitations[0]


def test_discovery_workbench_loads_experiment_tree_and_lineage(
    tmp_path: Path,
) -> None:
    run_dir = _write_discovery_run(tmp_path)

    run = load_discovery_run(run_dir)
    tree = experiment_nodes_by_type(run)

    assert set(tree) == {"aggregation", "main_run", "viability"}
    assert tree["aggregation"][0].candidate_node_id == "node_repair"
    assert tree["aggregation"][0].primary_metric_value == 8.0
    assert tree["aggregation"][0].baseline_delta == -4.0
    assert tree["aggregation"][0].command == "inventory-lab discover-run config.yaml --resume"
    assert tree["main_run"][0].status == "blocked"

    repair = next(
        candidate for candidate in run.candidates if candidate.candidate_id == "candidate_repair"
    )
    assert repair.node_id == "node_repair"
    assert repair.generation == 1
    assert repair.mutation_kind == "repair"
    assert repair.parent_ids == ("node_search",)
    assert repair.baseline_delta == -4.0
    assert repair.common_random_numbers is True
    assert [event.event_type for event in repair.journal_events] == [
        "candidate_generated",
        "candidate_evaluation_started",
        "candidate_evaluated",
    ]
    assert "repair" in repair.journal_events[0].summary


def test_discovery_workbench_triage_labels(tmp_path: Path) -> None:
    run_dir = _write_discovery_run(tmp_path)

    run = load_discovery_run(run_dir)
    candidates = {candidate.candidate_id: candidate for candidate in run.candidates}

    assert candidate_triage_labels(run, candidates["candidate_repair"]) == (
        "repaired",
        "promotion-ready",
    )
    assert candidate_triage_labels(run, candidates["candidate_search"]) == (
        "blocked",
        "promising",
    )
    assert candidate_triage_labels(run, candidates["candidate_promotion"]) == ("failed",)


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
    rendered = str(app.layout)
    assert "Promotion Review Room" in rendered
    assert "no approval authority" in rendered
