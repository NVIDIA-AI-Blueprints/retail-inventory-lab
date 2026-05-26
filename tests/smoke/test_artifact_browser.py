"""Read-only artifact browser tests with synthetic artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from inventory_lab.researcher_ui.app import (
    _artifact_dom_id,
    _build_console_step_spec,
    _launch_block_reason,
    _render_discovery_step_card,
    _render_runner_state,
    create_app,
    get_cached_state,
    set_cached_state,
    update_artifact_run,
)
from inventory_lab.researcher_ui.artifact_browser import (
    artifact_payload_for_display,
    candidate_leaderboard,
    candidate_triage_labels,
    experiment_nodes_by_type,
    load_browser_state,
    load_discovery_run,
    load_evaluation_run,
    ops_throughput_view,
    representation_families,
    split_candidate_groups,
    ts1_limitation_messages,
)
from inventory_lab.researcher_ui.step_runner import StepRunState


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_seed_bundle(path: Path, *, split: str, visible: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "name": f"{split}_smoke",
                "split": split,
                "candidate_visible": visible,
                "common_random_numbers": True,
                "deterministic_stream_replay": True,
                "seed_ids": [101, 102] if visible else [999991, 999992],
                "num_envs": 4,
                "episode_horizon": 5,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def _write_console_discovery_config(root: Path) -> Path:
    seed_root = root / "seeds"
    search = seed_root / "search.yaml"
    validation = seed_root / "validation.yaml"
    promotion = seed_root / "promotion.yaml"
    _write_seed_bundle(search, split="search", visible=True)
    _write_seed_bundle(validation, split="validation", visible=True)
    _write_seed_bundle(promotion, split="promotion", visible=False)
    path = root / "discovery.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": "planning_console_smoke",
                "schema_version": 1,
                "artifact_root": str(root / "discovery"),
                "trusted_external_artifact_store": True,
                "target": {
                    "scenario": "test_structure_1",
                    "experiment": str(
                        Path(__file__).resolve().parents[2]
                        / "configs"
                        / "experiments"
                        / "ts1_experiment.yaml"
                    ),
                    "primary_metric": "mean_total_cost",
                },
                "candidate": {
                    "family": "direct_policy",
                    "representations": ["direct_policy"],
                    "action_shape": "(B, 375)",
                    "allowed_imports": ["torch"],
                    "mutation_scope": ["candidate_policy"],
                },
                "seeds": {
                    "search": str(search),
                    "validation": str(validation),
                    "promotion": str(promotion),
                    "common_random_numbers": True,
                },
                "gates": [
                    {
                        "name": "baseline_smoke",
                        "kind": "baseline_smoke",
                        "seed_split": "search",
                        "budget": {
                            "timeout_sec": 30,
                            "memory_bytes": -1,
                            "device": "cpu",
                        },
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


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
            },
            {
                "baseline_id": "trivial_no_order",
                "delta_mean_total_cost": -8.0,
                "percent_delta_mean_total_cost": -50.0,
                "common_random_numbers": True,
            },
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
        "human_decision_required": True,
        "approval_authority": "explicit_human_decision_only",
        "automation_approval_allowed": False,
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
        {
            "schema_version": 1,
            "scenario": "test_structure_1",
            "primary_metric": "mean_total_cost",
            "execution": {
                "mode": "local",
                "max_workers": 2,
                "executor_type": "thread",
                "distributed_scheduler": None,
            },
            "max_candidates": 3,
            "existing_evaluated": 0,
            "evaluated_count": 3,
            "evaluated_this_run": 3,
            "passed_count": 2,
            "failed_count": 1,
            "valid_rate": 2 / 3,
            "timeout_rate": 1 / 3,
            "failure_categories": {"timeout": 1},
            "diversity": {
                "unique_keys": 3,
                "by_key": {
                    "centralized_mlp": 1,
                    "decentralized_mlp": 1,
                    "gnn_policy": 1,
                },
                "selected_node_ids": ["node_search", "node_repair"],
            },
            "candidates_per_hour": 120.0,
            "gpu_runtime_sec_total": 0.0,
            "gpu_hours_per_valid_candidate": 0.0,
            "runtime": {
                "wall_clock_sec": 90.0,
                "candidate_runtime_sec_total": 3.25,
                "candidate_runtime_sec_mean": 1.083,
                "candidate_runtime_sec_max": 1.5,
            },
            "memory": {
                "peak_memory_bytes_max": 2048,
                "peak_memory_bytes_mean": 1536,
            },
            "gpu_visibility": {
                "checked_with": "torch.cuda",
                "cuda_available": True,
                "device_count": 1,
                "devices": [{"index": 0, "name": "Synthetic GPU"}],
            },
        },
    )
    _write_json(
        run_dir / "scheduler_summary.json",
        {
            "schema_version": 1,
            "scheduler": {
                "scheduler_type": "local_thread_pool",
                "scheduler_status": "healthy",
                "active_workers": 2,
                "failed_workers": 0,
                "queue_depth": 0,
            },
            "queue_counts": {"passed": 2, "failed": 1},
            "failure_categories": {},
        },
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
                        "inventory-lab discover-evaluate config.yaml --candidate builtin:no_order"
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
    _write_json(
        search_dir / "score.json",
        _score_payload(
            candidate_id="candidate_search",
            status="passed",
            seed_split="search",
            mean_total_cost=12.0,
        ),
    )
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


def _walk_components(component: object):
    if isinstance(component, (list, tuple)):
        for child in component:
            yield from _walk_components(child)
        return
    yield component
    children = getattr(component, "children", None)
    if children is not None:
        yield from _walk_components(children)


def _find_component_with_id(component: object, component_id: object) -> object:
    for item in _walk_components(component):
        if getattr(item, "id", None) == component_id:
            return item
    raise AssertionError(f"component id not found: {component_id!r}")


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


def test_discovery_browser_attaches_artifact_grounded_console_readiness(
    tmp_path: Path,
) -> None:
    run_dir = _write_discovery_run(tmp_path)

    run = load_discovery_run(run_dir)
    readiness = {step.blueprint.step_id: step for step in run.console_readiness}
    runner_step = readiness["ts1-one-click-runner"]
    candidate_store = next(
        check for check in runner_step.output_checks if check.check_id == "candidate_store"
    )

    assert set(readiness) >= {"ts1-one-click-runner", "promotion-build-package"}
    assert candidate_store.status == "passed"
    assert candidate_store.evidence
    assert all("ui_launch" not in evidence.path for evidence in candidate_store.evidence)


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
    assert checklist["Trivial Policy Comparison"] == "ready"
    assert checklist["KPI Decomposition"] == "ready"
    assert checklist["Human Decision"] == "blocked"
    assert checklist["TS1 Readiness Label"] == "warning"
    assert package.baseline_comparisons[0]["baseline_id"] == "ss_policy_ts1"
    assert package.human_decision_present is False
    assert ("mean_total_cost", 8.0) in package.kpi_decomposition
    assert "999991" not in rendered
    assert "999992" not in rendered
    assert "hidden_promotion" not in rendered
    assert package.review.redacted
    assert package.pr_draft is not None and package.pr_draft.redacted


def test_promotion_review_room_marks_explicit_human_decision_ready(
    tmp_path: Path,
) -> None:
    run_dir = _write_discovery_run(tmp_path)
    _write_json(
        run_dir / "human_decisions" / "human_decision_node_repair.json",
        {
            "schema_version": 1,
            "human_decision_id": "human_decision_node_repair",
            "created_at": "2026-05-12T00:00:00+00:00",
            "candidate_id": "node_repair",
            "decision": "accepted",
            "candidate_status": "human_accepted",
            "permission_state": "explicit_human_decision",
            "automation_generated": False,
            "reviewer": "local_reviewer",
            "rationale": "Accepted after reviewing the package.",
            "input_artifact_ids": ["node_repair/champion_review.json"],
            "promotion_review_id": "node_repair/champion_review.json",
            "analysis_report_ids": [],
            "solution_record_ids": [],
            "seed_redaction": {
                "promotion_seed_ids_visible": False,
                "hidden_stress_paths_visible": False,
            },
            "artifact_paths": {},
            "decision_hash": "hash-decision",
        },
    )

    run = load_discovery_run(run_dir)
    package = run.promotion_packages[0]
    checklist = {item.label: item.status for item in package.checklist}

    assert package.human_decision_present is True
    assert checklist["Human Decision"] == "ready"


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
    assert checklist["Trivial Policy Comparison"].status == "blocked"
    assert checklist["KPI Decomposition"].status == "blocked"
    assert checklist["Promotion Findings"].status == "blocked"
    assert checklist["Human Decision"].status == "blocked"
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
    assert [candidate.candidate_id for candidate in gnn_candidates] == ["candidate_promotion"]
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


def test_ops_throughput_view_links_runtime_hardware_and_model_telemetry(
    tmp_path: Path,
) -> None:
    run_dir = _write_discovery_run(tmp_path)
    throughput = json.loads((run_dir / "throughput_summary.json").read_text(encoding="utf-8"))
    throughput.update(
        {
            "failed_count": 0,
            "valid_rate": 1.0,
            "timeout_rate": 0.0,
            "failure_categories": {},
        }
    )
    _write_json(run_dir / "throughput_summary.json", throughput)
    _write_json(
        run_dir / "agent_actions" / "agent_action_latency.json",
        {
            "schema_version": 1,
            "action_id": "agent_action_latency",
            "status": "draft",
            "model_profile": "nvidia/nemotron-test",
            "endpoint_class": "nat",
            "telemetry": {
                "latency_ms": 250.0,
                "retry_count": 1,
                "token_usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "total_tokens": 150,
                },
                "tool_call_count": 3,
            },
        },
    )
    _write_json(
        run_dir / "launch_audits" / "ui_launch_preview.json",
        {
            "schema_version": 1,
            "audit_id": "ui_launch_preview",
            "surface": "config_composer",
            "actor": "local_user_or_service_identity",
            "requested_at": "2026-05-06T00:00:00+00:00",
            "permission_state": "preview_only",
            "command_kind": "discover-run",
            "command_preview": ["uv", "run", "inventory-lab", "discover-run", "config.yaml"],
            "replay_command": ["uv", "run", "inventory-lab", "discover-run", "config.yaml"],
            "launch_kind": "batch",
            "interactive_allowed": False,
            "persistent_output_required": True,
            "allow_blocked": False,
            "redaction_applied": False,
            "leak_scan_status": "not_required",
            "input_artifact_ids": ["run_summary.json"],
            "config_snapshot_path": "config.yaml",
            "config_snapshot_sha256": "abc123",
            "output_root": str(run_dir),
            "expected_outputs": ["candidate_store.json", "throughput_summary.json"],
            "dry_run_status": "passed",
            "execution_status": "not_started",
            "code_revision": "test-sha",
            "environment": {},
            "started_at": None,
            "completed_at": None,
        },
    )

    run = load_discovery_run(run_dir)
    view = ops_throughput_view(run)

    assert view is not None
    assert view.scenario == "test_structure_1"
    assert view.valid_rate == 1.0
    assert view.timeout_rate == 0.0
    assert view.failure_domains == {}
    assert view.queue_counts == {"failed": 1, "passed": 2}
    assert any(row["candidate_id"] == "candidate_repair" for row in view.gate_timings)
    assert view.hardware[0]["hardware"]["device"] == "cpu"
    assert view.telemetry[0].endpoint_class == "nat"
    assert view.telemetry[0].latency_ms == 250.0
    assert view.telemetry[0].retry_count == 1
    assert view.telemetry[0].total_tokens == 150
    assert view.telemetry[0].tool_call_count == 3
    assert len(view.launch_records) == 1
    assert view.launch_records[0].permission_state == "preview_only"
    assert view.launch_records[0].execution_status == "not_started"
    assert view.launch_records[0].launch_kind == "batch"
    assert view.launch_records[0].interactive_allowed is False
    assert view.launch_records[0].allow_blocked is False
    assert view.launch_records[0].redaction_applied is False
    assert view.launch_records[0].leak_scan_status == "not_required"
    assert view.launch_records[0].expected_outputs == (
        "candidate_store.json",
        "throughput_summary.json",
    )
    assert view.scheduler["scheduler_status"] == "healthy"
    assert view.scheduler_artifacts[0].name == "scheduler_summary.json"
    assert ("throughput_summary", str(run_dir / "throughput_summary.json")) in view.artifact_links

    app = create_app(tmp_path)
    rendered = str(app.layout)
    assert "Ops And Throughput View" in rendered
    assert "not ranking evidence" in rendered
    assert "NAT And Model Telemetry" in rendered
    assert "Launch Audits" in rendered
    assert "Scheduler State" in rendered


def test_ops_throughput_view_links_ui_latest_state_for_run_descendant_outputs(
    tmp_path: Path,
) -> None:
    run_dir = _write_discovery_run(tmp_path)
    output_root = run_dir / "evaluations" / "builtin_no_order"
    launch_id = "ui_launch_descendant_output"
    reservation_dir = run_dir.parent / "ui_launches" / launch_id
    state = StepRunState(
        launch_id=launch_id,
        artifact_root=str(run_dir.parent),
        reservation_dir=str(reservation_dir),
        intended_output_root=str(output_root),
        produced_output_root=str(output_root),
        command_kind="discover-evaluate",
        reservation_status="passed",
        execution_status="passed",
        command_preview=(
            "uv",
            "run",
            "inventory-lab",
            "discover-evaluate",
            "config.yaml",
        ),
        expected_outputs=("score.json", "candidate_record.json"),
    )
    _write_json(reservation_dir / "latest_state.json", state.to_payload())

    run = load_discovery_run(run_dir)
    view = ops_throughput_view(run)

    assert view is not None
    records = {record.audit_id: record for record in view.launch_records}
    assert launch_id in records
    assert records[launch_id].output_root == str(output_root)


def test_ops_throughput_view_alerts_degraded_and_failed_run(tmp_path: Path) -> None:
    run_dir = _write_discovery_run(tmp_path)
    candidate_store = json.loads((run_dir / "candidate_store.json").read_text(encoding="utf-8"))
    candidate_store.append(
        {
            "schema_version": 1,
            "node_id": "node_pending",
            "sequence": 3,
            "generation": 1,
            "status": "queued",
            "candidate_ref": "mutation:pending",
            "source_kind": "mutation",
            "family": "direct_policy",
            "representation": "centralized_mlp",
            "policy_search_representation": "centralized_mlp",
            "mutation_kind": "repair",
            "parent_ids": ["node_search"],
            "diversity_key": "centralized_mlp",
            "hypothesis": "queued candidate",
        }
    )
    _write_json(run_dir / "candidate_store.json", candidate_store)
    _write_json(
        run_dir / "throughput_summary.json",
        {
            "schema_version": 1,
            "scenario": "test_structure_1",
            "primary_metric": "mean_total_cost",
            "execution": {"mode": "local", "max_workers": 1, "executor_type": "thread"},
            "evaluated_count": 4,
            "evaluated_this_run": 0,
            "passed_count": 1,
            "failed_count": 3,
            "valid_rate": 0.25,
            "timeout_rate": 0.5,
            "failure_categories": {
                "timeout": 2,
                "memory_budget_exceeded": 1,
                "artifact_write_failure": 1,
            },
            "diversity": {"unique_keys": 1, "by_key": {"centralized_mlp": 4}},
            "runtime": {"wall_clock_sec": 120.0},
            "memory": {"peak_memory_bytes_max": 8_589_934_592},
            "gpu_visibility": {
                "checked_with": "torch.cuda",
                "cuda_available": False,
                "device_count": 0,
                "devices": [],
            },
        },
    )
    _write_json(
        run_dir / "scheduler_summary.json",
        {
            "schema_version": 1,
            "scheduler": {
                "scheduler_type": "local_thread_pool",
                "scheduler_status": "degraded",
                "active_workers": 1,
                "failed_workers": 1,
                "queue_depth": 1,
            },
            "queue_counts": {"passed": 1, "failed": 3, "queued": 1},
            "failure_categories": {"scheduler_worker_failed": 1},
        },
    )
    _write_json(
        run_dir / "agent_actions" / "agent_action_failed.json",
        {
            "schema_version": 1,
            "action_id": "agent_action_failed",
            "status": "failed",
            "endpoint_class": "nat",
            "validation_issues": [
                {"severity": "error", "message": "model timeout", "artifact_id": None}
            ],
        },
    )
    _write_json(
        run_dir / "launch_audits" / "ui_launch_failed.json",
        {
            "schema_version": 1,
            "audit_id": "ui_launch_failed",
            "surface": "config_composer",
            "permission_state": "approved",
            "command_kind": "discover-run",
            "command_preview": ["uv", "run", "inventory-lab", "discover-run", "config.yaml"],
            "dry_run_status": "passed",
            "execution_status": "failed",
            "output_root": str(run_dir),
            "expected_outputs": ["throughput_summary.json"],
            "started_at": "2026-05-06T00:00:00+00:00",
            "completed_at": "2026-05-06T00:01:00+00:00",
        },
    )

    run = load_discovery_run(run_dir)
    view = ops_throughput_view(run)

    assert view is not None
    alert_categories = {alert.category for alert in view.alerts}
    assert {
        "invalid_candidate_rate",
        "timeout_rate",
        "stalled_queue",
        "memory_budget",
        "artifact_write",
        "gpu_visibility",
        "agent_workflow",
        "launch_audit",
    } <= alert_categories
    assert view.queue_counts["queued"] == 1
    assert view.failure_domains["scheduler"] == 1
    assert view.telemetry[0].failure_count == 2
    assert view.launch_records[0].execution_status == "failed"


def test_ops_throughput_view_flags_running_unapproved_launch(tmp_path: Path) -> None:
    run_dir = _write_discovery_run(tmp_path)
    _write_json(
        run_dir / "launch_audits" / "ui_launch_unapproved_running.json",
        {
            "schema_version": 1,
            "audit_id": "ui_launch_unapproved_running",
            "surface": "config_composer",
            "permission_state": "preview_only",
            "command_kind": "discover-run",
            "command_preview": ["uv", "run", "inventory-lab", "discover-run", "config.yaml"],
            "dry_run_status": "passed",
            "execution_status": "running",
            "output_root": str(run_dir),
            "expected_outputs": ["throughput_summary.json"],
            "started_at": "2026-05-06T00:00:00+00:00",
            "completed_at": None,
        },
    )

    run = load_discovery_run(run_dir)
    view = ops_throughput_view(run)

    assert view is not None
    assert {alert.category for alert in view.alerts} >= {"launch_permission"}


def test_ops_throughput_view_distinguishes_failure_domains(tmp_path: Path) -> None:
    run_dir = _write_discovery_run(tmp_path)
    _write_json(
        run_dir / "throughput_summary.json",
        {
            "schema_version": 1,
            "evaluated_count": 4,
            "passed_count": 0,
            "failed_count": 4,
            "valid_rate": 0.0,
            "timeout_rate": 0.0,
            "failure_categories": {
                "invariant_failure": 1,
                "scheduler_dispatch_failed": 1,
                "agent_workflow_failure": 1,
                "artifact_write_failure": 1,
            },
        },
    )

    run = load_discovery_run(run_dir)
    view = ops_throughput_view(run)

    assert view is not None
    assert view.failure_domains == {
        "agent_workflow": 1,
        "artifact_io": 1,
        "evaluator": 1,
        "scheduler": 1,
    }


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
    _write_json(
        run_dir / "candidate_001" / "score.json",
        _score_payload(
            candidate_id="candidate_001",
            status="passed",
            seed_split="search",
        ),
    )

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
    assert "Artifact Browser" in rendered
    assert "Discovery Loop Console" in rendered
    assert "artifact-run-picker" in rendered
    assert "artifact-run-detail" in rendered
    assert "Promotion Review Room" in rendered
    assert "no approval authority" in rendered


def test_discovery_console_approval_gate_controls_run_button(tmp_path: Path) -> None:
    run_dir = _write_discovery_run(tmp_path)
    config_path = _write_console_discovery_config(tmp_path)
    run_summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    run_summary["discovery_config"] = str(config_path)
    _write_json(run_dir / "run_summary.json", run_summary)
    state = load_browser_state(tmp_path)
    set_cached_state(state)
    run = state.runs[0]
    spec = _build_console_step_spec(
        run,
        "smoke-review-builtin",
        selected_idea_ids=(),
        selected_task_packet=None,
        selected_candidate_node=None,
        runner_gate=None,
        runner_single_gate=False,
        runner_resume=None,
        runner_max_candidates=None,
        runner_max_workers=None,
        human_decision=None,
        human_reviewer="",
        human_rationale="",
        human_accepted_confirmed=False,
    )

    assert spec is not None
    assert spec.preview.dry_run_status == "passed"
    assert spec.readiness.launch_ready is True
    assert _launch_block_reason(spec, "preview_only", None) == (
        "Explicit approval is required before launch."
    )

    preview_card = _render_discovery_step_card(
        run_key=run.key,
        spec=spec,
        approval_state="preview_only",
    )
    approved_card = _render_discovery_step_card(
        run_key=run.key,
        spec=spec,
        approval_state="approved",
    )
    preview_run = _find_component_with_id(
        preview_card,
        {"type": "discovery-step-run", "step_id": "smoke-review-builtin"},
    )
    approved_run = _find_component_with_id(
        approved_card,
        {"type": "discovery-step-run", "step_id": "smoke-review-builtin"},
    )

    assert preview_run.disabled is True
    assert approved_run.disabled is False


def test_artifact_refresh_updates_browser_detail_after_new_file(tmp_path: Path) -> None:
    run_dir = _write_discovery_run(tmp_path)
    app = create_app(tmp_path)
    assert app.layout is not None
    run_key = get_cached_state().runs[0].key

    _write_json(run_dir / "scheduler_summary.json", {"scheduler": {"status": "healthy"}})
    options, selected, detail = update_artifact_run(0, run_key, str(tmp_path))
    refreshed = get_cached_state().get_run(selected)

    assert options[0]["value"] == run_key
    assert selected == run_key
    assert refreshed is not None
    assert any(artifact.name == "scheduler_summary.json" for artifact in refreshed.artifacts)
    assert "scheduler_summary.json" in str(detail)


def test_discovery_console_runner_state_renders_live_status_sections(tmp_path: Path) -> None:
    output_root = tmp_path / "artifacts" / "discovery" / "run-001"
    state = StepRunState(
        launch_id="ui_launch_status",
        artifact_root=str(output_root.parent),
        reservation_dir=str(output_root.parent / "ui_launches" / "ui_launch_status"),
        intended_output_root=str(output_root),
        produced_output_root=str(output_root),
        command_kind="evaluate",
        reservation_status="running",
        execution_status="running",
        stdout_tail="stdout line",
        stderr_tail="stderr line",
        journal_tail=({"event_type": "candidate_evaluated", "payload": {"node_id": "n1"}},),
        artifact_snapshot={"summary.json": {"size": 10}},
        artifact_changes=({"path": "summary.json", "event": "created"},),
        output_checks=(
            {"label": "summary.json", "status": "passed", "findings": []},
            {"label": "episodes.parquet", "status": "failed", "findings": []},
        ),
        validator_status="failed",
    )

    rendered = str(_render_runner_state(state))

    assert "Artifact Heartbeat" in rendered
    assert "Last Journal Event" in rendered
    assert "Typed Outputs" in rendered
    assert "stdout line" in rendered
    assert "stderr line" in rendered
    assert "episodes.parquet" in rendered


def test_artifact_cards_have_stable_deeplink_ids(tmp_path: Path) -> None:
    run_dir = _write_discovery_run(tmp_path)
    state = load_browser_state(tmp_path)
    set_cached_state(state)
    detail = update_artifact_run(0, state.runs[0].key, str(tmp_path))[2]
    expected_id = _artifact_dom_id(str(run_dir / "run_summary.json"))

    _find_component_with_id(detail, expected_id)
