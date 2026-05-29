"""Human interaction, explicit decisions, and stop-condition tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from inventory_lab.discovery.artifacts import DiscoveryArtifactStore
from inventory_lab.discovery.human_interaction import record_human_decision
from inventory_lab.discovery.ideas import create_idea_record, write_idea_records
from inventory_lab.discovery.models import SolutionDatabaseRecord
from inventory_lab.discovery.planning import run_discover_plan_candidates
from inventory_lab.discovery.solution_db import (
    append_solution_database_records,
    load_solution_database,
    stable_record_hash,
)
from tests.regression.deep_agents_fixtures import MockAgentExecutor

NOW = "2026-05-07T00:00:00+00:00"
HIDDEN_SEEDS = [999_991, 999_992]


def test_interactive_idea_selection_records_explicit_human_choice(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "interactive_run"
    store = DiscoveryArtifactStore(run_dir)
    ideas = [
        _idea("idea_keep", tag="gnn_policy"),
        _idea("idea_other", tag="centralized_mlp"),
    ]
    write_idea_records(store, ideas, hidden_seed_ids=HIDDEN_SEEDS)
    agent_executor = MockAgentExecutor()

    result = run_discover_plan_candidates(
        config,
        run_dir=run_dir,
        idea_ids=["idea_keep"],
        idea_budget=1,
        candidate_budget=1,
        combine=False,
        interactive=True,
        agent_executor=agent_executor,
    )

    assert result.selector_decision.selected_idea_ids == ["idea_keep"]
    assert result.selector_decision.user_preferences["interactive"] is True
    assert result.selector_decision.user_preferences["selection_source"] == "human_cli"
    assert result.interactive_selection_path is not None
    selection = json.loads(result.interactive_selection_path.read_text(encoding="utf-8"))
    assert selection["permission_state"] == "explicit_human_selection"
    assert selection["selected_idea_ids"] == ["idea_keep"]
    assert str(HIDDEN_SEEDS[0]) not in result.interactive_selection_path.read_text(encoding="utf-8")


def test_record_human_decision_appends_explicit_solution_memory_status(
    tmp_path: Path,
) -> None:
    run_dir = _run_with_solution_record(tmp_path)

    result = record_human_decision(
        run_dir,
        candidate_id="candidate_001",
        decision="accepted",
        reviewer="local_reviewer",
        rationale="Accepted after reviewing held-out aggregate evidence.",
    )

    assert result.decision_path.exists()
    assert result.decision_record.candidate_status == "human_accepted"
    persisted_decision = json.loads(result.decision_path.read_text(encoding="utf-8"))
    assert persisted_decision["artifact_paths"]["human_decision"] == str(result.decision_path)
    assert persisted_decision["permission_state"] == "explicit_human_decision"
    assert persisted_decision["automation_generated"] is False
    assert persisted_decision["decision_hash"] == stable_record_hash(
        {key: value for key, value in persisted_decision.items() if key != "decision_hash"}
    )
    records = load_solution_database(run_dir)
    assert [record.candidate_status for record in records] == [
        "promotion_candidate",
        "human_accepted",
    ]
    assert records[-1].human_decision_id == result.decision_record.human_decision_id
    assert records[-1].artifact_paths["human_decision"] == str(result.decision_path)


def test_record_human_acceptance_requires_promotion_review_reference(
    tmp_path: Path,
) -> None:
    run_dir = _run_with_solution_record(tmp_path, promotion_review_id=None)

    with pytest.raises(ValueError, match="promotion review artifact reference"):
        record_human_decision(
            run_dir,
            candidate_id="candidate_001",
            decision="accepted",
            reviewer="local_reviewer",
            rationale="Cannot accept without a promotion package.",
        )


def test_record_human_acceptance_requires_promotion_candidate_status(
    tmp_path: Path,
) -> None:
    run_dir = _run_with_solution_record(tmp_path, candidate_status="validation_win")

    with pytest.raises(ValueError, match="promotion_candidate"):
        record_human_decision(
            run_dir,
            candidate_id="candidate_001",
            decision="accepted",
            reviewer="local_reviewer",
            rationale="Cannot accept a non-promotion candidate.",
        )


def test_record_human_decision_rejects_hidden_seed_leaking_rationale(
    tmp_path: Path,
) -> None:
    run_dir = _run_with_solution_record(tmp_path)

    with pytest.raises(Exception, match=str(HIDDEN_SEEDS[0])):
        record_human_decision(
            run_dir,
            candidate_id="candidate_001",
            decision="rejected",
            reviewer="local_reviewer",
            rationale=f"Reject after inspecting hidden seed {HIDDEN_SEEDS[0]}.",
        )


def test_selector_stop_conditions_and_budgets_are_explicit(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "budget_run"
    store = DiscoveryArtifactStore(run_dir)
    write_idea_records(
        store,
        [_idea("idea_budget", tag="gnn_policy")],
        hidden_seed_ids=HIDDEN_SEEDS,
    )
    agent_executor = MockAgentExecutor()

    result = run_discover_plan_candidates(
        config,
        run_dir=run_dir,
        idea_budget=1,
        candidate_budget=1,
        combine=False,
        agent_executor=agent_executor,
    )

    assert result.selector_decision.stop_condition_status == "continue"
    assert result.selector_decision.next_actions
    assert result.task_packet_bundle is not None


def _run_with_solution_record(
    tmp_path: Path,
    *,
    candidate_status: str = "promotion_candidate",
    promotion_review_id: str | None = "champion_review",
) -> Path:
    run_dir = tmp_path / "human_run"
    run_dir.mkdir()
    config_path = _discovery_config(tmp_path)
    (run_dir / "run_summary.json").write_text(
        json.dumps({"schema_version": 1, "discovery_config": str(config_path)}),
        encoding="utf-8",
    )
    record = SolutionDatabaseRecord(
        solution_record_id="solution_001",
        candidate_id="candidate_001",
        candidate_status=candidate_status,
        family="direct_policy",
        representation="gnn_policy",
        hypothesis="candidate reduces total cost",
        idea_ids=["idea_001"],
        lineage={"parent_ids": []},
        prompt_ids=["prompt_001"],
        task_packet_id="task_001",
        review_record_ids=["review_001"],
        evaluation_gate_result_ids=["gate_001"],
        analysis_report_ids=["analysis_001"],
        code_config_hashes={"candidate_code": "hash-code"},
        artifact_paths={"analysis_report": "analysis/candidate_001/analysis_report.json"},
        seed_redacted_summary={
            "promotion_seed_ids_visible": False,
            "hidden_stress_paths_visible": False,
        },
        created_at=NOW,
        updated_at=NOW,
        record_hash="hash-solution",
        promotion_review_id=promotion_review_id,
    )
    append_solution_database_records(run_dir, [record], hidden_seed_ids=HIDDEN_SEEDS)
    return run_dir


def _idea(idea_id: str, *, tag: str):
    return create_idea_record(
        idea_id=idea_id,
        created_at=NOW,
        source="baseline_pack_001",
        mechanism=f"{idea_id} mechanism",
        expected_kpi_impact={"mean_total_cost": "decrease"},
        novelty_diversity_tag=tag,
        risk="low",
        mutation_surface=["candidate_policy"],
        prior_evidence_artifact_ids=["baseline_pack_001"],
        evaluation_cost_estimate={"gate": "search"},
        ablation_requirements=["single_idea"],
    )


def _discovery_config(tmp_path: Path) -> Path:
    search = _seed_bundle(tmp_path, "search_test", "search", True, [11])
    validation = _seed_bundle(tmp_path, "validation_test", "validation", True, [33])
    promotion = _seed_bundle(
        tmp_path,
        "hidden_promotion_test",
        "promotion",
        False,
        HIDDEN_SEEDS,
    )
    return _write_yaml(
        tmp_path / "discovery_human_interaction.yaml",
        {
            "name": "discovery_human_interaction_test",
            "schema_version": 1,
            "artifact_root": "artifacts/discovery",
            "target": {
                "scenario": "baseline_structure",
                "experiment": "configs/experiments/baseline_experiment.yaml",
                "primary_metric": "mean_total_cost",
            },
            "candidate": {
                "family": "direct_policy",
                "representations": ["centralized_mlp", "decentralized_mlp", "gnn_policy"],
                "policy_search_representations": [
                    "centralized_mlp",
                    "decentralized_mlp",
                    "gnn_policy",
                ],
                "implementation_mechanisms": ["agent_candidate"],
                "action_formats": ["raw_representation"],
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
                    "budget": {"timeout_sec": 5, "memory_bytes": -1, "device": "cpu"},
                }
            ],
        },
    )


def _seed_bundle(
    tmp_path: Path,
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


def _write_yaml(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path
