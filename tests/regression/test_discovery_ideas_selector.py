"""Idea, selector, and combination artifact tests."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from inventory_lab.config.discovery import DiscoveryContextBudgetConfig
from inventory_lab.discovery.artifacts import DiscoveryArtifactSeedLeakError, DiscoveryArtifactStore
from inventory_lab.discovery.combination import (
    CombinationConflictError,
    IdeaCombinationPlan,
    plan_idea_combination,
    write_combination_plan,
)
from inventory_lab.discovery.evidence_memory import CandidateEvidenceMemory
from inventory_lab.discovery.ideas import (
    IdeaCatalog,
    _load_indexed_idea_records,
    create_idea_record,
    idea_index_compact_summary_hash,
    idea_index_entry,
    write_idea_records,
)
from inventory_lab.discovery.models import (
    CandidateBudgets,
    CandidateHashes,
    CandidateRecord,
    DiscoveryContextPack,
    DiscoveryEvidencePack,
    DiscoveryScore,
    IdeaRecord,
    SelectorDecision,
)
from inventory_lab.discovery.planning import run_discover_plan_candidates
from inventory_lab.discovery.runner import CandidateStore, RunnerNode
from inventory_lab.discovery.selector import (
    EvidenceBackedSelector,
    SelectorCandidateEvidence,
    candidate_evidence_from_runner_node,
    load_latest_selector_decision,
    write_selector_decision,
)
from inventory_lab.run import run_discover_suggest
from tests.regression.deep_agents_fixtures import MockAgentExecutor

NOW = "2026-05-06T00:00:00+00:00"


def _idea(
    idea_id: str,
    *,
    tag: str,
    risk: str = "low",
    mutation_surface: list[str] | None = None,
    compatible: list[str] | None = None,
    conflicting: list[str] | None = None,
    status: str = "proposed",
) -> IdeaRecord:
    return create_idea_record(
        idea_id=idea_id,
        created_at=NOW,
        source="baseline_pack_001",
        mechanism=f"{idea_id} mechanism from baseline and candidate artifacts",
        expected_kpi_impact={"mean_total_cost": "decrease"},
        novelty_diversity_tag=tag,
        risk=risk,
        mutation_surface=mutation_surface or ["candidate_policy"],
        prior_evidence_artifact_ids=["baseline_pack_001"],
        evaluation_cost_estimate={"gate": "search"},
        compatible_idea_ids=compatible or [],
        conflicting_idea_ids=conflicting or [],
        ablation_requirements=["single_idea"],
        status=status,  # type: ignore[arg-type]
    )


def test_idea_artifacts_write_individual_records_and_index(tmp_path: Path) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    ideas = [
        _idea("idea_policy", tag="policy_representation"),
        _idea("idea_risk", tag="risk_guardrail", risk="medium"),
    ]

    paths = write_idea_records(store, ideas, hidden_seed_ids=[999_991])

    assert [path.name for path in paths] == ["idea_policy.json", "idea_risk.json"]
    assert store.read_json("ideas/idea_policy.json", IdeaRecord).idea_id == "idea_policy"
    index = json.loads((tmp_path / "ideas" / "index.json").read_text(encoding="utf-8"))
    assert [entry["idea_id"] for entry in index["ideas"]] == ["idea_policy", "idea_risk"]
    for entry in index["ideas"]:
        assert entry["lifecycle_status"] == entry["status"] == "proposed"
        assert entry["catalog_visibility"] == "active"
        assert entry["inclusion_reason"] == "active_idea_from_live_index"
        assert entry["full_record_hash"]
        assert entry["compact_summary_hash"] == idea_index_compact_summary_hash(entry)
        assert entry["replacement_idea_id"] is None
        assert entry["supersedes_idea_ids"] == []
    index_lines = (tmp_path / "ideas" / "index.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(index_lines) == 2


def test_idea_artifact_seed_scan_rejects_hidden_promotion_seed(tmp_path: Path) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    leaking = create_idea_record(
        idea_id="idea_leak",
        created_at=NOW,
        source="baseline_pack_001",
        mechanism="accidentally references hidden seed 999991",
        expected_kpi_impact={"mean_total_cost": "decrease"},
        novelty_diversity_tag="policy_representation",
        risk="medium",
        mutation_surface=["candidate_policy"],
        evaluation_cost_estimate={"gate": "search"},
    )

    with pytest.raises(DiscoveryArtifactSeedLeakError, match="999991"):
        write_idea_records(store, [leaking], hidden_seed_ids=[999_991])


def test_selector_decision_covers_diversity_pareto_near_miss_and_failures(
    tmp_path: Path,
) -> None:
    ideas = [
        _idea("idea_centralized", tag="centralized_mlp", risk="medium"),
        _idea("idea_decentralized", tag="decentralized_mlp"),
        _idea("idea_gnn", tag="gnn_policy"),
        _idea("idea_duplicate_gnn", tag="gnn_policy", risk="high"),
    ]
    candidates = [
        _candidate("champion", status="champion", metric=5.0, runtime=9.0),
        _candidate("pareto_fast", status="search_win", metric=7.0, runtime=1.0),
        _candidate("near_miss", status="valid_but_worse", metric=7.2, runtime=2.0),
        _candidate("failure", status="interesting_failure", metric=None, failure="timeout"),
    ]

    decision = EvidenceBackedSelector(idea_budget=3, candidate_budget=3).select(
        ideas=ideas,
        candidates=candidates,
        input_artifact_ids=["baseline_pack_001", "candidate_store.json"],
        user_preferences={"prefer_tags": ["gnn_policy"]},
        created_at=NOW,
    )
    path = write_selector_decision(
        DiscoveryArtifactStore(tmp_path),
        decision,
        hidden_seed_ids=[999_991],
    )

    loaded = DiscoveryArtifactStore(tmp_path).read_json(
        f"selector/{decision.selector_decision_id}.json",
        SelectorDecision,
    )
    assert path.exists()
    assert loaded == decision
    assert set(decision.selected_idea_ids) == {
        "idea_centralized",
        "idea_decentralized",
        "idea_gnn",
    }
    assert "champion" in decision.selected_candidate_ids
    assert "pareto_fast" in decision.pareto_context["candidate_ids"]
    assert "near_miss" in decision.near_miss_context["candidate_ids"]
    assert decision.interesting_failure_context["failure_categories"] == {"timeout": 1}
    assert decision.diversity_coverage["idea_tags"] == {
        "centralized_mlp": 1,
        "decentralized_mlp": 1,
        "gnn_policy": 1,
    }


def test_load_latest_selector_decision_uses_write_time_not_hash_filename(
    tmp_path: Path,
) -> None:
    store = DiscoveryArtifactStore(tmp_path)
    base = EvidenceBackedSelector(idea_budget=1, candidate_budget=1).select(
        ideas=[_idea("idea_current", tag="centralized_mlp")],
        input_artifact_ids=["context/context_pack.json"],
        created_at=NOW,
    )
    stale = base.model_copy(
        update={
            "selector_decision_id": "selector_z_stale",
            "selected_idea_ids": ["idea_stale"],
        }
    )
    current = base.model_copy(
        update={
            "selector_decision_id": "selector_a_current",
            "selected_idea_ids": ["idea_current"],
        }
    )
    stale_path = write_selector_decision(store, stale)
    current_path = write_selector_decision(store, current)
    os.utime(stale_path, (100, 100))
    os.utime(current_path, (200, 200))

    loaded = load_latest_selector_decision(tmp_path)

    assert loaded is not None
    assert loaded.selector_decision_id == "selector_a_current"
    assert loaded.selected_idea_ids == ["idea_current"]


def test_combination_plan_records_lineage_and_ablation_plan(tmp_path: Path) -> None:
    ideas = [
        _idea("idea_a", tag="centralized_mlp", compatible=["idea_b"]),
        _idea("idea_b", tag="risk_guardrail", compatible=["idea_a"]),
    ]

    plan = plan_idea_combination(
        ideas,
        allowed_mutation_surface=["candidate_policy", "candidate_config"],
        created_at=NOW,
    )
    path = write_combination_plan(
        DiscoveryArtifactStore(tmp_path),
        plan,
        hidden_seed_ids=[999_991],
    )
    loaded = DiscoveryArtifactStore(tmp_path).read_json(
        f"combinations/{plan.combination_plan_id}.json",
        IdeaCombinationPlan,
    )

    assert path.exists()
    assert loaded.idea_ids == ["idea_a", "idea_b"]
    assert set(loaded.parent_idea_ids) == {"idea_a", "idea_b"}
    assert [arm["arm_id"] for arm in loaded.ablation_plan["required_arms"]] == [
        "baseline",
        "single_idea_a",
        "single_idea_b",
        "combined",
    ]
    assert "candidate_policy" in loaded.mutation_surface


def test_combination_rejects_disallowed_or_conflicting_mutation_surface() -> None:
    disallowed = [
        _idea("idea_a", tag="centralized_mlp"),
        _idea("idea_modeling", tag="modeling", mutation_surface=["simulator_transition"]),
    ]
    with pytest.raises(CombinationConflictError, match="disallowed mutation surface"):
        plan_idea_combination(disallowed, allowed_mutation_surface=["candidate_policy"])

    disguised_disallowed = [
        _idea("idea_a", tag="centralized_mlp"),
        _idea(
            "idea_modeling",
            tag="modeling",
            mutation_surface=["candidate_config simulator_transition"],
        ),
    ]
    with pytest.raises(CombinationConflictError, match="disallowed mutation surface"):
        plan_idea_combination(
            disguised_disallowed,
            allowed_mutation_surface=["candidate_policy", "candidate_config"],
        )

    conflicting = [
        _idea("idea_a", tag="centralized_mlp", conflicting=["idea_b"]),
        _idea("idea_b", tag="risk_guardrail"),
    ]
    with pytest.raises(CombinationConflictError, match="conflicting ideas"):
        plan_idea_combination(
            conflicting,
            allowed_mutation_surface=["candidate_policy", "candidate_config"],
        )


def test_combination_accepts_candidate_local_nested_mutation_surfaces() -> None:
    ideas = [
        _idea(
            "idea_policy",
            tag="decentralized_mlp",
            mutation_surface=[
                "action_representation:dynamic_threshold",
                "candidate_policy.decentralized_mlp",
                "candidate_visible_adjacency_usage",
                "implementation_mechanism:action_scale_probe",
                "candidate_policy representation: action_scale_probe",
                "candidate_policy representation: decentralized_mlp",
                "candidate_policy representation: dynamic_threshold",
                "policy_search_representation:decentralized_mlp",
                "policy_search_representation:gnn_policy",
                "representation:base_stock",
            ],
        ),
        _idea(
            "idea_config",
            tag="residual_config",
            mutation_surface=[
                "action_clipping_config",
                "aggregation_type",
                "bias_floor_parameters",
                "candidate_config action clipping/temperature for candidate outputs",
                "candidate_config global action multiplier",
                "candidate_config hidden width/depth",
                "candidate_config.residual_scale",
                "feature_normalization_config",
                "group_scale_parameters",
                "index_embedding_dim",
                "message_passing_depth",
                "order_clamp_config",
                "output_head_config",
                "shared_weight_config",
                "torch_module:activation",
                "torch_module:hidden_width",
            ],
        ),
    ]

    plan = plan_idea_combination(
        ideas,
        allowed_mutation_surface=["candidate_policy", "candidate_config"],
        created_at=NOW,
    )

    assert plan.idea_ids == ["idea_config", "idea_policy"]
    assert plan.conflict_checks["disallowed_mutation_surface"] == []
    assert plan.mutation_surface == [
        "action_clipping_config",
        "action_representation:dynamic_threshold",
        "aggregation_type",
        "bias_floor_parameters",
        "candidate_config action clipping/temperature for candidate outputs",
        "candidate_config global action multiplier",
        "candidate_config hidden width/depth",
        "candidate_config.residual_scale",
        "candidate_policy representation: action_scale_probe",
        "candidate_policy representation: decentralized_mlp",
        "candidate_policy representation: dynamic_threshold",
        "candidate_policy.decentralized_mlp",
        "candidate_visible_adjacency_usage",
        "feature_normalization_config",
        "group_scale_parameters",
        "implementation_mechanism:action_scale_probe",
        "index_embedding_dim",
        "message_passing_depth",
        "order_clamp_config",
        "output_head_config",
        "policy_search_representation:decentralized_mlp",
        "policy_search_representation:gnn_policy",
        "representation:base_stock",
        "shared_weight_config",
        "torch_module:activation",
        "torch_module:hidden_width",
    ]


def test_combination_accepts_graph_feature_normalization_without_graph_semantic_mutation() -> None:
    ideas = [
        _idea(
            "idea_gnn_policy",
            tag="gnn_policy",
            mutation_surface=[
                "candidate_policy.gnn_message_passing_depth",
                "candidate_policy.node_edge_embedding_size",
            ],
        ),
        _idea(
            "idea_graph_feature_config",
            tag="graph_feature_config",
            mutation_surface=["candidate_config.graph_feature_normalization"],
        ),
    ]

    plan = plan_idea_combination(
        ideas,
        allowed_mutation_surface=["candidate_policy", "candidate_config"],
        created_at=NOW,
    )

    assert plan.conflict_checks["disallowed_mutation_surface"] == []
    assert "candidate_config.graph_feature_normalization" in plan.mutation_surface

    for forbidden_surface in (
        "candidate_config graph semantics",
        "candidate_config.graph_topology_schema",
    ):
        protected_graph_mutation = [
            _idea("idea_policy", tag="centralized_mlp"),
            _idea(
                "idea_protected_graph_config",
                tag="modeling",
                mutation_surface=[forbidden_surface],
            ),
        ]
        with pytest.raises(CombinationConflictError, match="disallowed mutation surface"):
            plan_idea_combination(
                protected_graph_mutation,
                allowed_mutation_surface=["candidate_policy", "candidate_config"],
            )


def test_combination_accepts_graph_smoothed_policy_descriptor() -> None:
    ideas = [
        _idea(
            "idea_graph_smoothed_policy",
            tag="gnn_policy",
            mutation_surface=[
                "candidate_policy: gnn_policy or graph-smoothed threshold adapter",
                "candidate_policy: graph-aware inventory threshold head",
            ],
        ),
        _idea(
            "idea_smoothing_config",
            tag="graph_smoothing_config",
            mutation_surface=["candidate_config.smoothing_alpha"],
        ),
    ]

    plan = plan_idea_combination(
        ideas,
        allowed_mutation_surface=["candidate_policy", "candidate_config"],
        created_at=NOW,
    )

    assert plan.conflict_checks["disallowed_mutation_surface"] == []
    assert (
        "candidate_policy: gnn_policy or graph-smoothed threshold adapter" in plan.mutation_surface
    )
    assert "candidate_policy: graph-aware inventory threshold head" in plan.mutation_surface

    protected_graph_mutation = [
        _idea("idea_policy", tag="centralized_mlp"),
        _idea(
            "idea_graph_modeling",
            tag="modeling",
            mutation_surface=["candidate_policy: graph topology semantics"],
        ),
    ]
    with pytest.raises(CombinationConflictError, match="disallowed mutation surface"):
        plan_idea_combination(
            protected_graph_mutation,
            allowed_mutation_surface=["candidate_policy", "candidate_config"],
        )


def test_combination_accepts_candidate_local_demand_ema_without_demand_semantic_mutation() -> None:
    ideas = [
        _idea(
            "idea_dynamic_policy",
            tag="dynamic_threshold",
            mutation_surface=[
                "candidate_policy.dynamic_threshold_formula",
                "candidate_config.demand_ema_alpha",
            ],
        ),
        _idea(
            "idea_pipeline_config",
            tag="pipeline_gain",
            mutation_surface=["candidate_config.pipeline_gain"],
        ),
    ]

    plan = plan_idea_combination(
        ideas,
        allowed_mutation_surface=["candidate_policy", "candidate_config"],
        created_at=NOW,
    )

    assert plan.conflict_checks["disallowed_mutation_surface"] == []
    assert "candidate_config.demand_ema_alpha" in plan.mutation_surface

    protected_demand_mutation = [
        _idea("idea_policy", tag="centralized_mlp"),
        _idea(
            "idea_demand_modeling",
            tag="modeling",
            mutation_surface=["candidate_config.demand_model"],
        ),
    ]
    with pytest.raises(CombinationConflictError, match="disallowed mutation surface"):
        plan_idea_combination(
            protected_demand_mutation,
            allowed_mutation_surface=["candidate_policy", "candidate_config"],
        )


def test_combination_uses_structured_mutation_surface_contract() -> None:
    ideas = [
        _idea(
            "idea_structured_policy",
            tag="gnn_policy",
            mutation_surface=[
                {
                    "owner": "candidate_policy",
                    "surface_key": "graph_aware_threshold_head",
                    "description": (
                        "Candidate-local graph-aware threshold head using visible adjacency "
                        "near baseline cost and reward comparisons."
                    ),
                    "mdp_semantic_change": False,
                }
            ],
        ),
        _idea(
            "idea_structured_config",
            tag="dynamic_threshold",
            mutation_surface=[
                {
                    "owner": "candidate_config",
                    "surface_key": "demand_ema_alpha",
                    "description": (
                        "Candidate-local EMA of visible demand history for baseline, cost, "
                        "and reward feature context."
                    ),
                    "mdp_semantic_change": False,
                }
            ],
        ),
    ]

    plan = plan_idea_combination(
        ideas,
        allowed_mutation_surface=["candidate_policy", "candidate_config"],
        created_at=NOW,
    )
    decision = EvidenceBackedSelector(idea_budget=2).select(
        ideas=ideas,
        input_artifact_ids=["ideas/index.jsonl"],
        combination_plan_id=plan.combination_plan_id,
        created_at=NOW,
    )

    assert plan.conflict_checks["allowed_mutation_surface"] == [
        "candidate_config",
        "candidate_policy",
    ]
    assert plan.conflict_checks["disallowed_mutation_surface"] == []
    assert plan.mutation_surface == [
        "candidate_config.demand_ema_alpha",
        "candidate_policy.graph_aware_threshold_head",
    ]
    assert decision.diversity_coverage["mutation_surface_owners"] == {
        "candidate_config": 1,
        "candidate_policy": 1,
    }


@pytest.mark.parametrize(
    "surface",
    [
        {
            "owner": "reward",
            "surface_key": "candidate_local_policy",
            "description": "Candidate-local policy edit.",
            "mdp_semantic_change": False,
        },
        {
            "owner": "candidate_policy",
            "surface_key": "reward_formula",
            "description": "Candidate-local policy edit.",
            "mdp_semantic_change": False,
        },
        {
            "owner": "candidate_policy",
            "surface_key": "candidate_local_policy",
            "description": "Candidate-local policy edit with omitted MDP semantic flag.",
        },
    ],
)
def test_combination_rejects_structured_forbidden_or_incomplete_mutation_contract(
    surface: dict[str, object],
) -> None:
    malformed = _idea("idea_modeling", tag="modeling").model_copy(
        update={"mutation_surface": [surface], "mutation_surface_contract": []}
    )
    ideas = [_idea("idea_policy", tag="centralized_mlp"), malformed]

    with pytest.raises(CombinationConflictError, match="disallowed mutation surface"):
        plan_idea_combination(
            ideas,
            allowed_mutation_surface=["candidate_policy", "candidate_config"],
        )


def test_discover_suggest_and_plan_candidates_write_planning_artifacts(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "planning_cli_run"
    agent_executor = MockAgentExecutor()

    suggest = run_discover_suggest(
        config,
        output=run_dir,
        idea_budget=3,
        user_preference_tags=["gnn_policy"],
        agent_executor=agent_executor,
    )

    assert len(suggest.ideas) == 3
    assert suggest.index_path.exists()
    assert "999991" not in json.dumps(
        json.loads((run_dir / "ideas" / "index.json").read_text(encoding="utf-8")),
        sort_keys=True,
    )

    plan = run_discover_plan_candidates(
        config,
        run_dir=run_dir,
        idea_budget=3,
        candidate_budget=2,
        combine=True,
        user_preference_tags=["gnn_policy"],
        agent_executor=agent_executor,
    )

    assert plan.selector_decision_path.exists()
    assert plan.selector_decision.selected_idea_ids
    assert plan.task_packet_bundle is not None
    assert "999991" not in plan.selector_decision_path.read_text(encoding="utf-8")
    assert plan.idea_catalog_budget_report is not None
    assert plan.idea_catalog_budget_report["included_count"] == 3
    assert plan.idea_catalog_budget_report["inclusion_reason"] == "active_idea_from_live_index"
    assert plan.context_pack_path is not None
    context_pack = DiscoveryContextPack.model_validate(
        json.loads(plan.context_pack_path.read_text(encoding="utf-8"))
    )
    assert context_pack.context_pack_id == plan.context_pack_id
    assert context_pack.context_pack_hash == plan.context_pack_hash
    assert [entry.idea_id for entry in context_pack.idea_catalog] == [
        "idea_mock_0",
        "idea_mock_1",
        "idea_mock_2",
    ]
    trace_inputs = {
        artifact_id
        for trace in plan.agent_result.traces
        for artifact_id in trace.input_artifact_ids
    }
    assert trace_inputs == {"context/context_pack.json"}
    assert all(
        trace.telemetry.get("context_pack_id") == context_pack.context_pack_id
        and trace.telemetry.get("context_pack_hash") == context_pack.context_pack_hash
        and trace.telemetry.get("input_hash") == context_pack.context_pack_hash
        for trace in plan.agent_result.traces
    )


def _candidate(
    candidate_id: str,
    *,
    status: str,
    metric: float | None,
    runtime: float = 1.0,
    failure: str | None = None,
) -> SelectorCandidateEvidence:
    pareto_vector = {}
    if metric is not None:
        pareto_vector["mean_total_cost"] = metric
    if failure is None:
        pareto_vector["runtime_sec"] = runtime
    return SelectorCandidateEvidence(
        candidate_id=candidate_id,
        candidate_status=status,
        family="direct_policy",
        representation="centralized_mlp",
        hypothesis=f"{candidate_id} hypothesis",
        primary_metric=metric,
        pareto_vector=pareto_vector,
        diversity_niche="centralized_mlp",
        failure_category=failure,
        artifact_ids=[f"evaluations/{candidate_id}/score.json"],
    )


def test_candidate_evidence_omits_directory_run_dir_from_artifact_ids() -> None:
    node = SimpleNamespace(
        node_id="cand_0000_no_order_seed_9140b420",
        status="passed",
        family="direct_policy",
        representation="no_order",
        hypothesis="Never ordering seed baseline.",
        primary_metric=10.0,
        runtime_sec=1.0,
        failure_category=None,
        diversity_key="no_order",
        score_path="evaluations/cand_0000_no_order_seed_9140b420/score.json",
        candidate_record_path=(
            "evaluations/cand_0000_no_order_seed_9140b420/candidate_record.json"
        ),
        run_dir="evaluations/cand_0000_no_order_seed_9140b420",
    )

    evidence = candidate_evidence_from_runner_node(node)

    assert evidence.artifact_ids == [
        "evaluations/cand_0000_no_order_seed_9140b420/score.json",
        "evaluations/cand_0000_no_order_seed_9140b420/candidate_record.json",
    ]


def test_indexed_idea_records_resolve_relative_paths_under_run_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    stale_cwd_dir = tmp_path / "ideas"
    run_ideas_dir = run_dir / "ideas"
    stale_cwd_dir.mkdir(parents=True)
    run_ideas_dir.mkdir(parents=True)
    fresh = _idea("idea_relative_path", tag="fresh")
    stale = _idea("idea_stale_cwd_shadow", tag="stale")
    target_name = "idea_relative_path.json"
    (run_ideas_dir / target_name).write_text(
        json.dumps(fresh.model_dump(mode="json"), sort_keys=True),
        encoding="utf-8",
    )
    (stale_cwd_dir / target_name).write_text(
        json.dumps(stale.model_dump(mode="json"), sort_keys=True),
        encoding="utf-8",
    )
    index_path = run_ideas_dir / "index.jsonl"
    entry = _catalog_entry_for_idea(run_dir, fresh, Path("ideas") / target_name)
    index_path.write_text(
        json.dumps(entry, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    ideas, paths = _load_indexed_idea_records(run_dir, index_path)

    assert [idea.idea_id for idea in ideas] == [fresh.idea_id]
    assert paths == [run_ideas_dir / target_name]


def test_planning_uses_live_catalog_not_stale_archive_records(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "run"
    store = DiscoveryArtifactStore(run_dir)
    active = _idea("idea_active", tag="active_catalog")
    stale = _idea("idea_stale_archive_only", tag="stale_archive")
    write_idea_records(store, [active], hidden_seed_ids=[999_991])
    store.write_json("ideas/idea_stale_archive_only.json", stale, hidden_seed_ids=[999_991])

    catalog = IdeaCatalog(run_dir)
    selection = catalog.active_selection(max_items=10)
    plan = run_discover_plan_candidates(
        config,
        run_dir=run_dir,
        idea_budget=10,
        candidate_budget=1,
        combine=False,
        agent_executor=MockAgentExecutor(),
    )

    assert [idea.idea_id for idea in selection.ideas] == ["idea_active"]
    assert plan.selector_decision.selected_idea_ids == ["idea_active"]
    assert all(
        "idea_stale_archive_only" not in artifact_id
        for trace in plan.agent_result.traces
        for artifact_id in trace.input_artifact_ids
    )


def test_explicit_idea_id_fails_closed_for_inactive_and_missing_ids(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    store = DiscoveryArtifactStore(run_dir)
    active = _idea("idea_active", tag="active_catalog")
    inactive = _idea("idea_inactive", tag="inactive_catalog", status="rejected")
    write_idea_records(store, [active, inactive], hidden_seed_ids=[999_991])
    catalog = IdeaCatalog(run_dir)

    selected_ids = [
        idea.idea_id for idea in catalog.records_for_ids(["idea_active"], max_items=1).ideas
    ]
    assert selected_ids == ["idea_active"]
    with pytest.raises(ValueError, match="inactive"):
        catalog.records_for_ids(["idea_inactive"], max_items=1)
    with pytest.raises(ValueError, match="not found"):
        catalog.records_for_ids(["idea_missing"], max_items=1)


def test_explicit_idea_id_fails_closed_for_hash_and_path_mismatches(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    store = DiscoveryArtifactStore(run_dir)
    idea = _idea("idea_hash_checked", tag="hash_checked")
    write_idea_records(store, [idea], hidden_seed_ids=[999_991])
    index_path = run_dir / "ideas" / "index.jsonl"
    original = json.loads(index_path.read_text(encoding="utf-8"))

    bad_full_hash = dict(original)
    bad_full_hash["full_record_hash"] = "0" * 64
    bad_full_hash["compact_summary_hash"] = idea_index_compact_summary_hash(bad_full_hash)
    index_path.write_text(json.dumps(bad_full_hash, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="full-record hash mismatch"):
        IdeaCatalog(run_dir).records_for_ids([idea.idea_id], max_items=1)

    bad_compact_hash = dict(original)
    bad_compact_hash["compact_summary_hash"] = "1" * 64
    index_path.write_text(json.dumps(bad_compact_hash, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="compact_summary_hash mismatch"):
        IdeaCatalog(run_dir).records_for_ids([idea.idea_id], max_items=1)

    bad_path = dict(original)
    bad_path["path"] = "../outside.json"
    bad_path["compact_summary_hash"] = idea_index_compact_summary_hash(bad_path)
    index_path.write_text(json.dumps(bad_path, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="path traversal"):
        IdeaCatalog(run_dir).records_for_ids([idea.idea_id], max_items=1)


def test_explicit_idea_id_fails_closed_for_malformed_and_superseded_index_entries(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    store = DiscoveryArtifactStore(run_dir)
    idea = _idea("idea_superseded", tag="superseded")
    write_idea_records(store, [idea], hidden_seed_ids=[999_991])
    index_path = run_dir / "ideas" / "index.jsonl"
    original = json.loads(index_path.read_text(encoding="utf-8"))

    malformed = dict(original)
    malformed.pop("catalog_visibility")
    index_path.write_text(json.dumps(malformed, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed idea index entry"):
        IdeaCatalog(run_dir)

    superseded = dict(original)
    superseded["catalog_visibility"] = "inactive"
    superseded["inclusion_reason"] = "inactive_superseded_by_replacement"
    superseded["replacement_idea_id"] = "idea_replacement"
    superseded["compact_summary_hash"] = idea_index_compact_summary_hash(superseded)
    index_path.write_text(json.dumps(superseded, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="inactive"):
        IdeaCatalog(run_dir).records_for_ids([idea.idea_id], max_items=1)


def test_large_idea_catalog_planning_input_is_bounded(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["context_budgets"] = {
        "idea_catalog": {
            "max_items": 5,
            "max_chars_per_item": 256,
            "max_total_chars": 1400,
            "max_bytes": 4096,
        }
    }
    _write_yaml(config, raw)
    run_dir = tmp_path / "run"
    store = DiscoveryArtifactStore(run_dir)
    ideas = [_idea(f"idea_bulk_{idx:03d}", tag=f"tag_{idx:03d}") for idx in range(40)]
    write_idea_records(store, ideas, hidden_seed_ids=[999_991])

    plan = run_discover_plan_candidates(
        config,
        run_dir=run_dir,
        idea_budget=40,
        candidate_budget=1,
        combine=False,
        agent_executor=MockAgentExecutor(),
    )

    report = plan.idea_catalog_budget_report
    assert report is not None
    assert report["raw_source_count"] == 40
    assert report["included_count"] == 5
    assert report["omitted_count"] == 35
    assert report["emitted_chars"] <= report["max_total_chars"]
    assert report["emitted_bytes"] <= report["max_bytes"]
    trace_idea_artifacts = [
        artifact_id
        for trace in plan.agent_result.traces
        for artifact_id in trace.input_artifact_ids
        if artifact_id.startswith("ideas/idea_bulk_")
    ]
    assert trace_idea_artifacts == []
    assert plan.context_pack_path is not None
    context_pack = DiscoveryContextPack.model_validate(
        json.loads(plan.context_pack_path.read_text(encoding="utf-8"))
    )
    assert len(context_pack.idea_catalog) == 5
    assert context_pack.budget_report["idea_catalog"].raw_source_count == 40
    assert context_pack.budget_report["idea_catalog"].omitted_count == 35
    assert context_pack.budget_report["idea_catalog"].emitted_chars <= report["max_total_chars"]


def test_large_candidate_evidence_pack_planning_input_is_bounded(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["context_budgets"] = {
        "idea_catalog": {
            "max_items": 3,
            "max_chars_per_item": 256,
            "max_total_chars": 1400,
            "max_bytes": 4096,
        },
        "candidate_evidence": {
            "max_items": 10,
            "max_chars_per_item": 1500,
            "max_total_chars": 18000,
            "max_bytes": 65536,
        },
    }
    _write_yaml(config, raw)
    run_dir = tmp_path / "run"
    store = DiscoveryArtifactStore(run_dir)
    write_idea_records(
        store,
        [_idea("idea_active", tag="centralized_mlp")],
        hidden_seed_ids=[999_991],
    )
    for idx in range(120):
        _write_candidate_attempt_for_evidence(
            run_dir,
            idx,
            hidden_seed=999_991,
            seed_split="promotion" if idx == 119 else "search",
        )

    plan = run_discover_plan_candidates(
        config,
        run_dir=run_dir,
        idea_budget=1,
        candidate_budget=2,
        combine=False,
        agent_executor=MockAgentExecutor(),
    )

    assert plan.candidate_evidence_pack_path is not None
    pack = DiscoveryEvidencePack.model_validate(
        json.loads(plan.candidate_evidence_pack_path.read_text(encoding="utf-8"))
    )
    hash_payload = pack.model_dump(mode="json")
    hash_payload["evidence_pack_hash"] = "pending"
    expected_hash = hashlib.sha256(
        json.dumps(hash_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    pack_report = pack.budget_report["candidate_evidence_pack"]
    assert pack.evidence_pack_hash == expected_hash
    assert pack_report.raw_source_count == 120
    assert pack_report.included_count <= 10
    assert pack_report.omitted_count >= 110
    assert pack_report.emitted_chars <= pack_report.max_total_chars
    assert pack_report.emitted_bytes <= pack_report.max_bytes
    assert plan.candidate_evidence_pack_path.stat().st_size <= pack_report.max_bytes
    assert all(section.inclusion_reason for section in pack.sections)
    assert all(section.omitted_count >= 0 for section in pack.sections)
    assert any(section.source_score_hashes for section in pack.sections)
    assert any(
        ref.kind in {"score", "candidate_record", "evaluation_gate_result", "review_record"}
        for ref in pack.source_artifact_refs
    )
    rendered = json.dumps(pack.model_dump(mode="json"), sort_keys=True)
    assert "999991" not in rendered
    assert "hidden_promotion" not in rendered
    trace_inputs = [
        artifact_id
        for trace in plan.agent_result.traces
        for artifact_id in trace.input_artifact_ids
    ]
    assert "context/context_pack.json" in trace_inputs
    assert "candidate_evidence/candidate_evidence_pack.json" not in trace_inputs
    assert not any(artifact_id.endswith("/score.json") for artifact_id in trace_inputs)
    assert not any(artifact_id.endswith("/candidate_record.json") for artifact_id in trace_inputs)
    assert plan.context_pack_path is not None
    context_pack = DiscoveryContextPack.model_validate(
        json.loads(plan.context_pack_path.read_text(encoding="utf-8"))
    )
    assert context_pack.candidate_evidence
    assert {ref.kind for ref in context_pack.source_artifact_refs} >= {
        "candidate_evidence_pack",
        "idea_index",
        "idea_record",
    }


def test_candidate_evidence_empty_store_snapshot_works_with_relative_run_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    run_dir = Path("artifacts/discovery/relative_run")

    result = CandidateEvidenceMemory(
        budget=DiscoveryContextBudgetConfig(
            max_items=4,
            max_chars_per_item=512,
            max_total_chars=4096,
            max_bytes=16 * 1024,
        )
    ).build_and_write(
        run_dir=run_dir,
        nodes=[],
        hidden_seed_ids=[999_991],
        created_at=NOW,
    )

    pack = result.evidence_pack
    assert result.evidence_pack_path == (
        run_dir / "candidate_evidence" / "candidate_evidence_pack.json"
    )
    assert [ref.path for ref in pack.source_artifact_refs] == [
        "candidate_evidence/candidate_evidence_sources.json"
    ]
    assert pack.redaction_audit.scanned_artifact_paths == [
        "candidate_evidence/candidate_evidence_sources.json"
    ]
    assert pack.budget_report["candidate_evidence_pack"].raw_source_count == 0


def test_idea_index_paths_are_run_relative_for_relative_run_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    run_dir = Path("artifacts/discovery/ts1_run")
    store = DiscoveryArtifactStore(run_dir)
    idea = _idea("idea_relative_run_dir", tag="relative_run_dir")

    written_paths = write_idea_records(store, [idea], hidden_seed_ids=[999_991])

    index_path = run_dir / "ideas" / "index.jsonl"
    entry = json.loads(index_path.read_text(encoding="utf-8"))
    loaded_ideas, loaded_paths = _load_indexed_idea_records(run_dir, index_path)
    assert entry["path"] == f"ideas/{idea.idea_id}.json"
    assert written_paths == [run_dir / "ideas" / f"{idea.idea_id}.json"]
    assert [loaded.idea_id for loaded in loaded_ideas] == [idea.idea_id]
    assert loaded_paths == written_paths


def _catalog_entry_for_idea(
    run_dir: Path,
    idea: IdeaRecord,
    relative_path: Path,
) -> dict[str, object]:
    full_record_hash = hashlib.sha256((run_dir / relative_path).read_bytes()).hexdigest()
    return idea_index_entry(
        idea,
        relative_path,
        full_record_hash=full_record_hash,
    )


def _write_candidate_attempt_for_evidence(
    run_dir: Path,
    idx: int,
    *,
    hidden_seed: int,
    seed_split: str = "search",
) -> None:
    candidate_id = f"cand_bulk_{idx:03d}"
    representation = ["centralized_mlp", "decentralized_mlp", "gnn_policy"][idx % 3]
    output = run_dir / "evaluations" / candidate_id
    output.mkdir(parents=True, exist_ok=True)
    candidate_path = run_dir / "candidates" / f"{candidate_id}.py"
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_path.write_text("CANDIDATE_METADATA = {}\n", encoding="utf-8")
    gate_path = output / "gates" / "search.json"
    gate_path.parent.mkdir(parents=True, exist_ok=True)
    gate_path.write_text(
        json.dumps({"gate": "search", "candidate_id": candidate_id}),
        encoding="utf-8",
    )
    review_path = output / "review.json"
    review_path.write_text(
        json.dumps({"review": "accepted", "candidate_id": candidate_id}),
        encoding="utf-8",
    )
    score_path = output / "score.json"
    record_path = output / "candidate_record.json"
    failed = idx % 11 == 0
    score = DiscoveryScore(
        candidate_id=f"eval_{candidate_id}",
        status="failed" if failed else "passed",
        metrics={"mean_total_cost": float(idx), "fill_rate": 1.0},
        baseline_comparisons=[
            {
                "baseline_id": "ss_policy_baseline",
                "delta_mean_total_cost": -1.0,
                "percent_delta_mean_total_cost": -1.0,
                "common_random_numbers": True,
            }
        ],
        seed_split=seed_split,  # type: ignore[arg-type]
        scenario="baseline_structure",
        failure_category="timeout" if failed else None,
        failure_reason=(
            f"hidden seed {hidden_seed} should stay out"
            if seed_split == "promotion"
            else "synthetic timeout"
            if failed
            else None
        ),
        runtime_sec=float(idx + 1),
        peak_memory_bytes=idx + 1,
        artifacts={
            "candidate_record": str(record_path),
            "evaluation_gate_result": str(gate_path),
            "review_record": str(review_path),
        },
    )
    record = CandidateRecord(
        candidate_id=f"eval_{candidate_id}",
        family="direct_policy",
        representation=representation,
        policy_search_representation=representation,
        hypothesis=f"{candidate_id} hypothesis " + ("x" * 200),
        hashes=CandidateHashes(
            candidate_code=f"code_hash_{idx}",
            candidate_config=f"config_hash_{idx}",
            resolved_config=f"resolved_hash_{idx}",
        ),
        mdp_declaration={},
        allowed_imports=["torch"],
        mutation_scope=["candidate_policy", "candidate_config"],
        budgets=CandidateBudgets(timeout_sec=5, memory_bytes=-1, device="cpu"),
        prompt_summary="Promotion seed IDs are withheld.",
        artifact_paths={
            "score": str(score_path),
            "candidate_snapshot": str(candidate_path),
            "review_record": str(review_path),
        },
    )
    score_path.write_text(
        json.dumps(score.model_dump(mode="json"), sort_keys=True),
        encoding="utf-8",
    )
    record_path.write_text(
        json.dumps(record.model_dump(mode="json"), sort_keys=True),
        encoding="utf-8",
    )
    CandidateStore(run_dir, resume=True).upsert(
        RunnerNode(
            node_id=candidate_id,
            sequence=idx,
            generation=0,
            candidate_ref=str(candidate_path),
            source_kind="template",
            family="direct_policy",
            representation=representation,
            policy_search_representation=representation,
            mutation_kind="seed" if idx < 3 else "param_mutation",
            diversity_key=representation,
            hypothesis=f"{candidate_id} hypothesis",
            status="failed" if failed else "passed",
            primary_metric=None if failed else float(idx),
            failure_category="timeout" if failed else None,
            failure_reason="synthetic timeout" if failed else None,
            score_path=str(score_path),
            candidate_record_path=str(record_path),
            run_dir=str(output),
        )
    )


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
        tmp_path / "discovery_planning.yaml",
        {
            "name": "discovery_planning_test",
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
                    "budget": {
                        "timeout_sec": 5,
                        "memory_bytes": -1,
                        "device": "cpu",
                    },
                }
            ],
        },
    )
