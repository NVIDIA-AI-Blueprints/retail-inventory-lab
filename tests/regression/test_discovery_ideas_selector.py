"""Idea, selector, and combination artifact tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from inventory_lab.discovery.artifacts import DiscoveryArtifactSeedLeakError, DiscoveryArtifactStore
from inventory_lab.discovery.combination import (
    CombinationConflictError,
    IdeaCombinationPlan,
    plan_idea_combination,
    write_combination_plan,
)
from inventory_lab.discovery.ideas import (
    _load_indexed_idea_records,
    create_idea_record,
    write_idea_records,
)
from inventory_lab.discovery.models import IdeaRecord, SelectorDecision
from inventory_lab.discovery.planning import run_discover_plan_candidates
from inventory_lab.discovery.selector import (
    EvidenceBackedSelector,
    SelectorCandidateEvidence,
    candidate_evidence_from_runner_node,
    write_selector_decision,
)
from inventory_lab.run import run_discover_suggest
from tests.regression.test_discovery_nat_config import MockNatExecutor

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

    conflicting = [
        _idea("idea_a", tag="centralized_mlp", conflicting=["idea_b"]),
        _idea("idea_b", tag="risk_guardrail"),
    ]
    with pytest.raises(CombinationConflictError, match="conflicting ideas"):
        plan_idea_combination(
            conflicting,
            allowed_mutation_surface=["candidate_policy", "candidate_config"],
        )


def test_discover_suggest_and_plan_candidates_write_planning_artifacts(tmp_path: Path) -> None:
    config = _discovery_config(tmp_path)
    run_dir = tmp_path / "planning_cli_run"
    nat_executor = MockNatExecutor()

    suggest = run_discover_suggest(
        config,
        output=run_dir,
        idea_budget=3,
        user_preference_tags=["gnn_policy"],
        nat_executor=nat_executor,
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
        nat_executor=nat_executor,
    )

    assert plan.selector_decision_path.exists()
    assert plan.selector_decision.selected_idea_ids
    assert plan.task_packet_bundle is not None
    assert "999991" not in plan.selector_decision_path.read_text(encoding="utf-8")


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
    index_path.write_text(
        json.dumps({"idea_id": fresh.idea_id, "path": f"ideas/{target_name}"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    ideas, paths = _load_indexed_idea_records(run_dir, index_path)

    assert [idea.idea_id for idea in ideas] == [fresh.idea_id]
    assert paths == [run_ideas_dir / target_name]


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
