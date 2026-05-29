"""Staged discovery experiment-tree tests."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from inventory_lab.discovery.evaluator import DiscoveryEvaluateResult
from inventory_lab.discovery.experiment_tree import (
    ExperimentClaim,
    ExperimentTreeNode,
    ExperimentTreeStore,
    review_experiment_tree,
)
from inventory_lab.discovery.models import (
    BaselineComparison,
    CandidateBudgets,
    CandidateHashes,
    CandidateRecord,
    DiscoveryScore,
)
from inventory_lab.discovery.runner import run_discovery_runner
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
        tmp_path / "discovery_experiment_tree.yaml",
        {
            "name": "discovery_experiment_tree_test",
            "schema_version": 1,
            "artifact_root": "artifacts/discovery",
            "target": {
                "scenario": "baseline_structure",
                "experiment": "configs/experiments/baseline_experiment.yaml",
                "primary_metric": "mean_total_cost",
            },
            "candidate": {
                "family": "direct_policy",
                "representations": ["action_scale_probe"],
                "implementation_mechanisms": ["action_scale_probe"],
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
                },
                {
                    "name": "tiny_invariant_rollout",
                    "seed_split": "search",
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


class _FakeEvaluator:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(
        self,
        discovery_config_path: Path,
        *,
        candidate: str,
        output: Path,
        gate_name: str | None = None,
    ) -> DiscoveryEvaluateResult:
        del discovery_config_path
        output.mkdir(parents=True, exist_ok=True)
        sequence = len(self.calls)
        self.calls.append(candidate)
        score_path = output / "score.json"
        record_path = output / "candidate_record.json"
        score = DiscoveryScore(
            candidate_id=f"eval_{sequence:04d}",
            status="passed",
            metrics={
                "mean_total_cost": float(sequence),
                "std_total_cost": 0.0,
                "fill_rate": 1.0,
                "service_level": 1.0,
                "var_95": float(sequence),
                "cvar_95": float(sequence),
            },
            baseline_comparisons=[
                BaselineComparison(
                    baseline_id="ss_policy_baseline",
                    delta_mean_total_cost=-1.0,
                    percent_delta_mean_total_cost=-10.0,
                    common_random_numbers=True,
                )
            ],
            seed_split="promotion" if gate_name == "held_out_promotion" else "search",
            scenario="baseline_structure",
            runtime_sec=0.0,
            peak_memory_bytes=0,
        )
        record = CandidateRecord(
            candidate_id=score.candidate_id,
            family="direct_policy",
            representation="stub",
            policy_search_representation="stub",
            hypothesis="fake evaluator record",
            hashes=CandidateHashes(
                candidate_code=f"code_{sequence}",
                candidate_config=f"config_{sequence}",
                resolved_config=f"resolved_{sequence}",
            ),
            mdp_declaration={},
            allowed_imports=["torch"],
            mutation_scope=["candidate_policy", "candidate_config"],
            budgets=CandidateBudgets(timeout_sec=5, memory_bytes=-1, device="cpu"),
            prompt_summary="Scenario baseline_structure; Promotion seed IDs are withheld.",
            artifact_paths={"score": str(score_path), "run_dir": str(output)},
        )
        score_path.write_text(
            json.dumps(score.model_dump(mode="json"), sort_keys=True),
            encoding="utf-8",
        )
        record_path.write_text(
            json.dumps(record.model_dump(mode="json"), sort_keys=True),
            encoding="utf-8",
        )
        return DiscoveryEvaluateResult(
            score=score,
            candidate_record=record,
            run_dir=output,
            score_path=score_path,
            candidate_record_path=record_path,
        )


def test_runner_persists_experiment_tree_and_automated_review(tmp_path: Path) -> None:
    result = run_discovery_runner(
        _discovery_config(tmp_path),
        output=tmp_path / "runner",
        max_candidates=5,
        gate_name="tiny_invariant_rollout",
        evaluate_fn=_FakeEvaluator(),
        agent_executor=MockAgentExecutor(),
    )

    assert result.experiment_tree_path.exists()
    assert result.automated_review_path.exists()

    tree = json.loads(result.experiment_tree_path.read_text(encoding="utf-8"))
    node_types = {node["node_type"] for node in tree["nodes"]}
    assert {
        "viability",
        "tuning",
        "main_run",
        "ablation",
        "replication",
        "aggregation",
    } <= node_types

    viability_nodes = [node for node in tree["nodes"] if node["node_type"] == "viability"]
    assert viability_nodes
    assert all(node["status"] == "passed" for node in viability_nodes)
    assert all("mean_total_cost" in node["metrics"] for node in viability_nodes)
    assert all("--gate tiny_invariant_rollout" in node["command"] for node in viability_nodes)

    review = json.loads(result.automated_review_path.read_text(encoding="utf-8"))
    assert review["status"] == "needs_human_review"
    assert review["human_review_required"] is True
    assert review["promotion_candidate_ids"] == []

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["experiment_tree_path"] == str(result.experiment_tree_path)
    assert summary["automated_review_path"] == str(result.automated_review_path)


def test_runner_tree_uses_promotion_split_for_promotion_stage_nodes(tmp_path: Path) -> None:
    raw = yaml.safe_load(_discovery_config(tmp_path).read_text(encoding="utf-8"))
    raw["gates"].append(
        {
            "name": "held_out_promotion",
            "kind": "held_out_promotion",
            "seed_split": "promotion",
            "budget": {
                "timeout_sec": 60,
                "memory_bytes": -1,
                "device": "cpu",
            },
        }
    )
    config = _write_yaml(tmp_path / "discovery_experiment_tree_promotion.yaml", raw)

    result = run_discovery_runner(
        config,
        output=tmp_path / "runner_promotion",
        max_candidates=3,
        gate_name="held_out_promotion",
        evaluate_fn=_FakeEvaluator(),
        agent_executor=MockAgentExecutor(),
    )

    candidate_id = result.selected[0].node_id
    tree = json.loads(result.experiment_tree_path.read_text(encoding="utf-8"))
    stage_nodes = {
        node["node_type"]: node
        for node in tree["nodes"]
        if node.get("candidate_node_id") == candidate_id
    }
    assert stage_nodes["replication"]["seed_split"] == "promotion"
    assert stage_nodes["aggregation"]["seed_split"] == "promotion"


def test_runner_tree_stages_all_promotion_evaluated_candidates(tmp_path: Path) -> None:
    raw = yaml.safe_load(_discovery_config(tmp_path).read_text(encoding="utf-8"))
    raw["gates"].append(
        {
            "name": "held_out_promotion",
            "kind": "held_out_promotion",
            "seed_split": "promotion",
            "budget": {
                "timeout_sec": 60,
                "memory_bytes": -1,
                "device": "cpu",
            },
        }
    )
    config = _write_yaml(tmp_path / "discovery_experiment_tree_promotion_all.yaml", raw)

    result = run_discovery_runner(
        config,
        output=tmp_path / "runner_promotion_all",
        max_candidates=14,
        gate_name="held_out_promotion",
        evaluate_fn=_FakeEvaluator(),
        agent_executor=MockAgentExecutor(),
    )

    selected_ids = {node.node_id for node in result.selected}
    unselected = next(node for node in result.nodes if node.node_id not in selected_ids)
    tree = json.loads(result.experiment_tree_path.read_text(encoding="utf-8"))
    stage_nodes = {
        node["node_type"]: node
        for node in tree["nodes"]
        if node.get("candidate_node_id") == unselected.node_id
    }
    assert stage_nodes["replication"]["seed_split"] == "promotion"
    assert stage_nodes["aggregation"]["seed_split"] == "promotion"


def test_review_rejects_promotion_without_replication_and_aggregation(tmp_path: Path) -> None:
    result = run_discovery_runner(
        _discovery_config(tmp_path),
        output=tmp_path / "runner",
        max_candidates=3,
        gate_name="tiny_invariant_rollout",
        evaluate_fn=_FakeEvaluator(),
        agent_executor=MockAgentExecutor(),
    )
    candidate_id = result.selected[0].node_id
    report = review_experiment_tree(
        ExperimentTreeStore(result.run_dir),
        promotion_candidate_ids=[candidate_id],
    )

    assert report.status == "rejected"
    categories = {finding.category for finding in report.findings}
    expected = {
        "missing_main_run",
        "missing_ablation",
        "missing_replication",
        "missing_aggregation",
    }
    assert expected <= categories


def test_review_requires_human_approval_even_after_required_evidence(tmp_path: Path) -> None:
    result = run_discovery_runner(
        _discovery_config(tmp_path),
        output=tmp_path / "runner",
        max_candidates=3,
        gate_name="tiny_invariant_rollout",
        evaluate_fn=_FakeEvaluator(),
        agent_executor=MockAgentExecutor(),
    )
    store = ExperimentTreeStore(result.run_dir)
    candidate_id = result.selected[0].node_id
    for node_type in ("tuning", "main_run", "ablation", "replication", "aggregation"):
        node = store.get(f"exp_{node_type}_{candidate_id}")
        assert node is not None
        store.upsert(
            node.model_copy(
                update={
                    "status": "passed",
                    "metrics": {"mean_total_cost": 1.0},
                    "baseline_comparisons": [
                        _baseline(),
                        _trivial_baseline(),
                    ],
                }
            )
        )

    report = review_experiment_tree(store, promotion_candidate_ids=[candidate_id])

    assert report.status == "needs_human_review"
    assert report.human_review_required is True
    assert not [finding for finding in report.findings if finding.severity == "error"]


def test_review_does_not_use_main_run_as_aggregation_evidence(tmp_path: Path) -> None:
    store = ExperimentTreeStore(tmp_path)
    candidate_id = "candidate_main_only"
    for node_type in ("viability", "main_run", "ablation", "replication"):
        store.upsert(
            _passed_tree_node(
                candidate_id,
                node_type=node_type,
                metrics={} if node_type == "main_run" else {"mean_total_cost": 1.0},
                baseline_comparisons=[] if node_type == "main_run" else [_baseline()],
            )
        )

    report = review_experiment_tree(store, promotion_candidate_ids=[candidate_id])

    categories = {finding.category for finding in report.findings}
    assert "missing_aggregation" in categories
    assert "missing_baseline_comparison" not in categories
    assert "missing_primary_metric" not in categories


def test_review_rejects_search_seed_aggregation_evidence(tmp_path: Path) -> None:
    store = ExperimentTreeStore(tmp_path)
    candidate_id = "candidate_search_aggregation"
    for node_type in ("viability", "main_run", "ablation", "replication", "aggregation"):
        store.upsert(
            _passed_tree_node(
                candidate_id,
                node_type=node_type,
                seed_split="search" if node_type == "aggregation" else "validation",
            )
        )

    report = review_experiment_tree(store, promotion_candidate_ids=[candidate_id])

    categories = {finding.category for finding in report.findings}
    assert "invalid_promotion_seed_split" in categories


def test_review_rejects_promotion_without_trivial_baseline_anchor(tmp_path: Path) -> None:
    store = ExperimentTreeStore(tmp_path)
    candidate_id = "candidate_missing_trivial"
    for node_type in ("viability", "main_run", "ablation", "replication", "aggregation"):
        store.upsert(
            _passed_tree_node(
                candidate_id,
                node_type=node_type,
                baseline_comparisons=[_baseline()],
            )
        )

    report = review_experiment_tree(store, promotion_candidate_ids=[candidate_id])

    categories = {finding.category for finding in report.findings}
    assert "missing_trivial_baseline_comparison" in categories


def test_review_rejects_contract_unsafe_and_unsupported_claims(tmp_path: Path) -> None:
    store = ExperimentTreeStore(tmp_path)
    node = ExperimentTreeNode(
        node_id="exp_claim_candidate",
        node_type="aggregation",
        status="passed",
        candidate_node_id="candidate",
        hypothesis="claim review fixture",
        claims=[
            ExperimentClaim(
                text="Change simulator costs to support the candidate.",
                claim_type="promotion",
                requires_mdp_change=True,
            ),
            ExperimentClaim(
                text="Candidate improves the objective.",
                claim_type="metric_improvement",
                supported_by_node_ids=["missing_support"],
            ),
        ],
    )
    store.upsert(node)

    report = review_experiment_tree(store)

    assert report.status == "rejected"
    assert {finding.category for finding in report.findings} == {
        "contract_unsafe_claim",
        "unsupported_claim",
    }


def _baseline() -> dict[str, object]:
    return {
        "baseline_id": "ss_policy_baseline",
        "delta_mean_total_cost": -1.0,
        "percent_delta_mean_total_cost": -10.0,
        "common_random_numbers": True,
    }


def _trivial_baseline() -> dict[str, object]:
    return {
        "baseline_id": "trivial_no_order",
        "delta_mean_total_cost": -2.0,
        "percent_delta_mean_total_cost": -20.0,
        "common_random_numbers": True,
    }


def _passed_tree_node(
    candidate_id: str,
    *,
    node_type: str,
    seed_split: str = "validation",
    metrics: dict[str, float] | None = None,
    baseline_comparisons: list[dict[str, object]] | None = None,
) -> ExperimentTreeNode:
    return ExperimentTreeNode(
        node_id=f"exp_{node_type}_{candidate_id}",
        node_type=node_type,
        status="passed",
        candidate_node_id=candidate_id,
        hypothesis=f"{node_type} fixture",
        seed_split=seed_split,
        metrics={"mean_total_cost": 1.0} if metrics is None else metrics,
        baseline_comparisons=[_baseline(), _trivial_baseline()]
        if baseline_comparisons is None
        else baseline_comparisons,
    )
