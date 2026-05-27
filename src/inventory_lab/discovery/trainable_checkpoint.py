"""Automated trainable-checkpoint discovery workflow.

This module turns the documented ``trainable.ts1_ranking_training`` tier into a
first-class artifact workflow. It does not define simulator semantics: training
uses :func:`inventory_lab.run.run_train`, checkpoint loading uses the discovery
evaluator, and candidate evidence is written through the runner store contract.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from pprint import pformat
from typing import Any

import yaml

from inventory_lab.config.compute import find_repo_root
from inventory_lab.config.discovery import DiscoveryConfig, DiscoveryContextBudgetConfig

from .evaluator import (
    DiscoveryEvaluateResult,
    load_discovery_config,
    load_seed_bundle,
    run_discover_evaluate,
)
from .evidence_memory import CandidateEvidenceMemory, CandidateEvidencePackBuildResult
from .experiment_tree import (
    AutomatedReviewReport,
    ExperimentTreeStore,
    build_experiment_tree_from_runner,
    review_experiment_tree,
    write_automated_review_report,
)
from .runner import (
    CandidateStore,
    DiscoveryJournal,
    DiversitySelector,
    RunnerNode,
    record_evaluation_result,
)

_DEFAULT_STAGE_NAME = "ts1_ranking_training"
_DEFAULT_REPRESENTATION = "centralized_mlp"
_SUPPORTED_REPRESENTATIONS = {_DEFAULT_REPRESENTATION}
_WORKFLOW_DIRNAME = "trainable_checkpoints"
_SLUG_RE = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass(frozen=True)
class TrainableCheckpointWorkflowResult:
    """Returned by :func:`run_trainable_checkpoint_workflow`."""

    run_dir: Path
    workflow_path: Path
    workflow_record_path: Path
    trainable_discovery_config_path: Path
    candidate_path: Path
    checkpoint_candidate_path: Path | None
    candidate_evidence_pack_path: Path
    candidate_store_path: Path
    experiment_tree_path: Path
    automated_review_path: Path
    candidate_node: RunnerNode
    evaluation_result: DiscoveryEvaluateResult
    experiment_tree: ExperimentTreeStore
    automated_review: AutomatedReviewReport
    candidate_evidence: CandidateEvidencePackBuildResult


def run_trainable_checkpoint_workflow(
    discovery_config_path: Path,
    *,
    run_dir: Path,
    training_experiment_path: Path | None = None,
    stage_name: str = _DEFAULT_STAGE_NAME,
    representation: str = _DEFAULT_REPRESENTATION,
    gate_name: str | None = None,
    candidate_id: str | None = None,
    resume: bool = True,
) -> TrainableCheckpointWorkflowResult:
    """Train and evaluate one checkpoint-backed TS1 trainable candidate.

    The workflow derives a trainable-specific discovery config from the source
    config, materializes a candidate-local training recipe, invokes the existing
    discovery evaluator with ``gate_execution_mode='single_gate'`` so the stage
    trains once, and records the resulting checkpoint evidence in the runner
    candidate store for the next planning turn.
    """
    source_config = load_discovery_config(discovery_config_path)
    _validate_workflow_request(
        source_config,
        stage_name=stage_name,
        representation=representation,
    )
    stage = source_config.trainable.stages[stage_name]
    resolved_gate_name = gate_name or stage.gate_name
    training_source = _resolve_existing_path(
        training_experiment_path or Path(source_config.target.experiment)
    )

    store = CandidateStore(run_dir, resume=resume)
    sequence = store.next_sequence()
    node_id = _resolve_node_id(
        candidate_id,
        sequence=sequence,
        stage_name=stage_name,
        representation=representation,
    )
    if store.get(node_id) is not None:
        raise ValueError(f"candidate node already exists in candidate_store.json: {node_id}")

    workflow_dir = run_dir / _WORKFLOW_DIRNAME / node_id
    candidate_dir = run_dir / "candidates" / node_id
    workflow_dir.mkdir(parents=True, exist_ok=True)
    candidate_dir.mkdir(parents=True, exist_ok=True)

    training_experiment_ref = _repo_relative_path(training_source)
    candidate_training_snapshot = candidate_dir / "training_experiment_snapshot.yaml"
    shutil.copy2(training_source, candidate_training_snapshot)

    trainable_config_path = workflow_dir / "trainable_discovery_config.yaml"
    trainable_config = _write_trainable_discovery_config(
        source_config,
        output_path=trainable_config_path,
        representation=representation,
    )
    selected_gate = _gate_by_name(trainable_config, resolved_gate_name)
    metadata = _trainable_candidate_metadata(
        trainable_config,
        selected_gate=selected_gate,
        stage_name=stage_name,
        representation=representation,
        training_experiment_path=training_experiment_ref.as_posix(),
        node_id=node_id,
    )
    candidate_path = candidate_dir / "candidate.py"
    _write_candidate_source(candidate_path, metadata, checkpoint_loader=False)

    node = RunnerNode(
        node_id=node_id,
        sequence=sequence,
        generation=0,
        candidate_ref=str(candidate_path),
        discovery_config_path=str(trainable_config_path),
        source_kind="trainable",
        family="trainable_policy",
        representation=representation,
        policy_search_representation=representation,
        action_format="raw_representation",
        implementation_mechanism="trainable_module",
        mutation_kind=f"trainable.{stage_name}",
        parent_ids=[],
        diversity_key=f"trainable_policy:{representation}:{stage_name}",
        hypothesis=str(metadata["hypothesis"]),
    )
    store.upsert(node)
    journal = DiscoveryJournal(run_dir / "journal.jsonl")
    journal.append(
        "trainable_checkpoint_workflow_started",
        {
            "node_id": node_id,
            "stage": f"trainable.{stage_name}",
            "gate_name": resolved_gate_name,
            "gate_execution_mode": "single_gate",
            "representation": representation,
            "training_experiment_path": str(training_source),
            "candidate_path": str(candidate_path),
            "trainable_discovery_config_path": str(trainable_config_path),
        },
    )

    evaluation_result = run_discover_evaluate(
        trainable_config_path,
        candidate=str(candidate_path),
        output=store.evaluation_dir(node),
        gate_name=resolved_gate_name,
        gate_execution_mode="single_gate",
    )
    evaluated_node = record_evaluation_result(store, journal, node, evaluation_result)
    checkpoint_candidate_path = _write_checkpoint_candidate_reference(
        candidate_dir,
        metadata=metadata,
        evaluation_result=evaluation_result,
    )

    candidate_evidence = _write_candidate_evidence_pack(
        trainable_config,
        run_dir=run_dir,
        nodes=store.nodes,
    )
    selected = DiversitySelector().select(store.nodes)
    experiment_tree = build_experiment_tree_from_runner(
        trainable_config,
        discovery_config_path=trainable_config_path,
        root=run_dir,
        nodes=store.nodes,
        selected=selected,
        gate_name=resolved_gate_name,
        resume=resume,
        journal=journal,
    )
    automated_review = review_experiment_tree(experiment_tree)
    automated_review_path = write_automated_review_report(run_dir, automated_review)
    workflow_record_path = _write_workflow_record(
        workflow_dir,
        source_config_path=discovery_config_path,
        training_source=training_source,
        training_snapshot=candidate_training_snapshot,
        trainable_config_path=trainable_config_path,
        candidate_path=candidate_path,
        checkpoint_candidate_path=checkpoint_candidate_path,
        candidate_evidence_path=candidate_evidence.evidence_pack_path,
        store_path=store.path,
        experiment_tree_path=experiment_tree.path,
        automated_review_path=automated_review_path,
        node=evaluated_node,
        result=evaluation_result,
        stage_name=stage_name,
        stage_config=stage.model_dump(mode="json"),
        gate_name=resolved_gate_name,
        representation=representation,
    )
    journal.append(
        "trainable_checkpoint_workflow_completed",
        {
            "node_id": evaluated_node.node_id,
            "status": evaluated_node.status,
            "score_path": evaluated_node.score_path,
            "candidate_record_path": evaluated_node.candidate_record_path,
            "checkpoint_candidate_path": (
                str(checkpoint_candidate_path) if checkpoint_candidate_path else None
            ),
            "candidate_evidence_pack_path": str(candidate_evidence.evidence_pack_path),
            "workflow_record_path": str(workflow_record_path),
        },
    )

    return TrainableCheckpointWorkflowResult(
        run_dir=run_dir,
        workflow_path=workflow_dir,
        workflow_record_path=workflow_record_path,
        trainable_discovery_config_path=trainable_config_path,
        candidate_path=candidate_path,
        checkpoint_candidate_path=checkpoint_candidate_path,
        candidate_evidence_pack_path=candidate_evidence.evidence_pack_path,
        candidate_store_path=store.path,
        experiment_tree_path=experiment_tree.path,
        automated_review_path=automated_review_path,
        candidate_node=evaluated_node,
        evaluation_result=evaluation_result,
        experiment_tree=experiment_tree,
        automated_review=automated_review,
        candidate_evidence=candidate_evidence,
    )


def _validate_workflow_request(
    config: DiscoveryConfig,
    *,
    stage_name: str,
    representation: str,
) -> None:
    if not config.trainable.enabled:
        raise ValueError("discovery config trainable.enabled must be true")
    stage = config.trainable.stages.get(stage_name)
    if stage is None:
        raise ValueError(f"trainable stage is not configured: {stage_name}")
    if stage.evidence_tier != "ranking" or not stage.ranking_eligible:
        raise ValueError(f"trainable.{stage_name} must be a ranking-eligible trainable stage")
    if representation not in _SUPPORTED_REPRESENTATIONS:
        raise ValueError(
            "automated checkpoint workflow currently supports centralized_mlp only; "
            "the committed training/checkpoint loader is inventory_lab.policies.MLPPolicy"
        )


def _write_trainable_discovery_config(
    source_config: DiscoveryConfig,
    *,
    output_path: Path,
    representation: str,
) -> DiscoveryConfig:
    payload = source_config.model_dump(mode="json")
    payload["name"] = f"{source_config.name}_{representation}_trainable_checkpoint"
    candidate = dict(payload["candidate"])
    candidate.update(
        {
            "family": "trainable_policy",
            "representations": [representation],
            "policy_search_representations": [representation],
            "implementation_mechanisms": ["trainable_module", "trained_checkpoint"],
            "action_formats": ["raw_representation"],
            "allowed_imports": sorted(set(candidate.get("allowed_imports", [])) | {"torch"}),
            "mutation_scope": sorted(
                set(candidate.get("mutation_scope", []))
                | {"candidate_policy", "candidate_config", "training_config"}
            ),
        }
    )
    payload["candidate"] = candidate
    _write_yaml(output_path, payload)
    return load_discovery_config(output_path)


def _trainable_candidate_metadata(
    config: DiscoveryConfig,
    *,
    selected_gate: Any,
    stage_name: str,
    representation: str,
    training_experiment_path: str,
    node_id: str,
) -> dict[str, Any]:
    action_decoder = "ppo_raw_to_softplus_scaled_action"
    return {
        "family": "trainable_policy",
        "representation": representation,
        "policy_search_representation": representation,
        "implementation_mechanism": "trainable_module",
        "action_format": "raw_representation",
        "uses_observation": True,
        "action_decoder": action_decoder,
        "feature_contract": {
            "observation_scope": "global",
            "policy_architecture": "centralized_mlp",
            "model_class": "inventory_lab.policies.mlp_policy.MLPPolicy",
            "action_decoder": action_decoder,
            "checkpoint_loader": "evaluator_owned_mlp_policy_state_dict",
        },
        "model_class": "inventory_lab.policies.mlp_policy.MLPPolicy",
        "training_experiment_path": training_experiment_path,
        "training_evidence_tier": stage_name,
        "checkpoint_selection_metric": (
            config.trainable.stages[stage_name].checkpoint_selection_metric
        ),
        "hypothesis": (
            "Ranking-budget centralized MLP PPO checkpoint uses evaluator-owned "
            "raw-action decoding and simulator total cost evidence."
        ),
        "mdp_declaration": {
            "state_variables": {"reads": ["evaluator observation tensor"], "changes": []},
            "decision_variables": {
                "emits": "(B, |F|) raw action representation decoded by evaluator",
                "changes": [],
            },
            "exogenous_information": {"reads": [], "changes": []},
            "transition_function": {"reads": "simulator outputs only", "changes": []},
            "objective_function": {
                "training_proxy": "PPO over simulator reward from the configured experiment",
                "final_metric": "mean_total_cost",
                "changes": [],
            },
        },
        "allowed_imports": ["torch"],
        "mutation_scope": ["candidate_policy", "candidate_config", "training_config"],
        "device": selected_gate.budget.device,
        "budgets": {
            "timeout_sec": selected_gate.budget.timeout_sec,
            "memory_bytes": selected_gate.budget.memory_bytes,
            "device": selected_gate.budget.device,
        },
        "workflow_id": node_id,
        "workflow_stage": f"trainable.{stage_name}",
        "training_launcher": "compute_aware",
    }


def _write_checkpoint_candidate_reference(
    candidate_dir: Path,
    *,
    metadata: dict[str, Any],
    evaluation_result: DiscoveryEvaluateResult,
) -> Path | None:
    checkpoint_path = evaluation_result.candidate_record.checkpoint_path
    if not checkpoint_path:
        return None
    source_checkpoint = Path(checkpoint_path)
    if not source_checkpoint.is_file():
        return None
    checkpoint_dir = candidate_dir / "checkpoint_candidate_artifacts"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_copy = checkpoint_dir / source_checkpoint.name
    if source_checkpoint.resolve() != checkpoint_copy.resolve():
        shutil.copy2(source_checkpoint, checkpoint_copy)
    checkpoint_metadata = {
        **metadata,
        "implementation_mechanism": "trained_checkpoint",
        "checkpoint_path": f"{checkpoint_dir.name}/{checkpoint_copy.name}",
        "checkpoint_hash": evaluation_result.candidate_record.checkpoint_hash,
        "training_config_hash": evaluation_result.candidate_record.training_config_hash,
        "source_training_launcher": evaluation_result.candidate_record.training_launcher,
        "source_distributed_training": evaluation_result.candidate_record.distributed_training,
        "source_num_training_ranks": evaluation_result.candidate_record.num_training_ranks,
        "training_stage_path": evaluation_result.candidate_record.artifact_paths.get(
            "training_stage"
        ),
        "training_curve_path": evaluation_result.candidate_record.artifact_paths.get(
            "training_curve"
        ),
    }
    checkpoint_candidate_path = candidate_dir / "checkpoint_candidate.py"
    _write_candidate_source(
        checkpoint_candidate_path,
        checkpoint_metadata,
        checkpoint_loader=True,
    )
    return checkpoint_candidate_path


def _write_candidate_source(
    path: Path,
    metadata: dict[str, Any],
    *,
    checkpoint_loader: bool,
) -> None:
    checkpoint_method = (
        """
    def checkpoint_loader_reference(self, checkpoint_path):
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self._checkpoint_state = payload["policy_state_dict"]
        self.module.load_state_dict(self._checkpoint_state, strict=False)
        return self._checkpoint_state
"""
        if checkpoint_loader
        else ""
    )
    source = f'''"""Generated candidate for the trainable checkpoint discovery workflow."""

import torch
from torch import nn

CANDIDATE_METADATA = {pformat(metadata, width=100, sort_dicts=True)}


class CandidatePolicy:
    family = "trainable_policy"

    def __init__(self, context):
        hidden = 128
        self.module = nn.Sequential(
            nn.Linear(context.observation_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, context.action_dim),
        )

    def reset(self, *, batch_size, device):
        self.batch_size = batch_size
        self.device = device
        self.module.to(device)

    def act(self, observation, context):
        del context
        return self.module(observation)
{checkpoint_method}
'''
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


def _write_candidate_evidence_pack(
    config: DiscoveryConfig,
    *,
    run_dir: Path,
    nodes: list[RunnerNode],
) -> CandidateEvidencePackBuildResult:
    budget = config.context_budgets.get("candidate_evidence") or DiscoveryContextBudgetConfig(
        max_items=32,
        max_chars_per_item=1500,
        max_total_chars=20000,
        max_bytes=96 * 1024,
    )
    hidden_seed_ids = load_seed_bundle(config.seeds.promotion).seed_ids
    return CandidateEvidenceMemory(
        budget=budget,
        candidate_visible_seed_splits=config.seeds.candidate_visible_splits,
    ).build_and_write(
        run_dir=run_dir,
        nodes=nodes,
        hidden_seed_ids=hidden_seed_ids,
    )


def _write_workflow_record(
    workflow_dir: Path,
    *,
    source_config_path: Path,
    training_source: Path,
    training_snapshot: Path,
    trainable_config_path: Path,
    candidate_path: Path,
    checkpoint_candidate_path: Path | None,
    candidate_evidence_path: Path,
    store_path: Path,
    experiment_tree_path: Path,
    automated_review_path: Path,
    node: RunnerNode,
    result: DiscoveryEvaluateResult,
    stage_name: str,
    stage_config: dict[str, Any],
    gate_name: str,
    representation: str,
) -> Path:
    payload = {
        "schema_version": 1,
        "workflow": "trainable_checkpoint",
        "created_at": datetime.now(UTC).isoformat(),
        "stage": f"trainable.{stage_name}",
        "stage_config": stage_config,
        "gate_name": gate_name,
        "gate_execution_mode": "single_gate",
        "representation": representation,
        "source_discovery_config_path": str(source_config_path),
        "trainable_discovery_config_path": str(trainable_config_path),
        "training_experiment_source": str(training_source),
        "training_experiment_snapshot": str(training_snapshot),
        "candidate_node_id": node.node_id,
        "candidate_status": node.status,
        "candidate_ref": node.candidate_ref,
        "candidate_path": str(candidate_path),
        "checkpoint_candidate_path": (
            str(checkpoint_candidate_path) if checkpoint_candidate_path else None
        ),
        "score_path": str(result.score_path),
        "candidate_record_path": str(result.candidate_record_path),
        "candidate_store_path": str(store_path),
        "candidate_evidence_pack_path": str(candidate_evidence_path),
        "experiment_tree_path": str(experiment_tree_path),
        "automated_review_path": str(automated_review_path),
        "selected_checkpoint_path": result.candidate_record.checkpoint_path,
        "selected_checkpoint_hash": result.candidate_record.checkpoint_hash,
        "training_config_hash": result.candidate_record.training_config_hash,
        "selected_checkpoint_metric": result.candidate_record.selected_checkpoint_metric,
        "ranking_eligible": result.candidate_record.training_ranking_eligible,
        "training_launcher": result.candidate_record.training_launcher,
        "distributed_training": result.candidate_record.distributed_training,
        "num_training_ranks": result.candidate_record.num_training_ranks,
        "training_metrics_path": result.candidate_record.training_metrics_path,
        "mdp_contract": {
            "simulator_semantics_changed": False,
            "final_metric": "mean_total_cost",
            "candidate_family": "trainable_policy",
        },
    }
    path = workflow_dir / "workflow.json"
    _write_json(path, payload)
    return path


def _gate_by_name(config: DiscoveryConfig, gate_name: str) -> Any:
    for gate in config.gates:
        if gate.name == gate_name:
            return gate
    raise ValueError(f"discovery gate is not configured: {gate_name}")


def _resolve_node_id(
    candidate_id: str | None,
    *,
    sequence: int,
    stage_name: str,
    representation: str,
) -> str:
    if candidate_id is None:
        candidate_id = f"cand_{sequence:04d}_{representation}_{stage_name}"
    slug = _slug(candidate_id)
    if not slug:
        raise ValueError("candidate_id must contain at least one safe path character")
    if slug != candidate_id:
        raise ValueError(
            "candidate_id may contain only letters, numbers, underscore, dash, and dot"
        )
    return slug


def _slug(value: str) -> str:
    return _SLUG_RE.sub("_", value.strip()).strip("._-")


def _resolve_existing_path(path: Path) -> Path:
    if path.exists():
        return path.resolve()
    repo_path = find_repo_root(Path(__file__)) / path
    if repo_path.exists():
        return repo_path.resolve()
    raise FileNotFoundError(f"training experiment config not found: {path}")


def _repo_relative_path(path: Path) -> Path:
    repo_root = find_repo_root(Path(__file__)).resolve()
    try:
        return path.resolve().relative_to(repo_root)
    except ValueError as exc:
        raise ValueError(
            "trainable checkpoint workflow requires a repo-local training experiment "
            "because discovery candidate metadata forbids absolute paths and traversal"
        ) from exc


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


__all__ = [
    "TrainableCheckpointWorkflowResult",
    "run_trainable_checkpoint_workflow",
]
