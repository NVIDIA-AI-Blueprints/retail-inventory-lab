"""Phase 1 deterministic discovery evaluator."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

from inventory_lab.config.compute import (
    DEFAULT_COMPUTE_CONFIG_PATH,
    load_compute_config,
    resolve_device_sentinel,
)
from inventory_lab.config.discovery import (
    DiscoveryConfig,
    DiscoveryGateConfig,
    DiscoverySeedBundleConfig,
    DiscoveryTrainableStageConfig,
    GateExecutionMode,
)
from inventory_lab.config.experiment import ExperimentConfig, load_experiment
from inventory_lab.envs.actions import NonNegativityMethod
from inventory_lab.envs.observations import ObservationConfig
from inventory_lab.evaluation.monte_carlo import MonteCarloResult, run_monte_carlo_evaluation
from inventory_lab.policies.ss_policy import SSPolicy
from inventory_lab.run import TRAIN_METRICS_FILENAME, _resolve_and_validate, train_metrics_payload

from .candidates import (
    CandidateContext,
    CandidateRolloutAdapter,
    LoadedCandidate,
    NoOrderCandidate,
    NoOrderRolloutPolicy,
    build_candidate_context,
    load_candidate_from_ref,
)
from .constants import disallowed_mutation_surfaces, forbidden_requested_mutation_surfaces
from .models import (
    BaselineComparison,
    CandidateBudgets,
    CandidateHashes,
    CandidateLineage,
    CandidateMetadata,
    CandidateRecord,
    DiscoveryScore,
    FailureCategory,
    FailureRepairContext,
    GateResult,
    PreHandoffValidationReport,
    ReviewRecord,
    ReviewRecordStatus,
)
from .representations import decode_candidate_action, validate_decoded_action
from .reproducibility import (
    build_gate_catalog,
    gate_action_shape,
    gate_target,
    seed_bundle_summary,
    seed_split_summaries,
)
from .reproducibility import (
    stable_hash as stable_repro_hash,
)
from .review import (
    TaskPacketProvenanceArtifact,
    assert_candidate_does_not_reference_hidden_seeds,
    assert_candidate_visible_text_has_no_hidden_seeds,
    build_review_record,
    load_task_packet_provenance_artifact,
    review_gate_result,
    validate_task_packet_provenance_artifact,
    write_review_record,
)
from .runtime_guard import CandidateExecutionError, candidate_runtime_guard, time_limit
from .scoring import (
    build_evaluation_gate_result,
    build_skipped_evaluation_gate_result,
    enrich_score_metrics,
    escalation_decision,
    write_evaluation_gate_result,
)
from .seed_visibility import find_seed_id_leaks
from .static_scan import StaticScanResult, scan_candidate_file


@dataclass(frozen=True)
class DiscoveryEvaluateResult:
    """Returned by ``run_discover_evaluate``."""

    score: DiscoveryScore
    candidate_record: CandidateRecord
    run_dir: Path
    score_path: Path
    candidate_record_path: Path


@dataclass(frozen=True)
class TrainableCandidateArtifacts:
    """Evaluator-owned artifact paths for trainable candidates."""

    training_config_snapshot: Path
    training_config_hash: str
    checkpoint_dir: Path
    checkpoint_path: Path
    checkpoint_hash: str
    training_curve_path: Path
    training_stage_path: Path
    training_budget: dict[str, Any]
    selected_checkpoint_metric: dict[str, Any]
    model_class: str
    training_evidence_tier: str
    training_ranking_eligible: bool
    training_launcher: str
    distributed_training: bool
    num_training_ranks: int
    training_metrics_path: Path | None


@dataclass(frozen=True)
class TrainingLaunchPlan:
    """Concrete command plan for a trainable candidate training stage."""

    command: list[str]
    entrypoint: str
    launcher: str
    distributed_training: bool
    num_training_ranks: int
    metrics_path: Path | None


@dataclass(frozen=True)
class TrainingStageExecution:
    """Observed result of a trainable candidate training stage."""

    curve_payload: dict[str, Any]
    launch_plan: TrainingLaunchPlan


@dataclass(frozen=True)
class _ActionDecodeSettings:
    """Evaluator-owned action decoder settings from the resolved experiment config."""

    method: NonNegativityMethod
    scale: float
    round_to_int: bool


class _CheckpointBackedMLPCandidate:
    """Direct-candidate adapter for evaluator-loaded MLP checkpoints."""

    family = "trainable_policy"

    def __init__(
        self,
        *,
        checkpoint_path: Path,
        experiment_config: ExperimentConfig,
        graph: Any,
        device: str,
    ) -> None:
        from inventory_lab.envs.observations import ObservationConfig, compute_obs_dim
        from inventory_lab.policies.mlp_policy import MLPPolicy
        from inventory_lab.training.rollout_buffer import RunningMeanStd

        obs_config = ObservationConfig(episode_length=experiment_config.simulator.episode_horizon)
        obs_dim = compute_obs_dim(graph, obs_config)
        policy_cfg = experiment_config.training.policy
        self._policy = MLPPolicy(
            obs_dim=obs_dim,
            action_dim=graph.num_actions,
            hidden_sizes=policy_cfg.hidden_sizes,
            activation=policy_cfg.activation,
        ).to(device)
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            self._policy.load_state_dict(checkpoint["policy_state_dict"])
        except Exception as exc:
            raise CandidateExecutionError(
                "invalid_interface",
                f"checkpoint-backed policy load failed: {type(exc).__name__}: {exc}",
            ) from exc
        self._policy.eval()
        self._obs_normalizer: RunningMeanStd | None = None
        if "obs_normalizer" in checkpoint:
            normalizer = checkpoint["obs_normalizer"]
            self._obs_normalizer = RunningMeanStd(
                shape=tuple(normalizer["mean"].shape),
                device=device,
            )
            self._obs_normalizer.mean = normalizer["mean"].to(device)
            self._obs_normalizer.var = normalizer["var"].to(device)
            self._obs_normalizer.count = normalizer["count"].to(device)

    def reset(self, *, batch_size: int, device: str) -> None:
        self._batch_size = batch_size
        self._device = device

    @torch.no_grad()
    def act(self, observation: torch.Tensor, context: CandidateContext) -> torch.Tensor:
        obs = observation
        if self._obs_normalizer is not None:
            obs = self._obs_normalizer.normalize(obs).clamp(-10.0, 10.0)
        action_mean, _value = self._policy(obs)
        return action_mean


def run_discover_evaluate(
    discovery_config_path: Path,
    *,
    candidate: str,
    output: Path,
    gate_name: str | None = None,
    legacy_review_compatibility: bool = False,
    gate_execution_mode: GateExecutionMode | None = None,
    cascade: bool | None = None,
) -> DiscoveryEvaluateResult:
    """Evaluate one discovery candidate and write score/record artifacts."""
    wall_start = time.perf_counter()
    discovery_config = load_discovery_config(discovery_config_path)
    selected_gate = _select_gate(discovery_config, gate_name)
    resolved_gate_execution_mode = _resolve_gate_execution_mode(
        gate_execution_mode=gate_execution_mode,
        cascade=cascade,
    )
    cascade_enabled = _cascade_enabled(
        discovery_config,
        gate_execution_mode=resolved_gate_execution_mode,
        legacy_cascade=cascade,
    )
    if cascade_enabled and _should_run_cascade(discovery_config, selected_gate):
        return _run_discover_evaluate_cascade(
            discovery_config_path,
            discovery_config=discovery_config,
            candidate=candidate,
            output=output,
            target_gate=selected_gate,
            legacy_review_compatibility=legacy_review_compatibility,
            gate_execution_mode=resolved_gate_execution_mode,
        )
    seed_bundle = load_seed_bundle(_seed_bundle_path(discovery_config, selected_gate.seed_split))

    run_dir, score_path = _resolve_output_paths(output)
    run_dir.mkdir(parents=True, exist_ok=True)

    candidate_id = _candidate_id(candidate)
    candidate_snapshot = _snapshot_candidate(candidate, run_dir)
    candidate_artifact_dir = _candidate_artifact_dir(run_dir, candidate_id)
    candidate_artifact_dir.mkdir(parents=True, exist_ok=True)

    gates: list[GateResult] = []
    static_scan_result = _run_static_scan(candidate, discovery_config)
    gates.append(
        GateResult(
            name="static_scan",
            runtime_sec=0.0,
            peak_memory_bytes=0,
            status="passed" if static_scan_result.passed else "failed",
            details=_static_scan_gate_details(static_scan_result),
        )
    )

    experiment_config: ExperimentConfig | None = None
    record: CandidateRecord | None = None
    review_record: ReviewRecord | None = None
    review_path: Path | None = None
    review_start = time.perf_counter()
    metadata_payload: dict[str, Any] | None = None
    candidate_metadata: CandidateMetadata | None = None
    review_task_packet_id = "legacy_direct_evaluate"
    task_packet_artifact: TaskPacketProvenanceArtifact | None = None
    try:
        if not static_scan_result.passed:
            finding = static_scan_result.findings[0]
            raise CandidateExecutionError(finding.category, static_scan_result.failure_reason())

        experiment_config = _build_gate_experiment_config(
            discovery_config,
            selected_gate,
            seed_bundle,
        )
        action_decode = _action_decode_settings(experiment_config)
        device, graph = _resolve_and_validate(
            experiment_config,
            device_override=selected_gate.budget.device,
        )
        obs_config = ObservationConfig(episode_length=experiment_config.simulator.episode_horizon)
        baseline_policy = SSPolicy(experiment_config.policy, graph)
        context = build_candidate_context(
            scenario=_gate_scenario(discovery_config, selected_gate),
            seed_split=selected_gate.seed_split,
            device=device,
            batch_size=experiment_config.simulator.num_envs,
            episode_horizon=experiment_config.simulator.episode_horizon,
            artifact_dir=candidate_artifact_dir,
            graph=graph,
            ss_policy=baseline_policy,
            obs_config=obs_config,
        )
        loaded_candidate = load_candidate_from_ref(candidate, context)
        metadata_payload = dict(loaded_candidate.metadata)
        task_packet_id = metadata_payload.get("task_packet_id")
        if isinstance(task_packet_id, str) and task_packet_id.strip():
            review_task_packet_id = task_packet_id
        candidate_metadata = _normalize_candidate_metadata(
            loaded_candidate,
            discovery_config,
            selected_gate,
        )
        _validate_candidate_metadata(candidate_metadata, discovery_config)
        if not legacy_review_compatibility:
            task_packet_artifact = load_task_packet_provenance_artifact(
                review_task_packet_id,
                run_dir=run_dir,
                candidate=candidate,
            )
            if task_packet_artifact is not None:
                validate_task_packet_provenance_artifact(
                    task_packet_artifact.task_packet,
                    metadata=metadata_payload,
                    candidate_metadata=candidate_metadata,
                    discovery_config=discovery_config,
                )
            assert_candidate_does_not_reference_hidden_seeds(
                candidate=candidate,
                metadata=metadata_payload,
                discovery_config=discovery_config,
            )
        loaded_candidate, trainable_artifacts = _materialize_trainable_candidate(
            candidate_metadata=candidate_metadata,
            discovery_config=discovery_config,
            selected_gate=selected_gate,
            experiment_config=experiment_config,
            loaded_candidate=loaded_candidate,
            run_dir=run_dir,
            candidate_id=candidate_id,
            candidate=candidate,
            graph=graph,
            device=device,
        )
        _smoke_candidate_interface(
            loaded_candidate,
            context,
            candidate_metadata,
            graph,
            action_decode,
        )
        prompt_summary = _candidate_visible_prompt_summary(
            discovery_config,
            seed_bundle,
            gate=selected_gate,
        )
        _assert_promotion_seeds_hidden(discovery_config, prompt_summary)
        if not legacy_review_compatibility:
            review_record = build_review_record(
                candidate_id=candidate_id,
                candidate=candidate,
                task_packet_id=review_task_packet_id,
                run_dir=run_dir,
                candidate_snapshot=candidate_snapshot,
                candidate_artifact_dir=candidate_artifact_dir,
                status="accepted",
                static_scan_result=static_scan_result,
                metadata=metadata_payload,
                candidate_metadata=candidate_metadata,
                failure_category=None,
                failure_reason=None,
                runtime_sec=time.perf_counter() - review_start,
                task_packet_path=(
                    task_packet_artifact.path if task_packet_artifact is not None else None
                ),
            )
            review_path = write_review_record(run_dir, review_record)
            gates.append(review_gate_result(review_record, review_path))
        resolved_config_hash = _hash_json(
            {
                "discovery": discovery_config.model_dump(mode="json"),
                "experiment": experiment_config.model_dump(mode="json"),
                "gate": selected_gate.model_dump(mode="json"),
                "seed_bundle": _redacted_seed_bundle(seed_bundle),
            }
        )
        record = _build_candidate_record(
            candidate_id=candidate_id,
            candidate=candidate,
            loaded_candidate=loaded_candidate,
            candidate_metadata=candidate_metadata,
            selected_gate=selected_gate,
            resolved_config_hash=resolved_config_hash,
            prompt_summary=prompt_summary,
            candidate_snapshot=candidate_snapshot,
            score_path=score_path,
            run_dir=run_dir,
            trainable_artifacts=trainable_artifacts,
        )
        if review_path is not None:
            record.artifact_paths["review_record"] = str(review_path)

        gate_kind = _gate_kind(selected_gate)
        if gate_kind == "runtime_gpu_hot_path":
            metrics, gate_result, peak_memory = _run_runtime_hot_path_gate(
                selected_gate,
                loaded_candidate,
                candidate_metadata,
                context,
                graph,
                run_dir,
                action_decode,
                candidate_source_path=str(candidate_snapshot),
            )
            gates.append(gate_result)
            comparison_list: list[BaselineComparison] = []
            artifact_paths = _write_runtime_gate_artifacts(
                run_dir,
                discovery_config,
                experiment_config,
                seed_bundle,
                record,
                gate_result,
                metrics,
                selected_gate,
            )
            if gate_result.status == "failed":
                raise CandidateExecutionError(
                    str(gate_result.details.get("failure_category", "hidden_cpu_sync")),
                    str(
                        gate_result.details.get(
                            "failure_reason",
                            _runtime_hot_path_failure_reason(gate_result.details),
                        )
                    ),
                )
        else:
            (
                candidate_result,
                baseline_result,
                trivial_result,
                gate_result,
                peak_memory,
            ) = _run_rollout_gate(
                selected_gate,
                experiment_config,
                loaded_candidate,
                candidate_metadata,
                baseline_policy,
                context,
                graph,
                obs_config,
                run_dir,
                action_decode,
            )
            gates.append(gate_result)
            metrics = _score_metrics(candidate_result)
            _assert_metrics_finite(metrics)
            comparison = _baseline_comparison(
                candidate_result,
                baseline_result,
                baseline_id=_baseline_id(experiment_config),
                common_random_numbers=seed_bundle.common_random_numbers,
            )
            trivial_comparison = _baseline_comparison(
                candidate_result,
                trivial_result,
                baseline_id=_trivial_baseline_id(),
                common_random_numbers=seed_bundle.common_random_numbers,
            )
            comparison_list = [comparison, trivial_comparison]
            artifact_paths = _write_success_artifacts(
                run_dir,
                discovery_config,
                experiment_config,
                seed_bundle,
                candidate_result,
                baseline_result,
                trivial_result,
                record,
                selected_gate,
            )
        score = DiscoveryScore(
            candidate_id=candidate_id,
            status="passed",
            metrics=metrics,
            baseline_comparisons=comparison_list,
            seed_split=selected_gate.seed_split,
            scenario=_gate_scenario(discovery_config, selected_gate),
            runtime_sec=time.perf_counter() - wall_start,
            peak_memory_bytes=peak_memory,
            gates=gates,
            hardware=_hardware_metadata(device),
            artifacts=artifact_paths,
        )
        score = enrich_score_metrics(score, discovery_config.scoring)
    except CandidateExecutionError as exc:
        review_record, review_path = _write_review_if_needed(
            legacy_review_compatibility=legacy_review_compatibility,
            review_record=review_record,
            review_path=review_path,
            candidate_id=candidate_id,
            candidate=candidate,
            task_packet_id=review_task_packet_id,
            run_dir=run_dir,
            candidate_snapshot=candidate_snapshot,
            candidate_artifact_dir=candidate_artifact_dir,
            static_scan_result=static_scan_result,
            metadata=metadata_payload,
            candidate_metadata=candidate_metadata,
            failure_category=exc.category,
            failure_reason=exc.reason,
            runtime_sec=time.perf_counter() - review_start,
            task_packet_path=(
                task_packet_artifact.path if task_packet_artifact is not None else None
            ),
            gates=gates,
            status="rejected",
        )
        if record is None:
            record = (
                _build_metadata_failure_candidate_record(
                    candidate_id=candidate_id,
                    candidate=candidate,
                    candidate_metadata=candidate_metadata,
                    discovery_config=discovery_config,
                    selected_gate=selected_gate,
                    run_dir=run_dir,
                    candidate_snapshot=candidate_snapshot,
                    score_path=score_path,
                )
                if candidate_metadata is not None
                else _build_failure_candidate_record(
                    candidate_id,
                    candidate,
                    discovery_config,
                    selected_gate,
                    run_dir,
                    candidate_snapshot,
                    score_path,
                )
            )
        if review_path is not None:
            record.artifact_paths["review_record"] = str(review_path)
        score = _failure_score(
            candidate_id=candidate_id,
            discovery_config=discovery_config,
            selected_gate=selected_gate,
            failure_category=exc.category,
            failure_reason=exc.reason,
            runtime_sec=time.perf_counter() - wall_start,
            gates=gates,
            run_dir=run_dir,
            score_path=score_path,
            record=record,
            device=selected_gate.budget.device,
        )
        score = enrich_score_metrics(score, discovery_config.scoring)
    except torch.cuda.OutOfMemoryError as exc:
        review_record, review_path = _write_review_if_needed(
            legacy_review_compatibility=legacy_review_compatibility,
            review_record=review_record,
            review_path=review_path,
            candidate_id=candidate_id,
            candidate=candidate,
            task_packet_id=review_task_packet_id,
            run_dir=run_dir,
            candidate_snapshot=candidate_snapshot,
            candidate_artifact_dir=candidate_artifact_dir,
            static_scan_result=static_scan_result,
            metadata=metadata_payload,
            candidate_metadata=candidate_metadata,
            failure_category="memory_budget_exceeded",
            failure_reason=str(exc),
            runtime_sec=time.perf_counter() - review_start,
            task_packet_path=(
                task_packet_artifact.path if task_packet_artifact is not None else None
            ),
            gates=gates,
            status="blocked",
        )
        if record is None:
            record = (
                _build_metadata_failure_candidate_record(
                    candidate_id=candidate_id,
                    candidate=candidate,
                    candidate_metadata=candidate_metadata,
                    discovery_config=discovery_config,
                    selected_gate=selected_gate,
                    run_dir=run_dir,
                    candidate_snapshot=candidate_snapshot,
                    score_path=score_path,
                )
                if candidate_metadata is not None
                else _build_failure_candidate_record(
                    candidate_id,
                    candidate,
                    discovery_config,
                    selected_gate,
                    run_dir,
                    candidate_snapshot,
                    score_path,
                )
            )
        if review_path is not None:
            record.artifact_paths["review_record"] = str(review_path)
        score = _failure_score(
            candidate_id=candidate_id,
            discovery_config=discovery_config,
            selected_gate=selected_gate,
            failure_category="memory_budget_exceeded",
            failure_reason=str(exc),
            runtime_sec=time.perf_counter() - wall_start,
            gates=gates,
            run_dir=run_dir,
            score_path=score_path,
            record=record,
            device=selected_gate.budget.device,
        )
        score = enrich_score_metrics(score, discovery_config.scoring)
    except Exception as exc:
        review_record, review_path = _write_review_if_needed(
            legacy_review_compatibility=legacy_review_compatibility,
            review_record=review_record,
            review_path=review_path,
            candidate_id=candidate_id,
            candidate=candidate,
            task_packet_id=review_task_packet_id,
            run_dir=run_dir,
            candidate_snapshot=candidate_snapshot,
            candidate_artifact_dir=candidate_artifact_dir,
            static_scan_result=static_scan_result,
            metadata=metadata_payload,
            candidate_metadata=candidate_metadata,
            failure_category="simulator_invariant_failed",
            failure_reason=f"{type(exc).__name__}: {exc}",
            runtime_sec=time.perf_counter() - review_start,
            task_packet_path=(
                task_packet_artifact.path if task_packet_artifact is not None else None
            ),
            gates=gates,
            status="blocked",
        )
        if record is None:
            record = (
                _build_metadata_failure_candidate_record(
                    candidate_id=candidate_id,
                    candidate=candidate,
                    candidate_metadata=candidate_metadata,
                    discovery_config=discovery_config,
                    selected_gate=selected_gate,
                    run_dir=run_dir,
                    candidate_snapshot=candidate_snapshot,
                    score_path=score_path,
                )
                if candidate_metadata is not None
                else _build_failure_candidate_record(
                    candidate_id,
                    candidate,
                    discovery_config,
                    selected_gate,
                    run_dir,
                    candidate_snapshot,
                    score_path,
                )
            )
        if review_path is not None:
            record.artifact_paths["review_record"] = str(review_path)
        score = _failure_score(
            candidate_id=candidate_id,
            discovery_config=discovery_config,
            selected_gate=selected_gate,
            failure_category="simulator_invariant_failed",
            failure_reason=f"{type(exc).__name__}: {exc}",
            runtime_sec=time.perf_counter() - wall_start,
            gates=gates,
            run_dir=run_dir,
            score_path=score_path,
            record=record,
            device=selected_gate.budget.device,
        )
        score = enrich_score_metrics(score, discovery_config.scoring)

    record_path = run_dir / "candidate_record.json"
    if review_path is not None:
        record.artifact_paths.setdefault("review_record", str(review_path))
        score.artifacts.setdefault("review_record", str(review_path))
    _write_json(record_path, record.model_dump(mode="json"))
    score.artifacts.setdefault("candidate_record", str(record_path))
    gate_artifact_path = _write_selected_gate_artifact(
        run_dir=run_dir,
        score=score,
        record=record,
        gate=selected_gate,
        score_path=score_path,
        record_path=record_path,
        discovery_config=discovery_config,
    )
    score.artifacts.setdefault("evaluation_gate_result", str(gate_artifact_path))
    score.artifacts.setdefault(
        f"evaluation_gate_result_{selected_gate.name}",
        str(gate_artifact_path),
    )
    diagnosis_path = _write_evaluation_diagnosis(
        run_dir=run_dir,
        score=score,
        gate=selected_gate,
        gate_execution_mode=resolved_gate_execution_mode,
    )
    score.artifacts.setdefault("evaluation_diagnosis", str(diagnosis_path))
    manifest_path = _write_evaluation_manifest(
        run_dir=run_dir,
        discovery_config_path=discovery_config_path,
        discovery_config=discovery_config,
        candidate_ref=candidate,
        score=score,
        record=record,
        gate=selected_gate,
        score_path=score_path,
        record_path=record_path,
        gate_execution_mode=resolved_gate_execution_mode,
    )
    score.artifacts.setdefault("manifest", str(manifest_path))
    _write_json(score_path, score.model_dump(mode="json"))
    return DiscoveryEvaluateResult(
        score=score,
        candidate_record=record,
        run_dir=run_dir,
        score_path=score_path,
        candidate_record_path=record_path,
    )


def _write_review_if_needed(
    *,
    legacy_review_compatibility: bool,
    review_record: ReviewRecord | None,
    review_path: Path | None,
    candidate_id: str,
    candidate: str,
    task_packet_id: str,
    run_dir: Path,
    candidate_snapshot: Path | None,
    candidate_artifact_dir: Path,
    static_scan_result: StaticScanResult,
    metadata: dict[str, Any] | None,
    candidate_metadata: CandidateMetadata | None,
    failure_category: FailureCategory,
    failure_reason: str,
    runtime_sec: float,
    task_packet_path: Path | None,
    gates: list[GateResult],
    status: ReviewRecordStatus,
) -> tuple[ReviewRecord | None, Path | None]:
    if legacy_review_compatibility or review_record is not None:
        return review_record, review_path
    review_record = build_review_record(
        candidate_id=candidate_id,
        candidate=candidate,
        task_packet_id=task_packet_id,
        run_dir=run_dir,
        candidate_snapshot=candidate_snapshot,
        candidate_artifact_dir=candidate_artifact_dir,
        status=status,
        static_scan_result=static_scan_result,
        metadata=metadata,
        candidate_metadata=candidate_metadata,
        failure_category=failure_category,
        failure_reason=failure_reason,
        runtime_sec=runtime_sec,
        task_packet_path=task_packet_path,
    )
    review_path = write_review_record(run_dir, review_record)
    gates.append(review_gate_result(review_record, review_path))
    return review_record, review_path


def _gate_budgets_with_sentinel(raw: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Return ``(gate_name, budget_dict)`` for every gate using the sentinel."""
    out: list[tuple[str, dict[str, Any]]] = []
    for idx, gate in enumerate(raw.get("gates") or []):
        budget = gate.get("budget")
        if not isinstance(budget, dict):
            continue
        if budget.get("device_source") is not None:
            out.append((gate.get("name", f"gate[{idx}]"), budget))
    return out


def _default_compute_config_path() -> Path:
    """Resolve ``configs/runtime/compute.yaml`` under the installed repo root.

    Walks up from this package's ``__file__`` so resolution still works when
    the active working directory is a tmp dir (e.g. inside pytest fixtures).
    """
    from inventory_lab.config.compute import find_repo_root

    return find_repo_root(Path(__file__)) / DEFAULT_COMPUTE_CONFIG_PATH


def _repo_root() -> Path:
    from inventory_lab.config.compute import find_repo_root

    return find_repo_root(Path(__file__))


def load_discovery_config(
    path: Path,
    *,
    compute_config_path: Path | str | None = None,
) -> DiscoveryConfig:
    """Load and validate a discovery YAML config.

    Gate budgets that use ``device_source: experiment_compute`` are resolved
    against ``compute_config_path`` (default: ``configs/runtime/compute.yaml``
    under the repo root) so downstream gate logic always sees a literal device
    string. Discovery configs whose gates all pin a literal ``device`` (e.g.
    test fixtures) are loaded without touching the compute config.
    """
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"discovery config must be a YAML mapping: {path}")

    sentinel_budgets = _gate_budgets_with_sentinel(raw)
    if sentinel_budgets:
        compute_path = (
            Path(compute_config_path)
            if compute_config_path is not None
            else _default_compute_config_path()
        )
        compute = load_compute_config(compute_path)
        for gate_name, budget in sentinel_budgets:
            resolve_device_sentinel(
                budget,
                compute,
                context=f"Discovery gate '{gate_name}' under '{path}'",
            )

    return DiscoveryConfig(**raw)


def load_seed_bundle(path: Path) -> DiscoverySeedBundleConfig:
    """Load and validate a seed-bundle YAML config."""
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"seed bundle must be a YAML mapping: {path}")
    return DiscoverySeedBundleConfig(**raw)


def run_pre_handoff_static_validation(
    discovery_config_path: Path,
    *,
    candidate: str | Path,
    output: Path,
    gate_name: str | None = None,
    report_artifact_id: str | Path = Path("implementation") / "pre_handoff_validation.json",
) -> PreHandoffValidationReport:
    """Run evaluator-owned static validation before generated-candidate handoff.

    This path intentionally stops at static-scan semantics. It does not import
    candidate code, launch rollout/runtime gates, rank candidates, or touch TS2
    and promotion gates.
    """

    discovery_config = load_discovery_config(discovery_config_path)
    selected_gate = _select_gate(discovery_config, gate_name)
    candidate_path = Path(candidate)
    report_artifact_path = Path(report_artifact_id)
    scan_result = _run_static_scan(str(candidate_path), discovery_config)
    failure_category: FailureCategory | None = None
    failure_reason: str | None = None
    if not scan_result.passed:
        failure_category = (
            scan_result.findings[0].category if scan_result.findings else "static_check_failed"
        )
        failure_reason = scan_result.failure_reason()
    repair_context = (
        _static_scan_repair_context(scan_result, failure_category=failure_category)
        if failure_category is not None
        else None
    )
    report = PreHandoffValidationReport(
        status="passed" if scan_result.passed else "failed",
        candidate_source_path=(
            scan_result.candidate_source_path
            if scan_result.candidate_source_path is not None
            else str(candidate_path)
        ),
        owning_contract=scan_result.owning_contract,
        gate_name=selected_gate.name,
        gate_kind=_gate_kind(selected_gate),
        report_artifact_id=report_artifact_path.as_posix(),
        failure_category=failure_category,
        failure_reason=failure_reason,
        repair_context=repair_context,
        static_scan={
            "status": "passed" if scan_result.passed else "failed",
            "finding_count": len(scan_result.findings),
            "findings": [
                {
                    "category": finding.category,
                    "message": finding.message,
                    "line": finding.line,
                }
                for finding in scan_result.findings
            ],
        },
    )
    report_path = output / report_artifact_path
    _write_json(report_path, report.model_dump(mode="json"))
    return report


def _resolve_gate_execution_mode(
    *,
    gate_execution_mode: GateExecutionMode | None,
    cascade: bool | None,
) -> GateExecutionMode:
    """Resolve the typed gate mode while keeping the legacy cascade hook compatible."""
    if gate_execution_mode is None:
        return "single_gate" if cascade is False else "cascade"
    if cascade is not None:
        cascade_mode: GateExecutionMode = "cascade" if cascade else "single_gate"
        if cascade_mode != gate_execution_mode:
            raise ValueError(
                "gate_execution_mode conflicts with legacy cascade override: "
                f"{gate_execution_mode!r} vs cascade={cascade!r}"
            )
    return gate_execution_mode


def _cascade_enabled(
    discovery_config: DiscoveryConfig,
    *,
    gate_execution_mode: GateExecutionMode,
    legacy_cascade: bool | None,
) -> bool:
    if gate_execution_mode == "single_gate":
        return False
    return discovery_config.cascade.enabled if legacy_cascade is None else legacy_cascade


def _should_run_cascade(config: DiscoveryConfig, target_gate: DiscoveryGateConfig) -> bool:
    cascade_gates = _cascade_target_gates(config, target_gate)
    return len(cascade_gates) > 1


def _run_discover_evaluate_cascade(
    discovery_config_path: Path,
    *,
    discovery_config: DiscoveryConfig,
    candidate: str,
    output: Path,
    target_gate: DiscoveryGateConfig,
    legacy_review_compatibility: bool,
    gate_execution_mode: GateExecutionMode,
) -> DiscoveryEvaluateResult:
    """Run configured gates in order until a hard stop or the target gate passes."""
    cascade_start = time.perf_counter()
    run_dir, score_path = _resolve_output_paths(output)
    run_dir.mkdir(parents=True, exist_ok=True)
    cascade_gates = _cascade_target_gates(discovery_config, target_gate)
    entries: list[dict[str, Any]] = []
    skipped_entries: list[dict[str, Any]] = []
    aggregate_gates: list[GateResult] = []
    final_result: DiscoveryEvaluateResult | None = None
    remaining_gates: list[DiscoveryGateConfig] = []
    stop_reason = "cascade_complete"

    for idx, gate in enumerate(cascade_gates):
        gate_run_dir = run_dir / "gate_runs" / gate.name
        result = run_discover_evaluate(
            discovery_config_path,
            candidate=candidate,
            output=gate_run_dir,
            gate_name=gate.name,
            legacy_review_compatibility=legacy_review_compatibility,
            gate_execution_mode="single_gate",
        )
        final_result = result
        next_gate = cascade_gates[idx + 1] if idx + 1 < len(cascade_gates) else None
        decision = escalation_decision(
            result.score,
            current_gate=gate,
            next_gate=next_gate,
            cascade=discovery_config.cascade,
            scoring=discovery_config.scoring,
        )
        gate_artifact_key = f"evaluation_gate_result_{gate.name}"
        gate_artifact_path = result.score.artifacts.get(
            gate_artifact_key,
            result.score.artifacts.get("evaluation_gate_result"),
        )
        if gate_artifact_path is not None:
            _update_gate_artifact_escalation(Path(gate_artifact_path), decision.reason)
        aggregate_gates.append(_cascade_score_gate(result.score, gate, decision.reason))
        entries.append(
            _cascade_entry(
                result=result,
                gate=gate,
                gate_artifact_path=gate_artifact_path,
                decision=decision.reason,
            )
        )
        if not decision.should_continue:
            remaining_gates = cascade_gates[idx + 1 :]
            stop_reason = decision.reason
            break

    if final_result is None:
        raise ValueError("cascade has no runnable gates")

    summary_path = run_dir / "cascade_summary.json"
    candidate_record = final_result.candidate_record.model_copy(
        update={
            "artifact_paths": {
                **final_result.candidate_record.artifact_paths,
                "run_dir": str(run_dir),
            }
        }
    )
    record_path = run_dir / "candidate_record.json"
    _write_json(record_path, candidate_record.model_dump(mode="json"))
    total_runtime = time.perf_counter() - cascade_start
    skipped_artifacts: dict[str, str] = {}
    for skipped_gate in remaining_gates:
        skipped_artifact_paths = {
            "score": str(score_path),
            "candidate_record": str(record_path),
            "cascade_summary": str(summary_path),
        }
        skipped_gate_result = build_skipped_evaluation_gate_result(
            score=final_result.score,
            candidate_record=candidate_record,
            gate=skipped_gate,
            scoring=discovery_config.scoring,
            artifact_paths=skipped_artifact_paths,
            escalation_reason=stop_reason,
        )
        skipped_path = write_evaluation_gate_result(run_dir, skipped_gate_result)
        skipped_artifacts[f"evaluation_gate_result_{skipped_gate.name}"] = str(skipped_path)
        skipped_entries.append(
            {
                "gate_name": skipped_gate.name,
                "gate_kind": _gate_kind(skipped_gate),
                "seed_split": skipped_gate.seed_split,
                "status": "skipped",
                "failure_category": final_result.score.failure_category,
                "failure_reason": f"cascade stopped before this gate: {stop_reason}",
                "runtime_sec": 0.0,
                "peak_memory_bytes": 0,
                "evaluation_gate_result": str(skipped_path),
                "escalation_decision": stop_reason,
            }
        )
    cascade_artifacts = {
        f"evaluation_gate_result_{entry['gate_name']}": entry["evaluation_gate_result"]
        for entry in entries
        if entry["evaluation_gate_result"] is not None
    }
    cascade_score_artifacts = {
        f"cascade_gate_score_{entry['gate_name']}": entry["score_path"] for entry in entries
    }
    final_score = final_result.score.model_copy(
        update={
            "runtime_sec": total_runtime,
            "peak_memory_bytes": max(
                [entry["peak_memory_bytes"] for entry in entries if entry["peak_memory_bytes"]]
                or [final_result.score.peak_memory_bytes]
            ),
            "gates": aggregate_gates,
            "artifacts": {
                **final_result.score.artifacts,
                **cascade_artifacts,
                **skipped_artifacts,
                **cascade_score_artifacts,
                "candidate_record": str(record_path),
                "cascade_summary": str(summary_path),
                "cascade_final_gate_score": str(final_result.score_path),
            },
        }
    )
    final_score = enrich_score_metrics(final_score, discovery_config.scoring)
    diagnosis_path = _write_evaluation_diagnosis(
        run_dir=run_dir,
        score=final_score,
        gate=target_gate,
        gate_execution_mode=gate_execution_mode,
    )
    final_score = final_score.model_copy(
        update={
            "artifacts": {
                **final_score.artifacts,
                "evaluation_diagnosis": str(diagnosis_path),
            }
        }
    )
    _write_json(
        summary_path,
        {
            "schema_version": 1,
            "candidate_id": final_score.candidate_id,
            "target_gate": target_gate.name,
            "gate_execution_mode": gate_execution_mode,
            "status": final_score.status,
            "primary_metric": final_score.primary_metric,
            "final_seed_split": final_score.seed_split,
            "final_gate": {
                "gate_name": entries[-1]["gate_name"] if entries else None,
                "run_dir": str(final_result.run_dir),
                "score_path": str(final_result.score_path),
                "candidate_record_path": str(final_result.candidate_record_path),
            },
            "entries": entries,
            "skipped_entries": skipped_entries,
        },
    )
    manifest_path = _write_evaluation_manifest(
        run_dir=run_dir,
        discovery_config_path=discovery_config_path,
        discovery_config=discovery_config,
        candidate_ref=candidate,
        score=final_score,
        record=candidate_record,
        gate=target_gate,
        score_path=score_path,
        record_path=record_path,
        gate_execution_mode=gate_execution_mode,
    )
    final_score = final_score.model_copy(
        update={"artifacts": {**final_score.artifacts, "manifest": str(manifest_path)}}
    )
    _write_json(score_path, final_score.model_dump(mode="json"))
    return DiscoveryEvaluateResult(
        score=final_score,
        candidate_record=candidate_record,
        run_dir=run_dir,
        score_path=score_path,
        candidate_record_path=record_path,
    )


def _cascade_target_gates(
    config: DiscoveryConfig,
    target_gate: DiscoveryGateConfig,
) -> list[DiscoveryGateConfig]:
    """Return non-static gates up to and including the target gate."""
    gates: list[DiscoveryGateConfig] = []
    for gate in config.gates:
        if _gate_kind(gate) == "static_scan":
            if gate.name == target_gate.name:
                break
            continue
        gates.append(gate)
        if gate.name == target_gate.name:
            break
    return gates


def _cascade_score_gate(
    score: DiscoveryScore,
    gate: DiscoveryGateConfig,
    decision: str,
) -> GateResult:
    selected = next((item for item in reversed(score.gates) if item.name == gate.name), None)
    if selected is None:
        status = "passed" if score.status == "passed" else "failed"
        return GateResult(
            name=gate.name,
            runtime_sec=score.runtime_sec,
            peak_memory_bytes=score.peak_memory_bytes,
            status=status,
            details={
                "kind": _gate_kind(gate),
                "seed_split": gate.seed_split,
                "cascade_decision": decision,
                "failure_category": score.failure_category,
            },
        )
    return selected.model_copy(
        update={
            "details": {
                **selected.details,
                "cascade_decision": decision,
            }
        }
    )


def _cascade_entry(
    *,
    result: DiscoveryEvaluateResult,
    gate: DiscoveryGateConfig,
    gate_artifact_path: str | None,
    decision: str,
) -> dict[str, Any]:
    return {
        "gate_name": gate.name,
        "gate_kind": _gate_kind(gate),
        "seed_split": gate.seed_split,
        "status": result.score.status,
        "failure_category": result.score.failure_category,
        "failure_reason": result.score.failure_reason,
        "primary_metric_value": result.score.metrics.get(result.score.primary_metric),
        "percent_delta_mean_total_cost": (
            result.score.baseline_comparisons[0].percent_delta_mean_total_cost
            if result.score.baseline_comparisons
            else None
        ),
        "runtime_sec": result.score.runtime_sec,
        "peak_memory_bytes": result.score.peak_memory_bytes,
        "score_path": str(result.score_path),
        "candidate_record_path": str(result.candidate_record_path),
        "evaluation_gate_result": gate_artifact_path,
        "escalation_decision": decision,
    }


def _update_gate_artifact_escalation(path: Path, decision: str) -> None:
    if not path.exists():
        return
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return
    raw["escalation_decision"] = decision
    path.write_text(json.dumps(raw, indent=2, sort_keys=True), encoding="utf-8")


def _select_gate(config: DiscoveryConfig, gate_name: str | None) -> DiscoveryGateConfig:
    if gate_name is not None:
        for gate in config.gates:
            if gate.name == gate_name:
                return gate
        raise ValueError(f"unknown discovery gate {gate_name!r}")
    non_static = [gate for gate in config.gates if gate.name != "static_scan"]
    search_gates = [gate for gate in non_static if gate.seed_split == "search"]
    ts1_search_gates = [gate for gate in search_gates if _gate_kind(gate) == "ts1_search_ranking"]
    if ts1_search_gates:
        return ts1_search_gates[-1]
    if search_gates:
        return search_gates[-1]
    visible_gates = [
        gate for gate in non_static if gate.seed_split in config.seeds.candidate_visible_splits
    ]
    if visible_gates:
        return visible_gates[-1]
    if non_static:
        return non_static[-1]
    return config.gates[-1]


def _gate_kind(gate: DiscoveryGateConfig) -> str:
    return gate.kind or gate.name


def _seed_bundle_path(config: DiscoveryConfig, split: str) -> Path:
    if split == "search":
        return config.seeds.search
    if split == "validation":
        return config.seeds.validation
    if split == "promotion":
        return config.seeds.promotion
    raise ValueError(f"unknown seed split: {split}")


def _build_gate_experiment_config(
    discovery_config: DiscoveryConfig,
    gate: DiscoveryGateConfig,
    seed_bundle: DiscoverySeedBundleConfig,
) -> ExperimentConfig:
    target = gate.target or discovery_config.target
    experiment = load_experiment(target.experiment)
    num_envs = gate.budget.num_envs if gate.budget.num_envs is not None else seed_bundle.num_envs
    horizon = (
        gate.budget.episode_horizon
        if gate.budget.episode_horizon is not None
        else seed_bundle.episode_horizon
    )
    simulator = experiment.simulator.model_copy(
        update={
            "device": gate.budget.device,
            "num_envs": num_envs,
            "episode_horizon": horizon,
        }
    )
    evaluation = experiment.evaluation.model_copy(
        update={
            "num_episodes": len(seed_bundle.seed_ids) * num_envs,
            "seeds": seed_bundle.seed_ids,
        }
    )
    return experiment.model_copy(update={"simulator": simulator, "evaluation": evaluation})


def _gate_scenario(discovery_config: DiscoveryConfig, gate: DiscoveryGateConfig) -> str:
    return str(gate_target(discovery_config, gate)["scenario"])


def _action_decode_settings(experiment_config: ExperimentConfig) -> _ActionDecodeSettings:
    action_config = experiment_config.training.action
    return _ActionDecodeSettings(
        method=NonNegativityMethod(action_config.method),
        scale=action_config.scale,
        round_to_int=action_config.round_to_int,
    )


def _run_static_scan(candidate: str, config: DiscoveryConfig) -> StaticScanResult:
    if candidate.startswith("builtin:"):
        return StaticScanResult(passed=True)
    return scan_candidate_file(Path(candidate), config.candidate)


def _static_scan_gate_details(scan_result: StaticScanResult) -> dict[str, Any]:
    details: dict[str, Any] = {
        "kind": "static_scan",
        "finding_count": len(scan_result.findings),
    }
    if scan_result.passed:
        return details
    failure_category = (
        scan_result.findings[0].category if scan_result.findings else "static_check_failed"
    )
    details.update(
        {
            "failure_category": failure_category,
            "failure_reason": scan_result.failure_reason(),
            "repair_context": _static_scan_repair_context(
                scan_result,
                failure_category=failure_category,
            ).model_dump(mode="json"),
        }
    )
    return details


def _static_scan_repair_context(
    scan_result: StaticScanResult,
    *,
    failure_category: FailureCategory | None = None,
) -> FailureRepairContext:
    category = failure_category or (
        scan_result.findings[0].category if scan_result.findings else "static_check_failed"
    )
    diagnostic_kind = _static_scan_diagnostic_kind(scan_result)
    return FailureRepairContext(
        failure_category=category,
        diagnostic_kind=diagnostic_kind,
        gate_name="static_scan",
        gate_kind="static_scan",
        candidate_source_path=scan_result.candidate_source_path,
        owning_contract=scan_result.owning_contract,
        synchronization_evidence=(
            _static_finding_summary(scan_result)
            if diagnostic_kind == "explicit_static_sync"
            else {}
        ),
        mechanism_review=(
            _mechanism_review_summary(scan_result) if diagnostic_kind == "mechanism_drift" else {}
        ),
    )


def _static_scan_diagnostic_kind(scan_result: StaticScanResult) -> str:
    messages = " ".join(finding.message.lower() for finding in scan_result.findings)
    if any(
        token in messages
        for token in (
            "host-synchronization",
            ".cpu",
            ".numpy",
            ".item",
            ".tolist",
            "python scalar",
        )
    ):
        return "explicit_static_sync"
    if any(
        token in messages
        for token in (
            "action_scale_probe",
            "constant-zero",
            "shape-only",
            "representation metadata mismatch",
            "feature_contract",
            "smoke implementation",
        )
    ):
        return "mechanism_drift"
    if any(token in messages for token in ("artifact", "manifest", "evidence pack")):
        return "artifact_contract"
    return "other"


def _static_finding_summary(scan_result: StaticScanResult) -> dict[str, Any]:
    return {
        "static_findings": [
            {
                "category": finding.category,
                "message": finding.message,
                "line": finding.line,
            }
            for finding in scan_result.findings
        ]
    }


def _mechanism_review_summary(scan_result: StaticScanResult) -> dict[str, Any]:
    messages = [finding.message.lower() for finding in scan_result.findings]

    def status_for(*tokens: str) -> str:
        has_token = any(token in message for message in messages for token in tokens)
        return "failed" if has_token else "passed"

    return {
        "checks": {
            "representation_metadata_match": status_for("representation metadata mismatch"),
            "neural_not_action_scale_probe": status_for(
                "action_scale_probe",
                "smoke implementation",
            ),
            "observation_value_use": status_for("shape-only", "not only observation shape/device"),
            "non_constant_behavior": status_for("constant-zero"),
            "feature_contract_matches_metadata": status_for("feature_contract"),
        },
        "static_findings": [
            {
                "category": finding.category,
                "message": finding.message,
                "line": finding.line,
            }
            for finding in scan_result.findings
        ],
    }


def _normalize_candidate_metadata(
    loaded_candidate: LoadedCandidate,
    discovery_config: DiscoveryConfig,
    selected_gate: DiscoveryGateConfig,
) -> CandidateMetadata:
    raw = dict(loaded_candidate.metadata)
    if loaded_candidate.source_kind == "path":
        required = (
            "hypothesis",
            "mdp_declaration",
            "allowed_imports",
            "mutation_scope",
            "device",
            "budgets",
        )
        missing = [name for name in required if name not in raw]
        if missing:
            raise CandidateExecutionError(
                "invalid_interface",
                f"candidate metadata missing required fields: {missing}",
            )
    raw.setdefault("family", discovery_config.candidate.family)
    raw.setdefault("representation", "direct_policy")
    raw.setdefault("policy_search_representation", raw.get("representation", "direct_policy"))
    raw.setdefault("action_format", "simulator_action")
    raw.setdefault(
        "implementation_mechanism",
        "builtin_policy" if loaded_candidate.source_kind == "builtin" else "manual_candidate",
    )
    raw.setdefault("hypothesis", "candidate policy")
    raw.setdefault("mdp_declaration", _default_mdp_declaration())
    raw.setdefault("allowed_imports", discovery_config.candidate.allowed_imports)
    raw.setdefault("mutation_scope", discovery_config.candidate.mutation_scope)
    raw.setdefault("device", selected_gate.budget.device)
    raw.setdefault(
        "budgets",
        {
            "timeout_sec": selected_gate.budget.timeout_sec,
            "memory_bytes": selected_gate.budget.memory_bytes,
            "device": selected_gate.budget.device,
        },
    )
    try:
        return CandidateMetadata(**raw)
    except ValueError as exc:
        raise CandidateExecutionError("semantic_drift", str(exc)) from exc


def _validate_candidate_metadata(
    candidate_metadata: CandidateMetadata,
    discovery_config: DiscoveryConfig,
) -> None:
    if candidate_metadata.family != discovery_config.candidate.family:
        raise CandidateExecutionError(
            "invalid_interface",
            "candidate family "
            f"{candidate_metadata.family!r} does not match discovery config family "
            f"{discovery_config.candidate.family!r}",
        )

    if (
        candidate_metadata.implementation_mechanism
        not in discovery_config.candidate.implementation_mechanisms
    ):
        raise CandidateExecutionError(
            "invalid_interface",
            "candidate implementation_mechanism "
            f"{candidate_metadata.implementation_mechanism!r} is not allowed by "
            "discovery config",
        )
    if candidate_metadata.action_format not in discovery_config.candidate.action_formats:
        raise CandidateExecutionError(
            "invalid_interface",
            f"candidate action_format {candidate_metadata.action_format!r} is not allowed "
            "by discovery config",
        )
    if candidate_metadata.implementation_mechanism != "builtin_policy":
        if candidate_metadata.representation not in discovery_config.candidate.representations:
            raise CandidateExecutionError(
                "invalid_interface",
                f"candidate representation {candidate_metadata.representation!r} is not "
                "allowed by discovery config",
            )
        if (
            candidate_metadata.policy_search_representation
            not in discovery_config.candidate.policy_search_representations
        ):
            raise CandidateExecutionError(
                "invalid_interface",
                "candidate policy_search_representation "
                f"{candidate_metadata.policy_search_representation!r} is not allowed by "
                "discovery config",
            )

    configured_imports = set(discovery_config.candidate.allowed_imports)
    extra_imports = sorted(set(candidate_metadata.allowed_imports) - configured_imports)
    if extra_imports:
        raise CandidateExecutionError(
            "static_check_failed",
            f"candidate metadata requests imports outside discovery config: {extra_imports}",
        )

    configured_scope = tuple(discovery_config.candidate.mutation_scope)
    extra_scope = sorted(
        {
            *disallowed_mutation_surfaces(
                candidate_metadata.mutation_scope,
                allowed_mutation_surface=configured_scope,
            ),
            *forbidden_requested_mutation_surfaces(candidate_metadata.mutation_scope),
        }
    )
    if extra_scope:
        raise CandidateExecutionError(
            "semantic_drift",
            f"candidate metadata requests mutation scope outside discovery config: {extra_scope}",
        )

    final_metric = candidate_metadata.mdp_declaration.objective_function.final_metric
    if final_metric != "mean_total_cost":
        raise CandidateExecutionError(
            "semantic_drift",
            f"final evaluation metric must remain mean_total_cost, got {final_metric!r}",
        )
    metadata_final_metric = _metadata_extra(candidate_metadata, "final_metric", None)
    if metadata_final_metric not in {None, "mean_total_cost"}:
        raise CandidateExecutionError(
            "semantic_drift",
            f"candidate metadata cannot set final_metric={metadata_final_metric!r}",
        )

    reward_shaper_affects_final = bool(
        _metadata_extra(candidate_metadata, "affects_final_evaluation", False)
    )
    if candidate_metadata.family == "reward_shaper" and reward_shaper_affects_final:
        raise CandidateExecutionError(
            "semantic_drift",
            "reward shaping metadata may not affect final evaluation",
        )

    if candidate_metadata.family == "curriculum":
        forbidden = [
            key
            for key in ("target_evaluation", "target_eval", "evaluation_config", "final_evaluation")
            if _metadata_extra(candidate_metadata, key, None) is not None
        ]
        if forbidden:
            raise CandidateExecutionError(
                "semantic_drift",
                f"curriculum metadata cannot define target evaluation fields: {forbidden}",
            )

    if candidate_metadata.family == "analyzer":
        analyzer_mutation_fields = (
            "mutates_artifacts",
            "mutates_simulator_outputs",
            "writes_simulator_outputs",
        )
        mutating_flags = [
            key
            for key in analyzer_mutation_fields
            if bool(_metadata_extra(candidate_metadata, key, False))
        ]
        if mutating_flags:
            raise CandidateExecutionError(
                "forbidden_side_effect",
                f"analyzer metadata declares mutation of logged outputs: {mutating_flags}",
            )

    if candidate_metadata.family == "trainable_policy":
        num_ranks = int(_metadata_extra(candidate_metadata, "num_training_ranks", 1))
        distributed = bool(_metadata_extra(candidate_metadata, "distributed_training", False))
        if distributed or num_ranks != 1:
            raise CandidateExecutionError(
                "invalid_interface",
                "trainable candidates are single-rank only unless multi-node candidate "
                "training is explicitly approved",
            )
        if candidate_metadata.implementation_mechanism not in {
            "trainable_module",
            "trained_checkpoint",
        }:
            raise CandidateExecutionError(
                "invalid_interface",
                "trainable_policy candidates require implementation_mechanism "
                "'trainable_module' or 'trained_checkpoint'",
            )
        if candidate_metadata.action_format != "raw_representation":
            raise CandidateExecutionError(
                "invalid_interface",
                "trainable_policy candidates must declare action_format='raw_representation'",
            )
        if not candidate_metadata.model_class:
            raise CandidateExecutionError(
                "invalid_interface",
                "trainable_policy candidates must declare model_class",
            )
        if (
            candidate_metadata.implementation_mechanism == "trainable_module"
            and not candidate_metadata.training_experiment_path
        ):
            raise CandidateExecutionError(
                "invalid_interface",
                "trainable_module candidates must declare training_experiment_path",
            )
        if (
            candidate_metadata.implementation_mechanism == "trained_checkpoint"
            and not candidate_metadata.checkpoint_path
        ):
            raise CandidateExecutionError(
                "invalid_interface",
                "trained_checkpoint candidates must declare checkpoint_path",
            )


def _metadata_extra(candidate_metadata: CandidateMetadata, key: str, default: Any) -> Any:
    if candidate_metadata.model_extra is None:
        return default
    return candidate_metadata.model_extra.get(key, default)


def _materialize_trainable_candidate(
    *,
    candidate_metadata: CandidateMetadata,
    discovery_config: DiscoveryConfig,
    selected_gate: DiscoveryGateConfig,
    experiment_config: ExperimentConfig,
    loaded_candidate: LoadedCandidate,
    run_dir: Path,
    candidate_id: str,
    candidate: str,
    graph: Any,
    device: str,
) -> tuple[LoadedCandidate, TrainableCandidateArtifacts | None]:
    if candidate_metadata.family != "trainable_policy":
        return loaded_candidate, None

    if not discovery_config.trainable.enabled:
        raise CandidateExecutionError(
            "invalid_interface",
            "trainable candidate received but discovery config trainable.enabled is false",
        )
    stage_name = (
        candidate_metadata.training_evidence_tier or discovery_config.trainable.default_stage
    )
    stage = discovery_config.trainable.stages.get(stage_name)
    if stage is None:
        raise CandidateExecutionError(
            "invalid_interface",
            f"trainable evidence tier {stage_name!r} is not configured",
        )
    if candidate_metadata.action_format != "raw_representation":
        raise CandidateExecutionError(
            "invalid_interface",
            "trainable checkpoint-backed candidates must declare "
            "action_format='raw_representation'",
        )

    candidate_dir = run_dir / candidate_id
    checkpoint_dir = candidate_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = candidate_dir / "training_config_snapshot.json"
    training_curve_path = candidate_dir / "training_curve.json"
    training_stage_path = candidate_dir / "training_stage.json"

    model_class = candidate_metadata.model_class or "inventory_lab.policies.mlp_policy.MLPPolicy"
    training_experiment_path = _resolve_training_experiment_path(
        candidate_metadata,
        candidate,
    )
    training_payload = _training_snapshot_payload(
        candidate_metadata,
        training_experiment_path,
        stage,
    )
    _write_json(snapshot_path, training_payload)
    training_config_hash = _hash_file(snapshot_path)

    try:
        if candidate_metadata.implementation_mechanism == "trainable_module":
            training_execution = _run_real_training_stage(
                training_experiment_path=training_experiment_path,
                checkpoint_dir=checkpoint_dir,
                stage=stage,
            )
            _write_json(training_curve_path, training_execution.curve_payload)
            checkpoint_path, selected_metric = _select_training_checkpoint(
                checkpoint_dir=checkpoint_dir,
                training_curve_path=training_curve_path,
                selection_metric=(
                    candidate_metadata.checkpoint_selection_metric
                    or stage.checkpoint_selection_metric
                ),
            )
        elif candidate_metadata.implementation_mechanism == "trained_checkpoint":
            checkpoint_path = _resolve_checkpoint_metadata_path(candidate_metadata, candidate)
            _write_json(training_curve_path, {"schema_version": 1, "update_metrics": []})
            selected_metric = _selected_metric_from_checkpoint(
                checkpoint_path,
                metric_name=(
                    candidate_metadata.checkpoint_selection_metric
                    or stage.checkpoint_selection_metric
                ),
            )
            training_execution = TrainingStageExecution(
                curve_payload={"schema_version": 1, "update_metrics": []},
                launch_plan=TrainingLaunchPlan(
                    command=[],
                    entrypoint="trained_checkpoint_metadata",
                    launcher="pretrained_checkpoint",
                    distributed_training=False,
                    num_training_ranks=0,
                    metrics_path=None,
                ),
            )
        else:
            raise CandidateExecutionError(
                "invalid_interface",
                "trainable candidates require implementation_mechanism "
                "'trainable_module' or 'trained_checkpoint'",
            )
    except CandidateExecutionError:
        raise
    except BaseException as exc:
        category = map_training_failure(exc)
        _write_json(
            candidate_dir / "training_failure.json",
            {
                "schema_version": 1,
                "failure_category": category,
                "failure_reason": f"{type(exc).__name__}: {exc}",
            },
        )
        raise CandidateExecutionError(category, f"{type(exc).__name__}: {exc}") from exc

    checkpoint_hash = _hash_file(checkpoint_path)
    training_budget = _training_budget_payload(
        training_experiment_path,
        stage,
    )
    _write_json(
        training_stage_path,
        {
            "schema_version": 1,
            "candidate_id": candidate_id,
            "entrypoint": training_execution.launch_plan.entrypoint,
            "training_command": training_execution.launch_plan.command,
            "training_launcher": training_execution.launch_plan.launcher,
            "distributed_training": training_execution.launch_plan.distributed_training,
            "num_training_ranks": training_execution.launch_plan.num_training_ranks,
            "training_metrics_path": (
                str(training_execution.launch_plan.metrics_path)
                if training_execution.launch_plan.metrics_path is not None
                else None
            ),
            "training_config_snapshot": str(snapshot_path),
            "training_config_hash": training_config_hash,
            "checkpoint_dir": str(checkpoint_dir),
            "selected_checkpoint_path": str(checkpoint_path),
            "selected_checkpoint_hash": checkpoint_hash,
            "training_curve_path": str(training_curve_path),
            "training_budget": training_budget,
            "selected_checkpoint_metric": selected_metric,
            "model_class": model_class,
            "training_evidence_tier": stage_name,
            "training_ranking_eligible": stage.ranking_eligible,
        },
    )
    checkpoint_policy = _CheckpointBackedMLPCandidate(
        checkpoint_path=checkpoint_path,
        experiment_config=experiment_config,
        graph=graph,
        device=device,
    )
    materialized = LoadedCandidate(
        policy=checkpoint_policy,
        metadata={
            **loaded_candidate.metadata,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_hash": checkpoint_hash,
            "training_config_hash": training_config_hash,
            "training_evidence_tier": stage_name,
            "training_ranking_eligible": stage.ranking_eligible,
            "model_class": model_class,
        },
        source_kind=loaded_candidate.source_kind,
        candidate_ref=loaded_candidate.candidate_ref,
    )
    return materialized, TrainableCandidateArtifacts(
        training_config_snapshot=snapshot_path,
        training_config_hash=training_config_hash,
        checkpoint_dir=checkpoint_dir,
        checkpoint_path=checkpoint_path,
        checkpoint_hash=checkpoint_hash,
        training_curve_path=training_curve_path,
        training_stage_path=training_stage_path,
        training_budget=training_budget,
        selected_checkpoint_metric=selected_metric,
        model_class=model_class,
        training_evidence_tier=stage_name,
        training_ranking_eligible=stage.ranking_eligible,
        training_launcher=training_execution.launch_plan.launcher,
        distributed_training=training_execution.launch_plan.distributed_training,
        num_training_ranks=training_execution.launch_plan.num_training_ranks,
        training_metrics_path=training_execution.launch_plan.metrics_path,
    )


def _resolve_training_experiment_path(
    candidate_metadata: CandidateMetadata,
    candidate: str,
) -> Path:
    raw = candidate_metadata.training_experiment_path
    if candidate_metadata.implementation_mechanism == "trained_checkpoint":
        raw = raw or candidate_metadata.training_config_path
    if not raw:
        if candidate_metadata.implementation_mechanism == "trainable_module":
            raise CandidateExecutionError(
                "invalid_interface",
                "trainable_module candidates must declare training_experiment_path",
            )
        return Path("configs/experiments/ts1_experiment.yaml")
    return _resolve_candidate_declared_path(
        raw,
        candidate,
        field_name="training_experiment_path",
    )


def _resolve_checkpoint_metadata_path(
    candidate_metadata: CandidateMetadata,
    candidate: str,
) -> Path:
    if not candidate_metadata.checkpoint_path:
        raise CandidateExecutionError(
            "invalid_interface",
            "trained_checkpoint candidates must declare checkpoint_path",
        )
    path = _resolve_candidate_declared_path(
        candidate_metadata.checkpoint_path,
        candidate,
        field_name="checkpoint_path",
    )
    if not path.is_file():
        raise CandidateExecutionError(
            "unreproducible_artifact",
            f"checkpoint_path is not a readable file: {path}",
        )
    return path


def _resolve_candidate_declared_path(raw: str, candidate: str, *, field_name: str) -> Path:
    path = Path(raw)
    if path.is_absolute() or ".." in path.parts:
        raise CandidateExecutionError(
            "forbidden_side_effect",
            f"{field_name} must be a relative path without traversal",
        )
    candidates: list[Path] = []
    candidate_path = Path(candidate)
    if candidate_path.exists():
        candidates.append(candidate_path.resolve().parent / path)
    candidates.append(_repo_root() / path)
    for item in candidates:
        if item.exists():
            return item.resolve()
    raise CandidateExecutionError(
        "invalid_interface",
        f"{field_name} does not exist: {raw}",
    )


def _training_snapshot_payload(
    candidate_metadata: CandidateMetadata,
    training_experiment_path: Path,
    stage: DiscoveryTrainableStageConfig,
) -> dict[str, Any]:
    experiment_payload = load_experiment(
        training_experiment_path,
        base_dir=_repo_root(),
    ).model_dump(mode="json")
    raw_training_config: dict[str, Any] | None = None
    if candidate_metadata.training_config is not None:
        raw_training_config = candidate_metadata.training_config
    elif candidate_metadata.training_config_path is not None:
        raw_training_config = _load_training_config_payload(
            Path(candidate_metadata.training_config_path),
            str(training_experiment_path),
        )
    return {
        "schema_version": 1,
        "training_experiment_path": str(training_experiment_path),
        "resolved_training_experiment": experiment_payload,
        "candidate_training_config": raw_training_config,
        "stage": stage.model_dump(mode="json"),
    }


def _run_real_training_stage(
    *,
    training_experiment_path: Path,
    checkpoint_dir: Path,
    stage: DiscoveryTrainableStageConfig,
) -> TrainingStageExecution:
    from inventory_lab.run import run_train

    launch_plan = _training_launch_plan(training_experiment_path, checkpoint_dir)
    start = time.perf_counter()
    if launch_plan.distributed_training:
        try:
            completed = subprocess.run(
                launch_plan.command,
                cwd=_repo_root(),
                check=False,
                timeout=stage.max_wall_clock_sec,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"distributed training exceeded stage budget {stage.max_wall_clock_sec:.3f}s"
            ) from exc
        if completed.returncode != 0:
            raise RuntimeError(
                "distributed training command failed with exit code "
                f"{completed.returncode}: {' '.join(launch_plan.command)}"
            )
        if launch_plan.metrics_path is None:
            raise RuntimeError("distributed training did not declare a metrics artifact path")
        curve_payload = _read_training_metrics_payload(launch_plan.metrics_path)
        total_env_steps = int(curve_payload["total_env_steps"])
    else:
        metrics = run_train(training_experiment_path, output_dir=checkpoint_dir)
        curve_payload = _training_curve_payload(metrics)
        total_env_steps = int(metrics.total_env_steps)
        metrics_path = checkpoint_dir / TRAIN_METRICS_FILENAME
        if metrics_path.exists():
            launch_plan = TrainingLaunchPlan(
                command=launch_plan.command,
                entrypoint=launch_plan.entrypoint,
                launcher=launch_plan.launcher,
                distributed_training=launch_plan.distributed_training,
                num_training_ranks=launch_plan.num_training_ranks,
                metrics_path=metrics_path,
            )
    elapsed = time.perf_counter() - start
    if stage.max_wall_clock_sec is not None and elapsed > stage.max_wall_clock_sec:
        raise TimeoutError(
            f"training wall clock {elapsed:.3f}s exceeded stage budget "
            f"{stage.max_wall_clock_sec:.3f}s"
        )
    if total_env_steps < stage.min_total_steps:
        raise TimeoutError(
            f"training produced {total_env_steps} env steps, below "
            f"stage min_total_steps={stage.min_total_steps}"
        )
    return TrainingStageExecution(curve_payload=curve_payload, launch_plan=launch_plan)


def _training_curve_payload(metrics: Any) -> dict[str, Any]:
    return train_metrics_payload(metrics)


def _read_training_metrics_payload(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"training metrics artifact not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    required_fields = {
        "schema_version",
        "total_env_steps",
        "total_updates",
        "wall_time_seconds",
        "throughput_steps_per_sec",
        "early_stopped",
        "update_metrics",
    }
    missing = sorted(required_fields - set(payload))
    if missing:
        raise ValueError(f"training metrics artifact is missing fields: {missing}")
    if payload["schema_version"] != 1:
        raise ValueError(
            f"training metrics artifact has unsupported schema_version={payload['schema_version']}"
        )
    if not isinstance(payload["update_metrics"], list):
        raise ValueError("training metrics artifact update_metrics must be a list")
    return payload


def _training_launch_plan(
    training_experiment_path: Path,
    checkpoint_dir: Path,
) -> TrainingLaunchPlan:
    experiment = load_experiment(training_experiment_path, base_dir=_repo_root())
    command = _training_command(training_experiment_path, checkpoint_dir)
    device = experiment.simulator.device
    if device != "cuda":
        return TrainingLaunchPlan(
            command=command,
            entrypoint="inventory_lab.run.run_train",
            launcher="in_process",
            distributed_training=False,
            num_training_ranks=1,
            metrics_path=None,
        )

    gpu_count = torch.cuda.device_count()
    if gpu_count < 1:
        raise RuntimeError(
            "training experiment requests device='cuda' but no CUDA devices are visible"
        )
    if gpu_count == 1:
        return TrainingLaunchPlan(
            command=command,
            entrypoint="inventory_lab.run.run_train",
            launcher="in_process",
            distributed_training=False,
            num_training_ranks=1,
            metrics_path=None,
        )

    simulator_ref = _training_experiment_simulator_ref(training_experiment_path)
    if "multigpu" not in simulator_ref.name:
        raise RuntimeError(
            "training experiment requests device='cuda' with "
            f"{gpu_count} visible GPUs, but simulator config {simulator_ref} is not "
            "sized for multi-rank execution; use a *_multigpu_*_experiment.yaml "
            "or pin configs/runtime/compute.yaml to cuda:N"
        )
    return TrainingLaunchPlan(
        command=_distributed_training_command(
            training_experiment_path,
            checkpoint_dir,
            num_ranks=gpu_count,
        ),
        entrypoint="torch.distributed.run -m inventory_lab.cli train",
        launcher="torchrun",
        distributed_training=True,
        num_training_ranks=gpu_count,
        metrics_path=checkpoint_dir / TRAIN_METRICS_FILENAME,
    )


def _training_experiment_simulator_ref(training_experiment_path: Path) -> Path:
    raw = yaml.safe_load(training_experiment_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw.get("simulator"):
        raise ValueError(
            f"experiment YAML has no top-level simulator field: {training_experiment_path}"
        )
    return Path(str(raw["simulator"]))


def _distributed_training_command(
    training_experiment_path: Path,
    checkpoint_dir: Path,
    *,
    num_ranks: int,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={num_ranks}",
        "-m",
        "inventory_lab.cli",
        "train",
        str(training_experiment_path),
        "--output-dir",
        str(checkpoint_dir),
    ]


def _select_training_checkpoint(
    *,
    checkpoint_dir: Path,
    training_curve_path: Path,
    selection_metric: str,
) -> tuple[Path, dict[str, Any]]:
    checkpoints = sorted(checkpoint_dir.glob("checkpoint_*.pt"))
    if not checkpoints:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            f"training completed without checkpoint_*.pt under {checkpoint_dir}",
        )
    if selection_metric == "min_eval_mean_cost":
        curve = json.loads(training_curve_path.read_text(encoding="utf-8"))
        metrics = curve.get("update_metrics", [])
        scored = [
            item
            for item in metrics
            if isinstance(item, dict) and "eval_mean_cost" in item and "update" in item
        ]
        if scored:
            best = min(scored, key=lambda item: float(item["eval_mean_cost"]))
            update = int(best["update"])
            expected = checkpoint_dir / f"checkpoint_{update:06d}.pt"
            if expected.exists():
                return expected, {
                    "name": selection_metric,
                    "value": float(best["eval_mean_cost"]),
                    "checkpoint_update": update,
                    "checkpoint_env_steps": int(float(best.get("env_steps", 0.0))),
                }
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "checkpoint_selection_metric min_eval_mean_cost requires matching "
            "eval_mean_cost training metrics and checkpoint files",
        )
    checkpoint = checkpoints[-1]
    return checkpoint, _selected_metric_from_checkpoint(
        checkpoint,
        metric_name="latest_env_steps",
    )


def _selected_metric_from_checkpoint(checkpoint_path: Path, *, metric_name: str) -> dict[str, Any]:
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            f"could not read checkpoint metadata: {type(exc).__name__}: {exc}",
        ) from exc
    return {
        "name": metric_name,
        "value": int(payload.get("env_steps", 0)),
        "checkpoint_update": int(payload.get("update_step", 0)),
        "checkpoint_env_steps": int(payload.get("env_steps", 0)),
    }


def _training_budget_payload(
    training_experiment_path: Path,
    stage: DiscoveryTrainableStageConfig,
) -> dict[str, Any]:
    experiment = load_experiment(training_experiment_path, base_dir=_repo_root())
    runtime = experiment.training.runtime
    return {
        "evidence_tier": stage.evidence_tier,
        "ranking_eligible": stage.ranking_eligible,
        "candidate_context_role": stage.candidate_context_role,
        "gate_name": stage.gate_name,
        "total_steps": experiment.training.training.total_steps,
        "rollout_length": experiment.training.training.rollout_length,
        "num_envs": experiment.simulator.num_envs,
        "episode_horizon": experiment.simulator.episode_horizon,
        "checkpoint_every_updates": (
            runtime.checkpoint_every_updates if runtime is not None else None
        ),
        "eval_every_updates": runtime.eval_every_updates if runtime is not None else None,
        "max_wall_clock_sec": stage.max_wall_clock_sec,
        "min_total_steps": stage.min_total_steps,
    }


def _training_command(training_experiment_path: Path, checkpoint_dir: Path) -> list[str]:
    return [
        "inventory-lab",
        "train",
        str(training_experiment_path),
        "--output-dir",
        str(checkpoint_dir),
    ]


def _load_training_config_payload(path: Path, candidate: str) -> dict[str, Any]:
    if not path.exists():
        raise CandidateExecutionError(
            "invalid_interface",
            f"trainable candidate training_config_path does not exist: {path}",
        )
    candidate_path = Path(candidate)
    if candidate_path.exists():
        try:
            path.resolve().relative_to(candidate_path.resolve().parent)
        except ValueError as exc:
            raise CandidateExecutionError(
                "forbidden_side_effect",
                "trainable candidate training_config_path must stay beside the candidate file",
            ) from exc
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise CandidateExecutionError(
            "invalid_interface",
            f"training config snapshot source must be a YAML mapping: {path}",
        )
    return raw


def map_training_failure(exc: BaseException) -> FailureCategory:
    """Map trainable-candidate failures to documented hard rejection categories."""
    if isinstance(exc, torch.cuda.OutOfMemoryError | MemoryError):
        return "memory_budget_exceeded"
    if isinstance(exc, TimeoutError):
        return "timeout"
    text = f"{type(exc).__name__}: {exc}".lower()
    if "nan" in text or "inf" in text:
        return "nan_or_inf"
    if "out of memory" in text or "oom" in text or "allocator" in text:
        return "memory_budget_exceeded"
    if "timeout" in text or "timed out" in text:
        return "timeout"
    return "simulator_invariant_failed"


def _run_rollout_gate(
    gate: DiscoveryGateConfig,
    experiment_config: ExperimentConfig,
    loaded_candidate: LoadedCandidate,
    candidate_metadata: CandidateMetadata,
    baseline_policy: SSPolicy,
    context: CandidateContext,
    graph: Any,
    obs_config: ObservationConfig,
    run_dir: Path,
    action_decode: _ActionDecodeSettings,
) -> tuple[MonteCarloResult, MonteCarloResult, MonteCarloResult, GateResult, int]:
    gate_start = time.perf_counter()
    peak_start = _reset_peak_memory(context.device)
    with time_limit(gate.budget.timeout_sec):
        if isinstance(loaded_candidate.policy, SSPolicy):
            candidate_policy: Any = loaded_candidate.policy
            candidate_result = run_monte_carlo_evaluation(
                experiment_config,
                policy=candidate_policy,
                graph=graph,
                device=context.device,
                retain_rollout_results=False,
                include_node_sku_records=False,
            )
        else:
            adapter = CandidateRolloutAdapter(
                candidate=loaded_candidate.policy,
                context=context,
                graph=graph,
                artifact_dir=context.artifact_dir,
                obs_config=obs_config,
                representation=candidate_metadata.policy_search_representation,
                action_format=candidate_metadata.action_format,
                action_method=action_decode.method,
                action_scale=action_decode.scale,
                action_round_to_int=action_decode.round_to_int,
            )
            with adapter.runtime_guard():
                adapter.reset_candidate()
                candidate_result = run_monte_carlo_evaluation(
                    experiment_config,
                    policy=adapter,
                    graph=graph,
                    device=context.device,
                    retain_rollout_results=False,
                    include_node_sku_records=False,
                )
            adapter.raise_if_action_invariants_failed()
        baseline_result = run_monte_carlo_evaluation(
            experiment_config,
            policy=baseline_policy,
            graph=graph,
            device=context.device,
            retain_rollout_results=False,
            include_node_sku_records=False,
        )
        trivial_result = run_monte_carlo_evaluation(
            experiment_config,
            policy=NoOrderRolloutPolicy(graph.num_actions),
            graph=graph,
            device=context.device,
            retain_rollout_results=False,
            include_node_sku_records=False,
        )
    peak_memory = _peak_memory_bytes(context.device, peak_start)
    if gate.budget.memory_bytes > 0 and peak_memory > gate.budget.memory_bytes:
        raise CandidateExecutionError(
            "memory_budget_exceeded",
            f"peak memory {peak_memory} exceeded budget {gate.budget.memory_bytes}",
        )
    return (
        candidate_result,
        baseline_result,
        trivial_result,
        GateResult(
            name=gate.name,
            runtime_sec=time.perf_counter() - gate_start,
            peak_memory_bytes=peak_memory,
            status="passed",
            details={
                "kind": _gate_kind(gate),
                "seed_split": gate.seed_split,
                "num_envs": experiment_config.simulator.num_envs,
                "episode_horizon": experiment_config.simulator.episode_horizon,
                "baseline": _baseline_id(experiment_config),
                "trivial_baseline": _trivial_baseline_id(),
            },
        ),
        peak_memory,
    )


def _run_runtime_hot_path_gate(
    gate: DiscoveryGateConfig,
    loaded_candidate: LoadedCandidate,
    candidate_metadata: CandidateMetadata,
    context: CandidateContext,
    graph: Any,
    run_dir: Path,
    action_decode: _ActionDecodeSettings,
    *,
    candidate_source_path: str,
) -> tuple[dict[str, float], GateResult, int]:
    """Measure candidate ``act()`` latency outside simulator rollout semantics."""
    gate_start = time.perf_counter()
    peak_start = _reset_peak_memory(context.device)
    preflight_evidence = _runtime_sync_evidence(
        device=context.device,
        timing_source="not_measured",
        gate=gate,
    )
    if (
        gate.budget.runtime_sync_policy == "cuda_required"
        and not preflight_evidence["cuda_visible"]
    ):
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "runtime_gpu_hot_path requires CUDA-visible execution evidence before "
            "GPU-sensitive claims; current runtime evidence category is "
            f"{preflight_evidence['runtime_category']}",
        )
    observation = torch.zeros(
        context.batch_size,
        context.observation_dim,
        dtype=torch.float32,
        device=context.device,
    )
    with time_limit(gate.budget.timeout_sec):
        if isinstance(loaded_candidate.policy, SSPolicy):
            raise CandidateExecutionError(
                "invalid_interface",
                "runtime hot-path gate expects a direct candidate act() API",
            )
        baseline_policy = NoOrderCandidate()
        baseline_policy.reset(batch_size=context.batch_size, device=context.device)
        _validate_single_act(
            loaded_candidate,
            candidate_metadata,
            observation,
            context,
            graph,
            action_decode,
        )
        candidate_ms, timing_source = _measure_act_latency_ms(
            loaded_candidate.policy,
            observation,
            context,
            context.artifact_dir,
            warmup=gate.budget.act_timing_warmup,
            repeats=gate.budget.act_timing_repeats,
            guard_candidate=True,
        )
        baseline_ms, _ = _measure_act_latency_ms(
            baseline_policy,
            observation,
            context,
            run_dir,
            warmup=gate.budget.act_timing_warmup,
            repeats=gate.budget.act_timing_repeats,
            guard_candidate=False,
        )

    peak_memory = _peak_memory_bytes(context.device, peak_start)
    if gate.budget.memory_bytes > 0 and peak_memory > gate.budget.memory_bytes:
        raise CandidateExecutionError(
            "memory_budget_exceeded",
            f"peak memory {peak_memory} exceeded budget {gate.budget.memory_bytes}",
        )

    ratio = candidate_ms / max(baseline_ms, 1.0e-6)
    runtime_evidence = _runtime_sync_evidence(
        device=context.device,
        timing_source=timing_source,
        gate=gate,
    )
    ratio_budget_exceeded = (
        gate.budget.max_act_time_ratio is not None and ratio > gate.budget.max_act_time_ratio
    )
    details = {
        "kind": _gate_kind(gate),
        "offending_gate_name": gate.name,
        "seed_split": gate.seed_split,
        "num_envs": context.batch_size,
        "observation_dim": context.observation_dim,
        "action_dim": context.action_dim,
        "warmup_calls": gate.budget.act_timing_warmup,
        "measured_calls": gate.budget.act_timing_repeats,
        "timing_source": timing_source,
        "device": str(context.device),
        "candidate_latency_ms": candidate_ms,
        "baseline_latency_ms": baseline_ms,
        "ratio": ratio,
        "budget": gate.budget.max_act_time_ratio,
        "candidate_act_ms": candidate_ms,
        "baseline_no_order_act_ms": baseline_ms,
        "candidate_to_baseline_ratio": ratio,
        "max_act_time_ratio": gate.budget.max_act_time_ratio,
        "act_time_ratio_budget_exceeded": ratio_budget_exceeded,
        "act_time_ratio_enforced": bool(runtime_evidence["gpu_synchronization_evidence"]),
        "act_time_ratio_note": (
            "CPU timing is diagnostic only; a ratio above budget is recorded but not "
            "a hidden_cpu_sync rejection without CUDA synchronization evidence."
            if ratio_budget_exceeded and not runtime_evidence["gpu_synchronization_evidence"]
            else None
        ),
        **runtime_evidence,
    }
    if ratio_budget_exceeded and runtime_evidence["gpu_synchronization_evidence"]:
        details["failure_category"] = "hidden_cpu_sync"
        details["failure_reason"] = _runtime_hot_path_failure_reason(details)
        details["repair_context"] = _runtime_hot_path_repair_context(
            details,
            candidate_source_path=candidate_source_path,
        ).model_dump(mode="json")

    status = "failed" if details.get("failure_category") == "hidden_cpu_sync" else "passed"
    metrics = {
        "candidate_act_ms": candidate_ms,
        "baseline_no_order_act_ms": baseline_ms,
        "candidate_to_baseline_ratio": ratio,
    }
    return (
        metrics,
        GateResult(
            name=gate.name,
            runtime_sec=time.perf_counter() - gate_start,
            peak_memory_bytes=peak_memory,
            status=status,
            details=details,
        ),
        peak_memory,
    )


def _runtime_hot_path_repair_context(
    details: dict[str, Any],
    *,
    candidate_source_path: str,
) -> FailureRepairContext:
    synchronization_evidence = {
        key: details.get(key)
        for key in (
            "runtime_sync_policy",
            "runtime_category",
            "requested_device",
            "cuda_available",
            "cuda_visible",
            "gpu_synchronization_evidence",
            "promotion_claim_gpu_evidence",
        )
        if key in details
    }
    return FailureRepairContext(
        failure_category="hidden_cpu_sync",
        diagnostic_kind="runtime_ratio",
        gate_name=str(details.get("offending_gate_name") or ""),
        gate_kind=str(details.get("kind") or "runtime_gpu_hot_path"),
        candidate_latency_ms=float(details["candidate_latency_ms"]),
        baseline_latency_ms=float(details["baseline_latency_ms"]),
        candidate_to_baseline_ratio=float(details["candidate_to_baseline_ratio"]),
        max_act_time_ratio=float(details["max_act_time_ratio"]),
        timing_source=str(details["timing_source"]),
        device=str(details["device"]),
        runtime_sync_policy=str(details["runtime_sync_policy"]),
        runtime_category=str(details["runtime_category"]),
        gpu_synchronization_evidence=bool(details["gpu_synchronization_evidence"]),
        synchronization_evidence=synchronization_evidence,
        candidate_source_path=candidate_source_path,
        owning_contract="runtime_gpu_hot_path evaluator gate",
    )


def _runtime_hot_path_failure_reason(details: dict[str, Any]) -> str:
    return (
        "candidate act() CUDA timing ratio exceeded configured budget; "
        f"offending_gate_name={details['offending_gate_name']}; "
        f"candidate_latency_ms={details['candidate_latency_ms']:.6f}; "
        f"baseline_latency_ms={details['baseline_latency_ms']:.6f}; "
        f"ratio={details['ratio']:.6f}; "
        f"budget={details['budget']}; "
        f"timing_source={details['timing_source']}; "
        f"device={details['device']}; "
        "gpu_synchronization_evidence="
        f"{details['gpu_synchronization_evidence']}"
    )


def _runtime_sync_evidence(
    *,
    device: str,
    timing_source: str,
    gate: DiscoveryGateConfig,
) -> dict[str, Any]:
    """Classify runtime timing evidence without treating CPU diagnostics as GPU sync proof."""
    timing_device = torch.device(device)
    cuda_available = torch.cuda.is_available()
    cuda_visible = timing_device.type == "cuda" and cuda_available
    gpu_synchronization_evidence = cuda_visible and timing_source == "cuda_event"
    runtime_category = (
        "cuda_runtime_sync_probe" if gpu_synchronization_evidence else "cpu_runtime_diagnostic"
    )
    return {
        "runtime_sync_policy": gate.budget.runtime_sync_policy,
        "runtime_category": runtime_category,
        "requested_device": str(device),
        "cuda_available": cuda_available,
        "cuda_visible": cuda_visible,
        "gpu_synchronization_evidence": gpu_synchronization_evidence,
        "promotion_claim_gpu_evidence": gpu_synchronization_evidence,
    }


def _validate_single_act(
    loaded_candidate: LoadedCandidate,
    candidate_metadata: CandidateMetadata,
    observation: torch.Tensor,
    context: CandidateContext,
    graph: Any,
    action_decode: _ActionDecodeSettings,
) -> None:
    try:
        with candidate_runtime_guard(context.artifact_dir):
            action = loaded_candidate.policy.act(observation, context)
    except CandidateExecutionError:
        raise
    except Exception as exc:
        raise CandidateExecutionError(
            "invalid_interface",
            f"candidate act() failed during hot-path gate: {type(exc).__name__}: {exc}",
        ) from exc
    try:
        decoded_action = decode_candidate_action(
            action,
            graph,
            representation=candidate_metadata.policy_search_representation,
            action_format=candidate_metadata.action_format,
            method=action_decode.method,
            scale=action_decode.scale,
            round_to_int=action_decode.round_to_int,
        )
        validate_decoded_action(
            decoded_action,
            batch_size=context.batch_size,
            action_dim=context.action_dim,
            device=torch.device(context.device),
        )
    except ValueError as exc:
        category: FailureCategory = (
            "nan_or_inf" if "NaN/Inf" in str(exc) else "shape_or_device_mismatch"
        )
        raise CandidateExecutionError(category, str(exc)) from exc


def _measure_act_latency_ms(
    policy: Any,
    observation: torch.Tensor,
    context: CandidateContext,
    artifact_dir: Path,
    *,
    warmup: int,
    repeats: int,
    guard_candidate: bool,
) -> tuple[float, str]:
    timing_device = torch.device(context.device)

    def call_policy() -> None:
        policy.act(observation, context)

    guard = candidate_runtime_guard(artifact_dir) if guard_candidate else contextlib.nullcontext()
    with guard:
        for _ in range(warmup):
            call_policy()
        if timing_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(timing_device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                call_policy()
            end.record()
            torch.cuda.synchronize(timing_device)
            return float(start.elapsed_time(end) / repeats), "cuda_event"

        start_time = time.perf_counter()
        for _ in range(repeats):
            call_policy()
        return ((time.perf_counter() - start_time) * 1000.0 / repeats), "perf_counter"


def _smoke_candidate_interface(
    loaded: LoadedCandidate,
    context: CandidateContext,
    candidate_metadata: CandidateMetadata,
    graph: Any,
    action_decode: _ActionDecodeSettings,
) -> None:
    if isinstance(loaded.policy, SSPolicy):
        return
    try:
        with candidate_runtime_guard(context.artifact_dir):
            loaded.policy.reset(batch_size=context.batch_size, device=context.device)
    except CandidateExecutionError:
        raise
    except Exception as exc:
        raise CandidateExecutionError(
            "invalid_interface",
            f"candidate smoke reset() failed: {type(exc).__name__}: {exc}",
        ) from exc
    obs = torch.zeros(
        context.batch_size,
        context.observation_dim,
        dtype=torch.float32,
        device=context.device,
    )
    try:
        with candidate_runtime_guard(context.artifact_dir):
            action = loaded.policy.act(obs, context)
    except CandidateExecutionError:
        raise
    except Exception as exc:
        raise CandidateExecutionError(
            "invalid_interface",
            f"candidate smoke act() failed: {type(exc).__name__}: {exc}",
        ) from exc
    if not isinstance(action, torch.Tensor):
        raise CandidateExecutionError(
            "invalid_interface", f"candidate act() returned {type(action).__name__}, not Tensor"
        )
    try:
        decoded_action = decode_candidate_action(
            action,
            graph,
            representation=candidate_metadata.policy_search_representation,
            action_format=candidate_metadata.action_format,
            method=action_decode.method,
            scale=action_decode.scale,
            round_to_int=action_decode.round_to_int,
        )
        validate_decoded_action(
            decoded_action,
            batch_size=context.batch_size,
            action_dim=context.action_dim,
            device=torch.device(context.device),
        )
    except ValueError as exc:
        category: FailureCategory = (
            "nan_or_inf" if "NaN/Inf" in str(exc) else "shape_or_device_mismatch"
        )
        raise CandidateExecutionError(category, str(exc)) from exc


def _score_metrics(result: MonteCarloResult) -> dict[str, float]:
    total = result.summary.get("total_cost", {})
    fill = result.summary.get("fill_rate", {})
    service = result.summary.get("service_level", {})
    lost_sales = result.summary.get("lost_sales", {})
    turns = result.summary.get("inventory_turns", {})
    working_capital = result.summary.get("working_capital_proxy", {})
    var = result.summary.get("var_95", {})
    cvar = result.summary.get("cvar_95", {})
    std_total_cost = float(total.get("std", 0.0))
    return {
        "mean_total_cost": float(total.get("mean", math.nan)),
        "std_total_cost": std_total_cost,
        "variance_total_cost": std_total_cost * std_total_cost,
        "fill_rate": float(fill.get("mean", math.nan)),
        "service_level": float(service.get("mean", math.nan)),
        "lost_sales": float(lost_sales.get("mean", math.nan)),
        "inventory_turns": float(turns.get("mean", math.nan)),
        "working_capital": float(working_capital.get("mean", math.nan)),
        "var_95": float(var.get("value", math.nan)),
        "cvar_95": float(cvar.get("value", math.nan)),
    }


def _baseline_comparison(
    candidate_result: MonteCarloResult,
    baseline_result: MonteCarloResult,
    *,
    baseline_id: str,
    common_random_numbers: bool,
) -> BaselineComparison:
    candidate_cost = _score_metrics(candidate_result)["mean_total_cost"]
    baseline_cost = _score_metrics(baseline_result)["mean_total_cost"]
    delta = candidate_cost - baseline_cost
    percent = 0.0 if baseline_cost == 0 else (delta / baseline_cost) * 100.0
    return BaselineComparison(
        baseline_id=baseline_id,
        delta_mean_total_cost=delta,
        percent_delta_mean_total_cost=percent,
        common_random_numbers=common_random_numbers,
    )


def _trivial_baseline_id() -> str:
    return "trivial_no_order"


def _write_evaluation_diagnosis(
    *,
    run_dir: Path,
    score: DiscoveryScore,
    gate: DiscoveryGateConfig,
    gate_execution_mode: GateExecutionMode,
) -> Path:
    repair_context = _score_repair_context(score)
    comparisons = [comparison.model_dump(mode="json") for comparison in score.baseline_comparisons]
    configured = [
        comparison
        for comparison in comparisons
        if not _is_trivial_baseline_id(str(comparison["baseline_id"]))
    ]
    trivial = [
        comparison
        for comparison in comparisons
        if _is_trivial_baseline_id(str(comparison["baseline_id"]))
    ]
    gate_statuses = [
        {
            "name": gate_result.name,
            "status": gate_result.status,
            "failure_category": gate_result.details.get("failure_category"),
        }
        for gate_result in score.gates
    ]
    payload = {
        "schema_version": 1,
        "candidate_id": score.candidate_id,
        "gate_name": gate.name,
        "gate_kind": _gate_kind(gate),
        "gate_execution_mode": gate_execution_mode,
        "status": score.status,
        "seed_split": score.seed_split,
        "scenario": score.scenario,
        "primary_metric": score.primary_metric,
        "primary_metric_value": score.metrics.get(score.primary_metric),
        "gate_statuses": gate_statuses,
        "failure_category": score.failure_category,
        "failure_reason": score.failure_reason,
        "pass_evidence": {
            "score_passed": score.status == "passed",
            "all_executed_gates_passed": all(
                gate_result.status == "passed" for gate_result in score.gates
            ),
            "mean_total_cost_present": score.primary_metric in score.metrics,
        },
        "baseline_anchor": {
            "configured_baseline_ids": [
                str(comparison["baseline_id"]) for comparison in configured
            ],
            "trivial_policy_baseline_ids": [
                str(comparison["baseline_id"]) for comparison in trivial
            ],
            "has_configured_baseline": bool(configured),
            "has_trivial_policy_baseline": bool(trivial),
        },
        "repair_route": _evaluation_repair_route(score, has_trivial_baseline=bool(trivial)),
        "repair_context": repair_context,
        "simulator_semantics_changed": False,
        "final_metric_preserved": score.primary_metric == "mean_total_cost",
    }
    path = run_dir / "evaluation_diagnosis.json"
    _write_json(path, payload)
    return path


def _score_repair_context(score: DiscoveryScore) -> dict[str, Any] | None:
    for gate_result in reversed(score.gates):
        repair_context = gate_result.details.get("repair_context")
        if isinstance(repair_context, dict):
            return repair_context
    if score.failure_category == "unreproducible_artifact":
        return FailureRepairContext(
            failure_category="unreproducible_artifact",
            diagnostic_kind="artifact_contract",
            owning_contract="discovery evaluator artifact contract",
            artifact_contract={
                "failure_reason_summary": score.failure_reason,
                "artifact_keys": sorted(score.artifacts),
            },
        ).model_dump(mode="json")
    return None


def _evaluation_repair_route(
    score: DiscoveryScore,
    *,
    has_trivial_baseline: bool,
) -> str:
    if score.status == "failed":
        return "repair_before_simulation" if score.failure_category else "record_failure"
    if not has_trivial_baseline and score.baseline_comparisons:
        return "add_trivial_baseline_comparison"
    if any(comparison.delta_mean_total_cost < 0 for comparison in score.baseline_comparisons):
        return "analyze_for_ablation_replication_or_promotion"
    return "retain_negative_evidence"


def _is_trivial_baseline_id(baseline_id: str) -> bool:
    normalized = baseline_id.lower()
    return "trivial" in normalized or "no_order" in normalized or "no-order" in normalized


def _write_selected_gate_artifact(
    *,
    run_dir: Path,
    score: DiscoveryScore,
    record: CandidateRecord,
    gate: DiscoveryGateConfig,
    score_path: Path,
    record_path: Path,
    discovery_config: DiscoveryConfig,
) -> Path:
    artifact_paths = {
        **score.artifacts,
        "score": str(score_path),
        "candidate_record": str(record_path),
    }
    gate_result = build_evaluation_gate_result(
        score=score,
        candidate_record=record,
        gate=gate,
        scoring=discovery_config.scoring,
        artifact_paths=artifact_paths,
    )
    return write_evaluation_gate_result(run_dir, gate_result)


def _write_evaluation_manifest(
    *,
    run_dir: Path,
    discovery_config_path: Path,
    discovery_config: DiscoveryConfig,
    candidate_ref: str,
    score: DiscoveryScore,
    record: CandidateRecord,
    gate: DiscoveryGateConfig,
    score_path: Path,
    record_path: Path,
    gate_execution_mode: GateExecutionMode,
) -> Path:
    seed_bundle = load_seed_bundle(_seed_bundle_path(discovery_config, gate.seed_split))
    artifact_paths = {
        **record.artifact_paths,
        **score.artifacts,
        "score": str(score_path),
        "candidate_record": str(record_path),
    }
    rerun_argv = [
        "uv",
        "run",
        "inventory-lab",
        "discover-evaluate",
        str(discovery_config_path),
        "--candidate",
        candidate_ref,
        "--gate",
        gate.name,
        "--output",
        str(run_dir),
    ]
    if gate_execution_mode == "single_gate":
        rerun_argv.append("--single-gate")
    payload = {
        "schema_version": 1,
        "artifact_type": "discovery_evaluation_manifest",
        "scope": "discover-evaluate",
        "candidate_id": score.candidate_id,
        "candidate": {
            "ref": candidate_ref,
            "family": record.family,
            "representation": record.representation,
            "policy_search_representation": record.policy_search_representation,
            "lineage": record.lineage.model_dump(mode="json"),
            "hashes": record.hashes.model_dump(mode="json"),
            "prompt_summary": record.prompt_summary,
            "artifact_paths": record.artifact_paths,
        },
        "gate": {
            "name": gate.name,
            "kind": _gate_kind(gate),
            "execution_mode": gate_execution_mode,
            "seed_split": gate.seed_split,
            "target": gate_target(discovery_config, gate),
            "action_shape": gate_action_shape(discovery_config, gate),
            "budget": gate.budget.model_dump(mode="json"),
        },
        "status": {
            "score_status": score.status,
            "primary_metric": score.primary_metric,
            "primary_metric_value": score.metrics.get(score.primary_metric),
            "failure_category": score.failure_category,
            "failure_reason": score.failure_reason,
        },
        "metrics": score.metrics,
        "baseline_comparisons": [
            comparison.model_dump(mode="json") for comparison in score.baseline_comparisons
        ],
        "runtime": {
            "runtime_sec": score.runtime_sec,
            "peak_memory_bytes": score.peak_memory_bytes,
        },
        "hardware": score.hardware,
        "seeds": {
            "selected_gate_bundle": seed_bundle_summary(seed_bundle),
            "splits": seed_split_summaries(discovery_config),
        },
        "configs": {
            "discovery_config_path": str(discovery_config_path),
            "resolved_discovery_config": artifact_paths.get("resolved_discovery_config"),
            "resolved_experiment_config": artifact_paths.get("resolved_experiment_config"),
            "gate_catalog": artifact_paths.get("discovery_gate_catalog"),
            "resolved_config_hash": record.hashes.resolved_config,
        },
        "artifacts": artifact_paths,
        "prompts_traces_reports": _prompt_trace_report_artifacts(artifact_paths),
        "rerun": {
            "argv": rerun_argv,
            "requires_repo_checkout": True,
            "requires_hidden_seed_config_for_promotion_gates": gate.seed_split == "promotion",
        },
        "validation_commands": [
            "uv run python -m pytest tests/performance/test_ts1_structure.py "
            "tests/performance/test_ts2_structure.py tests/performance/test_rollout.py",
            'uv run python -m pytest -m "not gpu and not slow"',
            "uv run python -m ruff check src/ tests/",
        ],
        "governance_contract": {
            "simulator_semantics_changed": False,
            "primary_metric_preserved": score.primary_metric == "mean_total_cost",
            "hidden_promotion_seed_ids_visible": False,
            "ts1_first_ranking_target": True,
            "ts2_finalist_stress_gate": any(
                _gate_kind(candidate_gate) == "ts2_scaled_ranking"
                for candidate_gate in discovery_config.gates
            ),
            "multi_node_candidate_training_requires_explicit_approval": True,
        },
        "gpu_hot_path_contract": {
            "candidate_facing_gate": any(
                gate_result.name == gate.name
                and gate_result.details.get("kind") == "runtime_gpu_hot_path"
                for gate_result in score.gates
            ),
            "timing_artifact": artifact_paths.get("runtime_hot_path_gate"),
            "rollout_artifact_keys": [
                key
                for key in (
                    "candidate_summary",
                    "baseline_summary",
                    "trivial_no_order_summary",
                )
                if key in artifact_paths
            ],
            "hidden_cpu_sync_failure_category": "hidden_cpu_sync",
        },
        "manifest_hash": "pending",
    }
    payload["manifest_hash"] = stable_repro_hash(
        {key: value for key, value in payload.items() if key != "manifest_hash"}
    )
    _assert_manifest_has_no_hidden_seed_leaks(discovery_config, payload, "manifest.json")
    path = run_dir / "manifest.json"
    _write_json(path, payload)
    return path


def _prompt_trace_report_artifacts(artifact_paths: dict[str, str]) -> dict[str, str]:
    keywords = (
        "prompt",
        "task_packet",
        "trace",
        "review",
        "analysis",
        "report",
        "selector",
        "combination",
    )
    return {
        key: value
        for key, value in artifact_paths.items()
        if any(keyword in key for keyword in keywords)
    }


def _assert_manifest_has_no_hidden_seed_leaks(
    discovery_config: DiscoveryConfig,
    payload: dict[str, Any],
    artifact_name: str,
) -> None:
    promotion = load_seed_bundle(discovery_config.seeds.promotion)
    leaked = find_seed_id_leaks(payload, promotion.seed_ids)
    if leaked:
        raise RuntimeError(f"{artifact_name} would leak hidden promotion seed IDs: {leaked}")


def _write_success_artifacts(
    run_dir: Path,
    discovery_config: DiscoveryConfig,
    experiment_config: ExperimentConfig,
    seed_bundle: DiscoverySeedBundleConfig,
    candidate_result: MonteCarloResult,
    baseline_result: MonteCarloResult,
    trivial_result: MonteCarloResult,
    record: CandidateRecord,
    gate: DiscoveryGateConfig,
) -> dict[str, str]:
    discovery_path = run_dir / "resolved_discovery_config.json"
    experiment_path = run_dir / "resolved_experiment_config.json"
    candidate_summary_path = run_dir / "candidate_summary.json"
    baseline_summary_path = run_dir / "baseline_summary.json"
    trivial_summary_path = run_dir / "trivial_no_order_summary.json"
    readiness_path = run_dir / "ts1_readiness.json"
    gate_catalog_path = run_dir / "discovery_gate_catalog.json"
    _write_json(discovery_path, discovery_config.model_dump(mode="json"))
    _write_json(
        experiment_path,
        _resolved_experiment_artifact_payload(experiment_config, seed_bundle),
    )
    _write_json(candidate_summary_path, candidate_result.summary)
    _write_json(baseline_summary_path, baseline_result.summary)
    _write_json(trivial_summary_path, trivial_result.summary)
    _write_json(readiness_path, _ts1_readiness(discovery_config, gate))
    _write_json(gate_catalog_path, build_gate_catalog(discovery_config))
    paths = {
        "resolved_discovery_config": str(discovery_path),
        "resolved_experiment_config": str(experiment_path),
        "candidate_summary": str(candidate_summary_path),
        "baseline_summary": str(baseline_summary_path),
        "trivial_no_order_summary": str(trivial_summary_path),
        "ts1_readiness": str(readiness_path),
        "discovery_gate_catalog": str(gate_catalog_path),
    }
    record.artifact_paths.update(paths)
    return {**record.artifact_paths, "seed_bundle": seed_bundle.name}


def _write_runtime_gate_artifacts(
    run_dir: Path,
    discovery_config: DiscoveryConfig,
    experiment_config: ExperimentConfig,
    seed_bundle: DiscoverySeedBundleConfig,
    record: CandidateRecord,
    gate_result: GateResult,
    metrics: dict[str, float],
    gate: DiscoveryGateConfig,
) -> dict[str, str]:
    discovery_path = run_dir / "resolved_discovery_config.json"
    experiment_path = run_dir / "resolved_experiment_config.json"
    timing_path = run_dir / "runtime_hot_path_gate.json"
    readiness_path = run_dir / "ts1_readiness.json"
    gate_catalog_path = run_dir / "discovery_gate_catalog.json"
    _write_json(discovery_path, discovery_config.model_dump(mode="json"))
    _write_json(
        experiment_path,
        _resolved_experiment_artifact_payload(experiment_config, seed_bundle),
    )
    _write_json(
        timing_path,
        {
            "schema_version": 1,
            "gate": gate_result.model_dump(mode="json"),
            "metrics": metrics,
            "seed_split": seed_bundle.split,
            "seed_bundle": seed_bundle.name,
        },
    )
    _write_json(readiness_path, _ts1_readiness(discovery_config, gate))
    _write_json(gate_catalog_path, build_gate_catalog(discovery_config))
    paths = {
        "resolved_discovery_config": str(discovery_path),
        "resolved_experiment_config": str(experiment_path),
        "runtime_hot_path_gate": str(timing_path),
        "ts1_readiness": str(readiness_path),
        "discovery_gate_catalog": str(gate_catalog_path),
    }
    record.artifact_paths.update(paths)
    return {**record.artifact_paths, "seed_bundle": seed_bundle.name}


def _resolved_experiment_artifact_payload(
    experiment_config: ExperimentConfig,
    seed_bundle: DiscoverySeedBundleConfig,
) -> dict[str, Any]:
    payload = experiment_config.model_dump(mode="json")
    if seed_bundle.candidate_visible:
        return payload

    evaluation = dict(payload["evaluation"])
    evaluation["seeds"] = "<hidden>"
    payload["evaluation"] = evaluation
    leaked = find_seed_id_leaks(payload, seed_bundle.seed_ids)
    if leaked:
        raise RuntimeError(f"resolved_experiment_config.json would leak hidden seeds: {leaked}")
    return payload


def _failure_score(
    *,
    candidate_id: str,
    discovery_config: DiscoveryConfig,
    selected_gate: DiscoveryGateConfig,
    failure_category: FailureCategory,
    failure_reason: str,
    runtime_sec: float,
    gates: list[GateResult],
    run_dir: Path,
    score_path: Path,
    record: CandidateRecord,
    device: str,
) -> DiscoveryScore:
    record_path = run_dir / "candidate_record.json"
    failure_artifacts = _write_failure_artifacts(run_dir, discovery_config, selected_gate, record)
    training_failure_path = run_dir / candidate_id / "training_failure.json"
    if training_failure_path.exists():
        failure_artifacts["training_failure"] = str(training_failure_path)
        record.artifact_paths["training_failure"] = str(training_failure_path)
    return DiscoveryScore(
        candidate_id=candidate_id,
        status="failed",
        metrics={},
        baseline_comparisons=[],
        seed_split=selected_gate.seed_split,
        scenario=_gate_scenario(discovery_config, selected_gate),
        failure_category=failure_category,
        failure_reason=failure_reason,
        runtime_sec=runtime_sec,
        peak_memory_bytes=0,
        gates=gates,
        hardware=_hardware_metadata(device),
        artifacts={
            "score": str(score_path),
            "candidate_record": str(record_path),
            **failure_artifacts,
            **record.artifact_paths,
        },
    )


def _write_failure_artifacts(
    run_dir: Path,
    discovery_config: DiscoveryConfig,
    selected_gate: DiscoveryGateConfig,
    record: CandidateRecord,
) -> dict[str, str]:
    discovery_path = run_dir / "resolved_discovery_config.json"
    readiness_path = run_dir / "ts1_readiness.json"
    gate_catalog_path = run_dir / "discovery_gate_catalog.json"
    _write_json(discovery_path, discovery_config.model_dump(mode="json"))
    _write_json(readiness_path, _ts1_readiness(discovery_config, selected_gate))
    _write_json(gate_catalog_path, build_gate_catalog(discovery_config))
    paths = {
        "resolved_discovery_config": str(discovery_path),
        "ts1_readiness": str(readiness_path),
        "discovery_gate_catalog": str(gate_catalog_path),
    }
    try:
        seed_path = _seed_bundle_path(discovery_config, selected_gate.seed_split)
        seed_bundle = load_seed_bundle(seed_path)
        experiment_config = _build_gate_experiment_config(
            discovery_config,
            selected_gate,
            seed_bundle,
        )
        experiment_path = run_dir / "resolved_experiment_config.json"
        _write_json(
            experiment_path,
            _resolved_experiment_artifact_payload(experiment_config, seed_bundle),
        )
        paths["resolved_experiment_config"] = str(experiment_path)
    except Exception as exc:  # pragma: no cover - preserve original candidate failure
        error_path = run_dir / "resolved_experiment_config_error.json"
        _write_json(
            error_path,
            {
                "schema_version": 1,
                "error": f"{type(exc).__name__}: {exc}",
                "gate": selected_gate.name,
            },
        )
        paths["resolved_experiment_config_error"] = str(error_path)
    record.artifact_paths.update(paths)
    return paths


def _build_candidate_record(
    *,
    candidate_id: str,
    candidate: str,
    loaded_candidate: LoadedCandidate,
    candidate_metadata: CandidateMetadata,
    selected_gate: DiscoveryGateConfig,
    resolved_config_hash: str,
    prompt_summary: str,
    candidate_snapshot: Path | None,
    score_path: Path,
    run_dir: Path,
    trainable_artifacts: TrainableCandidateArtifacts | None,
) -> CandidateRecord:
    metadata = loaded_candidate.metadata
    candidate_config_hash = _hash_json(metadata)
    paths = {"score": str(score_path)}
    if candidate_snapshot is not None:
        paths["candidate_snapshot"] = str(candidate_snapshot)
    training_config_snapshot: str | None = None
    checkpoint_path: str | None = None
    training_config_hash: str | None = None
    training_evidence_tier: str | None = None
    training_ranking_eligible: bool | None = None
    training_budget: dict[str, Any] | None = None
    selected_checkpoint_metric: dict[str, Any] | None = None
    checkpoint_hash: str | None = None
    training_launcher: str | None = None
    distributed_training: bool | None = None
    num_training_ranks: int | None = None
    training_metrics_path: str | None = None
    model_class: str | None = None
    if trainable_artifacts is not None:
        training_config_snapshot = str(trainable_artifacts.training_config_snapshot)
        checkpoint_path = str(trainable_artifacts.checkpoint_path)
        training_config_hash = trainable_artifacts.training_config_hash
        training_evidence_tier = trainable_artifacts.training_evidence_tier
        training_ranking_eligible = trainable_artifacts.training_ranking_eligible
        training_budget = trainable_artifacts.training_budget
        selected_checkpoint_metric = trainable_artifacts.selected_checkpoint_metric
        checkpoint_hash = trainable_artifacts.checkpoint_hash
        training_launcher = trainable_artifacts.training_launcher
        distributed_training = trainable_artifacts.distributed_training
        num_training_ranks = trainable_artifacts.num_training_ranks
        training_metrics_path = (
            str(trainable_artifacts.training_metrics_path)
            if trainable_artifacts.training_metrics_path is not None
            else None
        )
        model_class = trainable_artifacts.model_class
        paths["training_config_snapshot"] = training_config_snapshot
        paths["training_curve"] = str(trainable_artifacts.training_curve_path)
        paths["training_stage"] = str(trainable_artifacts.training_stage_path)
        paths["checkpoint_path"] = checkpoint_path
        if training_metrics_path is not None:
            paths["training_metrics"] = training_metrics_path
        paths["evaluation_score_path"] = str(score_path)
    return CandidateRecord(
        candidate_id=candidate_id,
        family=candidate_metadata.family,
        representation=candidate_metadata.representation,
        policy_search_representation=candidate_metadata.policy_search_representation,
        action_format=candidate_metadata.action_format,
        implementation_mechanism=candidate_metadata.implementation_mechanism,
        hypothesis=candidate_metadata.hypothesis,
        lineage=CandidateLineage(
            **(metadata.get("lineage") if isinstance(metadata.get("lineage"), dict) else {})
        ),
        hashes=CandidateHashes(
            candidate_code=_candidate_code_hash(candidate),
            candidate_config=candidate_config_hash,
            resolved_config=resolved_config_hash,
        ),
        mdp_declaration=candidate_metadata.mdp_declaration.model_dump(mode="json"),
        allowed_imports=candidate_metadata.allowed_imports,
        mutation_scope=candidate_metadata.mutation_scope,
        budgets=CandidateBudgets(
            timeout_sec=candidate_metadata.budgets.timeout_sec,
            memory_bytes=candidate_metadata.budgets.memory_bytes,
            device=candidate_metadata.budgets.device or selected_gate.budget.device,
        ),
        expected_device=candidate_metadata.device,
        model_class=model_class,
        training_config_snapshot=training_config_snapshot,
        training_config_hash=training_config_hash,
        training_evidence_tier=training_evidence_tier,
        training_ranking_eligible=training_ranking_eligible,
        training_budget=training_budget,
        selected_checkpoint_metric=selected_checkpoint_metric,
        checkpoint_path=checkpoint_path,
        checkpoint_hash=checkpoint_hash,
        training_launcher=training_launcher,
        distributed_training=distributed_training,
        num_training_ranks=num_training_ranks,
        training_metrics_path=training_metrics_path,
        evaluation_score_path=str(score_path) if trainable_artifacts is not None else None,
        implementation_provenance=candidate_metadata.implementation_provenance,
        idea_ids=list(_metadata_extra(candidate_metadata, "idea_ids", [])),
        selector_decision_id=_metadata_extra(candidate_metadata, "selector_decision_id", None),
        combination_plan_id=_metadata_extra(candidate_metadata, "combination_plan_id", None),
        ablation_arm_id=_metadata_extra(candidate_metadata, "ablation_arm_id", None),
        prompt_summary=prompt_summary,
        artifact_paths={**paths, "run_dir": str(run_dir)},
    )


def _build_metadata_failure_candidate_record(
    *,
    candidate_id: str,
    candidate: str,
    candidate_metadata: CandidateMetadata,
    discovery_config: DiscoveryConfig,
    selected_gate: DiscoveryGateConfig,
    run_dir: Path,
    candidate_snapshot: Path | None,
    score_path: Path,
) -> CandidateRecord:
    paths = {"score": str(score_path), "run_dir": str(run_dir)}
    if candidate_snapshot is not None:
        paths["candidate_snapshot"] = str(candidate_snapshot)

    training_config_snapshot: str | None = None
    training_config_hash: str | None = None
    training_evidence_tier: str | None = None
    training_ranking_eligible: bool | None = None
    training_budget: dict[str, Any] | None = None
    model_class: str | None = None
    evaluation_score_path: str | None = None
    if candidate_metadata.family == "trainable_policy":
        model_class = candidate_metadata.model_class
        evaluation_score_path = str(score_path)
        stage_name = (
            candidate_metadata.training_evidence_tier or discovery_config.trainable.default_stage
        )
        stage = discovery_config.trainable.stages.get(stage_name)
        if stage is not None:
            training_evidence_tier = stage_name
            training_ranking_eligible = stage.ranking_eligible
            try:
                training_experiment_path = _resolve_training_experiment_path(
                    candidate_metadata,
                    candidate,
                )
                training_budget = _training_budget_payload(training_experiment_path, stage)
            except CandidateExecutionError:
                training_budget = {
                    "evidence_tier": stage.evidence_tier,
                    "ranking_eligible": stage.ranking_eligible,
                    "candidate_context_role": stage.candidate_context_role,
                    "gate_name": stage.gate_name,
                    "max_wall_clock_sec": stage.max_wall_clock_sec,
                    "min_total_steps": stage.min_total_steps,
                }
        candidate_dir = run_dir / candidate_id
        snapshot_path = candidate_dir / "training_config_snapshot.json"
        if snapshot_path.exists():
            training_config_snapshot = str(snapshot_path)
            training_config_hash = _hash_file(snapshot_path)
            paths["training_config_snapshot"] = str(snapshot_path)
        failure_path = candidate_dir / "training_failure.json"
        if failure_path.exists():
            paths["training_failure"] = str(failure_path)

    lineage_raw = _metadata_extra(candidate_metadata, "lineage", {})
    lineage = lineage_raw if isinstance(lineage_raw, dict) else {}
    idea_ids_raw = _metadata_extra(candidate_metadata, "idea_ids", [])
    idea_ids = [str(item) for item in idea_ids_raw if isinstance(item, str)]
    return CandidateRecord(
        candidate_id=candidate_id,
        family=candidate_metadata.family,
        representation=candidate_metadata.representation,
        policy_search_representation=candidate_metadata.policy_search_representation,
        action_format=candidate_metadata.action_format,
        implementation_mechanism=candidate_metadata.implementation_mechanism,
        hypothesis=candidate_metadata.hypothesis,
        lineage=CandidateLineage(**lineage),
        hashes=CandidateHashes(
            candidate_code=_candidate_code_hash(candidate),
            candidate_config=_hash_json(candidate_metadata.model_dump(mode="json")),
            resolved_config=_hash_json(discovery_config.model_dump(mode="json")),
        ),
        mdp_declaration=candidate_metadata.mdp_declaration.model_dump(mode="json"),
        allowed_imports=candidate_metadata.allowed_imports,
        mutation_scope=candidate_metadata.mutation_scope,
        budgets=CandidateBudgets(
            timeout_sec=candidate_metadata.budgets.timeout_sec,
            memory_bytes=candidate_metadata.budgets.memory_bytes,
            device=candidate_metadata.budgets.device or selected_gate.budget.device,
        ),
        expected_device=candidate_metadata.device,
        model_class=model_class,
        training_config_snapshot=training_config_snapshot,
        training_config_hash=training_config_hash,
        training_evidence_tier=training_evidence_tier,
        training_ranking_eligible=training_ranking_eligible,
        training_budget=training_budget,
        evaluation_score_path=evaluation_score_path,
        implementation_provenance=candidate_metadata.implementation_provenance,
        idea_ids=idea_ids,
        selector_decision_id=_metadata_extra(candidate_metadata, "selector_decision_id", None),
        combination_plan_id=_metadata_extra(candidate_metadata, "combination_plan_id", None),
        ablation_arm_id=_metadata_extra(candidate_metadata, "ablation_arm_id", None),
        prompt_summary=_candidate_visible_prompt_summary(
            discovery_config,
            None,
            gate=selected_gate,
        ),
        artifact_paths=paths,
    )


def _build_failure_candidate_record(
    candidate_id: str,
    candidate: str,
    discovery_config: DiscoveryConfig,
    selected_gate: DiscoveryGateConfig,
    run_dir: Path,
    candidate_snapshot: Path | None,
    score_path: Path,
) -> CandidateRecord:
    paths = {"score": str(score_path), "run_dir": str(run_dir)}
    if candidate_snapshot is not None:
        paths["candidate_snapshot"] = str(candidate_snapshot)
    return CandidateRecord(
        candidate_id=candidate_id,
        family=discovery_config.candidate.family,
        representation="unknown",
        hypothesis="candidate failed before metadata load",
        hashes=CandidateHashes(
            candidate_code=_candidate_code_hash(candidate),
            candidate_config=_hash_json({}),
            resolved_config=_hash_json(discovery_config.model_dump(mode="json")),
        ),
        mdp_declaration=_default_mdp_declaration(),
        allowed_imports=discovery_config.candidate.allowed_imports,
        mutation_scope=discovery_config.candidate.mutation_scope,
        budgets=CandidateBudgets(
            timeout_sec=selected_gate.budget.timeout_sec,
            memory_bytes=selected_gate.budget.memory_bytes,
            device=selected_gate.budget.device,
        ),
        expected_device=selected_gate.budget.device,
        prompt_summary=_candidate_visible_prompt_summary(
            discovery_config,
            None,
            gate=selected_gate,
        ),
        artifact_paths=paths,
    )


def _default_mdp_declaration() -> dict[str, Any]:
    return {
        "state_variables": {"reads": ["observation"], "changes": []},
        "decision_variables": {
            "emits": "(B, |F|) nonnegative shipment quantities over eligible edge-SKU pairs",
            "changes": [],
        },
        "exogenous_information": {"reads": [], "changes": []},
        "transition_function": {"reads": "simulator outputs only", "changes": []},
        "objective_function": {
            "training_proxy": None,
            "final_metric": "mean_total_cost",
            "changes": [],
        },
    }


def _candidate_visible_prompt_summary(
    config: DiscoveryConfig,
    seed_bundle: DiscoverySeedBundleConfig | None,
    *,
    gate: DiscoveryGateConfig | None = None,
) -> str:
    if seed_bundle is None:
        bundle_text = "no bundle"
    elif seed_bundle.candidate_visible:
        bundle_text = f"{seed_bundle.split} bundle {seed_bundle.name}"
    else:
        bundle_text = f"{seed_bundle.split} bundle <hidden>"
    target = (
        gate_target(config, gate)
        if gate is not None
        else {
            "scenario": config.target.scenario,
            "experiment": str(config.target.experiment),
        }
    )
    action_shape = (
        gate_action_shape(config, gate) if gate is not None else config.candidate.action_shape
    )
    gate_text = f"; gate {gate.name}" if gate is not None else ""
    return (
        f"Scenario {target['scenario']}{gate_text}; primary metric mean_total_cost; "
        f"candidate action shape {action_shape}; using {bundle_text}. "
        "Promotion seed IDs and hidden stress scenarios are withheld."
    )


def _assert_promotion_seeds_hidden(config: DiscoveryConfig, prompt_summary: str) -> None:
    assert_candidate_visible_text_has_no_hidden_seeds(config, prompt_summary)


def _assert_metrics_finite(metrics: dict[str, float]) -> None:
    bad = [key for key, value in metrics.items() if not math.isfinite(value)]
    if bad:
        raise CandidateExecutionError("nan_or_inf", f"non-finite score metrics: {bad}")


def _redacted_seed_bundle(seed_bundle: DiscoverySeedBundleConfig) -> dict[str, Any]:
    data = seed_bundle.model_dump(mode="json")
    if not seed_bundle.candidate_visible:
        data["seed_ids"] = "<hidden>"
    return data


def _ts1_readiness(
    config: DiscoveryConfig,
    gate: DiscoveryGateConfig | None = None,
) -> dict[str, Any]:
    scenario = _gate_scenario(config, gate) if gate is not None else config.target.scenario
    if scenario != "test_structure_1":
        return {"required": False}
    readiness = config.ts1_readiness
    checklist = {
        "baseline_calibration": {
            "status": readiness.baseline_calibration_status,
            "ready": readiness.baseline_calibration_ready,
        },
        "observation_feature": {
            "status": readiness.observation_feature_status,
            "ready": readiness.observation_feature_ready,
        },
        "candidate_visible_state_policy": {
            "status": readiness.candidate_visible_state_policy,
            "ready": readiness.candidate_visible_state_ready,
        },
        "validation_tests": {
            "commands": list(readiness.validation_tests),
            "passed": readiness.validation_tests_passed,
        },
    }
    all_preconditions_met = all(
        bool(item.get("ready", item.get("passed", False))) for item in checklist.values()
    )
    representation_claim_allowed = (
        readiness.claim_mode == "representation_ranking" and all_preconditions_met
    )
    claim_scope = "representation_ranking" if representation_claim_allowed else "interface_only"
    ranking_claim_limit = None
    if not representation_claim_allowed:
        ranking_claim_limit = (
            "interface and artifact conformance only until candidate-visible "
            "pipeline-observation limitations are resolved or explicitly accepted"
        )
    return {
        "required": True,
        "scenario": scenario,
        "claim_mode": readiness.claim_mode,
        "claim_scope": claim_scope,
        "representation_ranking_claim_allowed": representation_claim_allowed,
        "all_preconditions_met": all_preconditions_met,
        "limitation_label": None if representation_claim_allowed else readiness.limitation_label,
        "checklist": checklist,
        "baseline_calibration_status": readiness.baseline_calibration_status,
        "observation_feature_policy": readiness.observation_feature_status,
        "candidate_visible_state_policy": readiness.candidate_visible_state_policy,
        "validation_tests": list(readiness.validation_tests),
        "validation_tests_passed": readiness.validation_tests_passed,
        "require_gpu_runtime_probe_for_promotion": (
            readiness.require_gpu_runtime_probe_for_promotion
        ),
        "ranking_claim_limit": ranking_claim_limit,
    }


def _baseline_id(config: ExperimentConfig) -> str:
    if config.evaluation.compare_against:
        return config.evaluation.compare_against[0]
    return config.policy.name


def _resolve_output_paths(output: Path) -> tuple[Path, Path]:
    if output.suffix == ".json":
        return output.with_suffix(""), output
    return output, output / "score.json"


def _candidate_artifact_dir(run_dir: Path, candidate_id: str) -> Path:
    return run_dir / candidate_id / "candidate_artifacts"


def _snapshot_candidate(candidate: str, run_dir: Path) -> Path | None:
    if candidate.startswith("builtin:"):
        return None
    source = Path(candidate)
    if not source.exists():
        return None
    dest = run_dir / source.name
    shutil.copy2(source, dest)
    return dest


def _candidate_id(candidate: str) -> str:
    return "candidate_" + _candidate_code_hash(candidate)[:16]


def _candidate_code_hash(candidate: str) -> str:
    if candidate.startswith("builtin:"):
        return hashlib.sha256(candidate.encode("utf-8")).hexdigest()
    path = Path(candidate)
    if not path.exists():
        return hashlib.sha256(candidate.encode("utf-8")).hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hash_json(payload: Any) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def _reset_peak_memory(device: str) -> int:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(torch.device(device))
        return int(torch.cuda.memory_allocated(torch.device(device)))
    return 0


def _peak_memory_bytes(device: str, peak_start: int) -> int:
    if device.startswith("cuda") and torch.cuda.is_available():
        return max(int(torch.cuda.max_memory_allocated(torch.device(device))), peak_start)
    return 0


def _hardware_metadata(device: str) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "device": device,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if device.startswith("cuda") and torch.cuda.is_available():
        dev = torch.device(device)
        metadata["cuda_device_name"] = torch.cuda.get_device_name(dev)
        metadata["cuda_device_count"] = torch.cuda.device_count()
    return metadata


__all__ = [
    "DiscoveryEvaluateResult",
    "load_discovery_config",
    "load_seed_bundle",
    "map_training_failure",
    "run_discover_evaluate",
    "run_pre_handoff_static_validation",
]
